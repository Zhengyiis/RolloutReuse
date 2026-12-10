"""Instrument one FastWAM episode; leave video K/V prefill and action head native."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter
import torch
from .controller import Controller, sample, relative, similarity


@contextmanager
def attach(model, mode, cfg, state, emit):
    if type(model).__name__ != 'FastWAM' or getattr(model.mot,'residual_cache',None) is not None:
        raise ValueError('Select the original FastWAM action-only policy with other residual caching disabled')
    ctrl=Controller(cfg,mode)
    with ExitStack() as stack:
        def wrap(obj,name,handler):
            fn=getattr(obj,name)
            had_override=name in vars(obj)
            @wraps(fn)
            def wrapped(*args,**kw):
                if state.get('reference'):
                    return fn(*args,**kw)
                return handler(fn,*args,**kw)
            setattr(obj,name,wrapped)
            if had_override:stack.callback(setattr,obj,name,fn)
            else:stack.callback(delattr,obj,name)
        def encode(fn,*args,**kw):
            z=fn(*args,**kw)
            state['obs_latent']=z.detach()
            return z
        def schedule(fn,*args,**kw):
            ts,dt=fn(*args,**kw)
            state.update(times=tuple(ts.tolist()),deltas=tuple(dt.tolist()),k=0)
            return ts,dt
        def action_stack(fn,**kw):
            x=kw['action_tokens']
            k=state['k']
            state['k']+=1
            ts=state['times']
            if k==0:
                z=state.pop('obs_latent')
                signature=(state['instruction'],ts,state['deltas'],tuple(x.shape),x.dtype,x.device,
                           tuple(z.shape),tuple(kw['action_context'].shape),tuple(kw['action_attention_mask'].shape))
                ctrl.begin(signature,z,torch.as_tensor(state['proprio'],device=x.device),state['instruction'])
            def timestamp():
                if x.is_cuda:
                    torch.cuda.synchronize(x.device)
                return perf_counter()
            detail = state['detail']
            start = timestamp() if detail else None
            fp=(sample(x,cfg['sample_tokens']),x.float().mean(dim=1).flatten(),*ctrl.condition)
            sigma=(ts[k]/model.infer_action_scheduler.num_train_timesteps,)
            after_fp = timestamp() if detail else None
            entry,axis,info=ctrl.choose(k,sigma,fp,len(ts))
            if mode=='trace':entry,axis=None,'full'
            after_validation = timestamp() if detail else None
            if entry is None:
                y=fn(**kw)
                entry=ctrl.store(k,sigma,fp,(x,),(y,))
            else:
                y=x+entry.residual[0]
            end = timestamp() if detail else None
            state['counts'][axis]+=1
            if mode=='trace':
                r=sample(entry.residual[0],cfg['sample_tokens'])
                for dim,gaps in [('step',(1,2,3)),('chunk',(1,2,4,8))]:
                    for gap in gaps:
                        key=(ctrl.c,k-gap) if dim=='step' else (ctrl.c-gap,k)
                        if key in ctrl.history:
                            old,oldfp=ctrl.history[key]
                            sim=[similarity(a,b) for a,b in zip(fp,oldfp)]
                            emit('pair',chunk=ctrl.c,k=k,axis=dim,gap=gap,error=float(relative(old,r)),
                                 cosine=float(similarity(r,old)[0]),input_cos=min(float(i) for i,j in sim),
                                 dev=max(float(j) for i,j in sim),**ctrl.meta)
                ctrl.history[ctrl.c,k]=r,fp
                ctrl.history.pop((ctrl.c-9,k),None)
            if state['detail']:
                emit('decision',chunk=ctrl.c,k=k,sigma=sigma[0],mode=axis,
                     source_chunk=entry.c,source_step=entry.k, fingerprint_ms=1000*(after_fp-start),
                     validation_ms=1000*(after_validation-after_fp), compute_or_add_ms=1000*(end-after_validation),
                     **ctrl.meta,**info)
            return y
        wrap(model,'_encode_input_image_latents_tensor',encode)
        wrap(model.infer_action_scheduler,'build_inference_schedule',schedule)
        wrap(model.mot,'forward_action_with_video_cache_tensor',action_stack)
        yield
