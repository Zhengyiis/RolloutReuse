import functools
import json
import os
import time
import sys
from pathlib import Path
import torch
from openwam.deploy.server import _build_argparser,resolve_deploy_args,build_server_from_config
from .instruction import deploy_overrides
from .controller import Controller,compare,fingerprint,sample,relative,similarity


def install(server,mode,cfg,stream):
    engine=server.engine
    arch=engine.architecture
    if type(arch).__name__!='DualSystemSelfAttnArchitecture' or engine._dit_cache is not None or getattr(arch,'_compiled_mot_run_joint_loop',None):
        raise ValueError("Requires eager dual joint self attention with velocity cache disabled")
    kv_mode = os.environ.get("RR_KV", "off")
    runtime = getattr(engine, "conditioning_runtime", None)
    if kv_mode != "off" and (runtime is None or runtime.config.mode != kv_mode):
        raise RuntimeError("Requested instruction K/V runtime is inactive. Apply rr2d/instruction-kv.patch.")
    if getattr(engine, "residual_runtime", None) is not None:
        raise ValueError("Disable the per-block residual cache before enabling the RR2D runner")
    ctrl=Controller(cfg,mode)
    state=dict(episode=-1, serial=0)
    verbose=os.getenv('RR_DETAIL','0')=='1' or mode=='trace'
    def write(**row):
        stream.write(json.dumps(dict(episode=state['episode'],task=os.getenv('TASK_ID','0'),**row))+'\n')
    device = torch.device(arch.device)
    cuda = device.type == 'cuda'
    gap_grid = mode == 'trace' and os.getenv('RR_GAP_GRID') == '1'
    reset=server.reset
    def reset_episode():
        ctrl.clear()
        state.update(episode=state['episode']+1,serial=0)
        return reset()
    server.reset=reset_episode
    generate=engine.generate
    def plan(conditions):
        if cuda:
            torch.cuda.synchronize(device)
        start=time.perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        state.update(prop=conditions.get('proprio'),events=[],counts=dict(full=0,step=0,chunk=0),rr={})
        result=generate(conditions)
        if cuda:
            torch.cuda.synchronize(device)
        wall=(time.perf_counter()-start)*1000
        stats = result.get("conditioning_kv_stats", {})
        if runtime is not None and not stats.get("kv_projection_pairs", 0) and not stats.get("static_hits", 0):
            raise RuntimeError("Instruction K/V runtime observed no cross-attention projections")
        write(kind='plan',kv_mode=kv_mode,kv_refresh=os.environ.get("RR_KV_REFRESH","split"),**stats,chunk=state['serial'],wall_ms=wall,peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,**{k+'_count':v for k,v in state['counts'].items()},**state['rr'])
        for info,marks in state['events']:
            times=[a.elapsed_time(b) for a,b in zip(marks,marks[1:])]
            write(**info,fingerprint_ms=times[0],validation_ms=times[1],compute_or_add_ms=times[2],total_stack_ms=sum(times))
        stream.flush()
        state['serial']+=1
        return result
    engine.generate=plan
    if mode=='baseline':
        return
    original=arch.generate
    @functools.wraps(original)
    def generate_chunk(*a,**kw):
        if kw.get('cfg_scale',1)!=1:
            raise ValueError("Requires one joint forward per step")
        state.update(k=0,schedule=tuple(tuple(map(float,v)) for v in kw['schedule']),prompt=kw['prompt'])
        result=original(*a,**kw)
        if state['k']!=len(state['schedule'])-1:
            raise ValueError("Unexpected number of joint stack calls")
        return result
    arch.generate=generate_chunk
    forward=arch.forward
    def current_frame(*a,**kw):
        state['anchor']=kw['first_frame_latents']
        return forward(*a,**kw)
    arch.forward=current_frame
    driver=arch.mot_driver
    dense=driver.run_joint_loop
    def loop(v,a,**kwargs):
        k=state['k']
        state['k']+=1
        x=(v.hidden_states,a.payload.x_action)
        schedule=state['schedule']
        scales=(arch.video_scheduler.num_train_timesteps,arch.action_scheduler.num_train_timesteps)
        marks=[]
        def mark():
            if verbose and cuda:
                e=torch.cuda.Event(enable_timing=True)
                e.record()
                marks.append(e)
        mark()
        if k==0:
            sig=(state['prompt'],schedule,v.grid_height,v.grid_width,v.grid_frames,
                 tuple((tuple(t.shape),t.dtype,t.device) for t in x),v.context.shape,a.payload.context.shape)
            # Each step is weighted by the share of both noise schedules it integrates.
            sigmas=[tuple(t/n for t,n in zip(pair,scales)) for pair in schedule]
            weights=[sum(abs(p-q) for p,q in zip(now,after)) for now,after in zip(sigmas,sigmas[1:])]
            ctrl.begin(sig,state['anchor'],torch.as_tensor(state['prop'],device=x[0].device),state['prompt'],weights=weights)
        fp=fingerprint((x[1],x[0]),cfg['sample_tokens'])
        sigma=tuple(t/n for t,n in zip(schedule[k],scales))
        mark()
        entry,axis,info=ctrl.choose(k,sigma,fp,len(schedule)-1)
        if k==0:
            state['rr']=dict(ctrl.meta)
        mark()
        if entry is None:
            axis='full'
            v,a=dense(v,a,**kwargs)
            entry=ctrl.store(k,sigma,fp,x,(v.hidden_states,a.payload.x_action))
        else:
            v.hidden_states=x[0]+entry.residual[0]
            a.payload.x_action=x[1]+entry.residual[1]
        mark()
        if mode=='trace':
            residual=tuple(sample(t,32) for t in entry.residual)
            for dim,gaps in [('step',(1,2,3)),('chunk',(1,2,4,8))]:
                for gap in gaps:
                    key=(ctrl.c,k-gap) if dim=='step' else (ctrl.c-gap,k)
                    if key not in ctrl.history:continue
                    old,oldfp=ctrl.history[key]
                    cos,dev=compare(fp,oldfp)
                    write(kind='pair',chunk=ctrl.c,k=k,axis=dim,gap=gap,cos=float(cos),dev=float(dev),
                          **{m+'_error':float(relative(y,b)) for m,y,b in zip(('video','action'),residual,old)},
                          **{m+'_cos':float(similarity(y,b)[0]) for m,y,b in zip(('video','action'),residual,old)},**ctrl.meta)
            if gap_grid:
                for dc in range(min(5, ctrl.c) + 1):
                    for dk in range(min(5, k) + 1):
                        source = residual if (dc, dk) == (0, 0) else ctrl.history[ctrl.c-dc, k-dk][0]
                        write(kind="gap_pair", chunk=ctrl.c, k=k, dc=dc, dk=dk,
                              video_error=float(relative(residual[0], source[0])),
                              action_error=float(relative(residual[1], source[1])))
            ctrl.history[ctrl.c,k]=residual,fp
            ctrl.history.pop((ctrl.c-9,k),None)
        state['counts'][axis]+=1
        if verbose and cuda:
            state['events'].append((dict(kind='step',chunk=ctrl.c,k=k,timestep=schedule[k],mode=axis,
                source_chunk=entry.c,source_step=entry.k,**ctrl.meta,**info),marks))
        return v,a
    driver.run_joint_loop=loop


if __name__=='__main__':
    args=_build_argparser().parse_args(sys.argv[1:] + deploy_overrides())
    cfg,path=resolve_deploy_args(args)
    server=build_server_from_config(cfg,path,device=args.device or 'cuda:0',ckpt_name=args.ckpt_name)
    mode=os.environ['RR_MODE']
    if mode not in ('baseline','cross_step','cross_chunk','fixed_2d','adaptive_2d','trace'):
        raise ValueError(mode)
    settings=json.loads(Path(os.getenv('RR_CONFIG',Path(__file__).with_name('settings.json'))).read_text())
    with open(os.environ['RR_LOG'],'x',buffering=1) as stream:
        install(server,mode,settings,stream)
        server.run(host=args.host,port=args.port)
