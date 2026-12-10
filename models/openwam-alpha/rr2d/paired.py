"""Matched-input dense versus cached trajectories on one previously captured LIBERO episode."""
import argparse,gzip,json,os,math
from pathlib import Path
import torch
import numpy as np
from openwam.deploy.server import _build_argparser,resolve_deploy_args,build_server_from_config
from .serve import install
from .instruction import deploy_overrides


def main():
    p=argparse.ArgumentParser()
    for key in ('capture','ckpt','out','config'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--episode',type=int,default=1)
    p.add_argument('--plans',type=int,default=6)
    p.add_argument('--mode',default='adaptive_2d',choices=['baseline','cross_step','cross_chunk','fixed_2d','adaptive_2d'])
    args=p.parse_args()
    atol = float(os.environ.get("RR_PAIR_ATOL", "0"))
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("RR_PAIR_ATOL must be finite and nonnegative")
    horizon=int((args.capture/'horizon.txt').read_text())
    files=list(args.capture.glob(f'*-{args.episode}.jsonl.gz'))
    if len(files)!=1:raise ValueError('expected one matching captured episode')
    with gzip.open(files[0],'rt') as f:rows=[json.loads(s) for s in f]
    cfg,path=resolve_deploy_args(_build_argparser().parse_args(['--ckpt-dir',str(args.ckpt),'--inference-horizon',str(horizon),'--compile-enabled','false','--denoise-mode','sync','--inference-mode','sync','--denoise-steps','10','optimization.dit_cache.enabled=false','optimization.prompt_embed_cache.enabled=true','optimization.decode_video=false'] + deploy_overrides()))
    server=build_server_from_config(cfg,path,ckpt_name='checkpoint_step_10690.safetensors')
    server._init_policy()
    arch=server.engine.architecture
    reference={}
    args.out.mkdir(parents=True,exist_ok=False)
    velocities=[]
    original=arch.forward
    def observe(*a,**kw):
        result=original(*a,**kw)
        velocities.append(tuple(t.detach().float().cpu() for t in result))
        return result
    arch.forward=observe
    with (args.out/'decisions.jsonl').open('w') as log,(args.out/'paired.jsonl').open('w') as output:
        for cached in (False,True):
            if cached:install(server,args.mode,json.loads(args.config.read_text()),log)
            server.reset()
            for tick in range(0,min(len(rows),args.plans*horizon),horizon):
                payload=dict(rows[tick]['obs'])
                cond=server._policy._build_conditions(server._obs_preprocessor.preprocess(payload))
                velocities.clear()
                if not cached and getattr(server.engine, "conditioning_runtime", None) is not None:
                    # Bypass the K/V plan lease for the matched dense reference.
                    prediction = type(server.engine).generate(server.engine, cond)
                else:
                    prediction = server.engine.generate(cond)
                actions=prediction['actions'].copy()
                if not cached:
                    reference[tick]=list(velocities),actions
                    continue
                old,ref=reference[tick]
                if len(old)!=len(velocities):raise ValueError('schedule mismatch')
                n=min(horizon,len(rows)-tick)
                result=dict(tick=tick,kv_mode=os.environ.get('RR_KV','off'),max_action_error=float(np.max(np.abs(actions-ref))),prefix_rmse=float(np.mean((actions[:n]-ref[:n])**2)**.5),
                            chunk_rmse=float(np.mean((actions-ref)**2)**.5),
                            velocity_rmse=[[float((a-b).square().mean().sqrt()) for a,b in zip(pair,base)] for pair,base in zip(velocities,old)])
                split_check = os.environ.get("RR_KV") == "lifetime" and os.environ.get("RR_KV_REFRESH","split") == "split" and tick != 0
                if args.mode=='baseline' and split_check and not result['max_action_error'] <= atol:
                    raise ValueError(f"Split K/V action error {result['max_action_error']} exceeds RR_PAIR_ATOL={atol}")
                if args.mode=='baseline' and not split_check and (not np.array_equal(actions,ref) or any(v for step in result['velocity_rmse'] for v in step)):
                    raise ValueError('disabled parity failed')
                print(json.dumps(result),file=output)
if __name__=='__main__':main()
