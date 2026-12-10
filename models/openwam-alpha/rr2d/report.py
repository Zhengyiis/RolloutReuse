"""Aggregate a small matched pilot and fit risk scales and reuse limits on dense training episodes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from rollout_reuse.calibration import fit


def report(dirs,out):
    out.mkdir(parents=True,exist_ok=True)
    pairs=[]
    trace_plans=[]
    summary=[]
    for d in dirs:
        data=pd.read_json(d/'decisions.jsonl',lines=True)
        results=json.loads((d/'results.json').read_text())
        plans=data[data.kind=='plan']
        steady=plans[plans.chunk>0]
        counts=plans[['full_count','step_count','chunk_count']].copy()
        if counts.to_numpy().sum()==0:
            counts['full_count']=10
        client=pd.read_json(d/'client-latency.jsonl',lines=True)
        kv_mode = plans.kv_mode.iloc[0] if 'kv_mode' in plans else 'off'
        summary.append(dict(kv_mode=kv_mode, kv_refresh=plans.kv_refresh.iloc[0] if 'kv_refresh' in plans else '',
                      kv_plan_hits=plans.plan_hits.sum() if 'plan_hits' in plans else 0,
                      kv_static_hits=plans.static_hits.sum() if 'static_hits' in plans else 0,
                      projected_tokens=plans.projected_tokens.sum() if 'projected_tokens' in plans else '',
                      client_mean_ms=client.ms.mean(),client_p95_ms=client.ms.quantile(.95),run=d.name,episodes=len(results['trials']),successes=results['successes'],
                      plans=len(plans),steady_plan_ms=steady.wall_ms.mean(),steady_p95_ms=steady.wall_ms.quantile(.95),
                      peak_mib=plans.peak_bytes.max()/2**20,**(counts.sum()/counts.sum().sum()).to_dict(),
                      mean_risk=plans.risk.mean() if 'risk' in plans else '',
                      **{'refresh_'+why:(plans.refresh==why).mean() if 'refresh' in plans else 0 for why in ('event','age','drift')}))
        if 'step' in data.kind.values:
            steps=data[data.kind=='step'].copy()
            steps=steps[steps.episode==steps.episode.min()]
            codes=steps['mode'].map({'full':0,'step':1,'chunk':2})
            grid=steps.assign(code=codes).pivot(index='k',columns='chunk',values='code')
            fig,axs=plt.subplots(3,1,figsize=(8,7),layout='constrained')
            axs[0].imshow(grid,aspect='auto',origin='lower',vmin=-.5,vmax=2.5,cmap=ListedColormap(['green','royalblue','darkorange']))
            axs[0].set(xlabel='Chunk',ylabel='Denoising step',title='Green: full   Blue: cross-step   Orange: cross-chunk')
            chunks=steps.groupby('chunk').first()
            chunks[['D','C','V','risk']].plot(ax=axs[1])
            chunks[['tau_step','tau_chunk']].plot(ax=axs[2])
            fig.savefig(out/(d.name+'-decisions.png'));plt.close(fig)
            steps.groupby('mode')[['fingerprint_ms','validation_ms','compute_or_add_ms']].mean().to_csv(out/(d.name+'-timings.csv'))
        if 'pair' in data.kind.values:
            pairs.append(data[data.kind=='pair'])
            trace_plans.append(plans)
    pd.DataFrame(summary).to_csv(out/'evaluation.csv',index=False)
    if not pairs:return
    p=pd.concat(pairs).copy()
    p['error']=p[['video_error','action_error']].max(axis=1)
    p.groupby(['axis','gap'])[['video_error','action_error','video_cos','action_cos']].median().to_csv(out/'redundancy.csv')
    fig,ax=plt.subplots()
    for axis,g in p.groupby('axis'):
        ax.plot(g.groupby('gap').action_cos.median(),marker='o',label=axis+' action')
        ax.plot(g.groupby('gap').video_cos.median(),marker='x',label=axis+' video')
    ax.set(xlabel='Source distance (chunks or steps)',ylabel='Median residual cosine');ax.legend()
    fig.savefig(out/'residual_similarity_2d.png');plt.close(fig)
    fig,ax=plt.subplots()
    for axis,g in p.groupby('axis'):ax.scatter(g.V,g.error,s=3,alpha=.2,label=axis)
    ax.set(xlabel='Physical change score',ylabel='Maximum stream relative L2');ax.legend()
    fig.savefig(out/'physical_change_vs_residual_error.png');plt.close(fig)
    p[['error','D','scene','active','obs_change','translation','rotation','gripper']].corr(method='spearman').to_csv(out/'association.csv')
    cfg=json.loads(Path(__file__).with_name('settings.json').read_text())
    train=p[p.episode==p.episode.min()]
    stream=cfg.get('calibration_stream','action')
    error=train.error if stream=='max' else train[stream+'_error']
    rows={'step':[],'chunk':[]}
    for axis,gap,k,value in zip(train.axis,train.gap,train.k,error):rows[axis].append((gap,k,value))
    chunks=pd.concat(trace_plans)
    chunks=chunks[chunks.episode==chunks.episode.min()]
    steps=int(chunks[['full_count','step_count','chunk_count']].iloc[0].sum())
    pd.DataFrame(fit(cfg,chunks.to_dict('records'),rows,steps)).to_csv(out/'calibration_fit.csv',index=False)
    (out/'calibration_stats.json').write_text(json.dumps(cfg,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('dirs',nargs='+',type=Path)
    a=p.parse_args();report(a.dirs,a.out)
