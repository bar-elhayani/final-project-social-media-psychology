"""Private, post-lock reporting. No text or identifiers are plotted."""
from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(out):
    run=read(out/'run.json')
    policy=run['policy']
    stats=read(out/'runtime.json')
    data={(r['method'],r['metric'],r['trait']):r for r in table(out/'metrics.csv') if r['policy']==policy}
    ms=list(stats['conditions'])
    colors=['#254568','#068582','#8863A2','#DC742F','#76685A']
    def val(m,k,t='macro',field='value'):
        return float(data[m,k,t][field] or 'nan')
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(out/(name+'.png'),bbox_inches='tight',dpi=300)
        plt.close(fig)
    def group(name,title,labels,series):
        fig,ax=plt.subplots(figsize=(8,4))
        for i,(m,y) in enumerate(zip(ms,series)):
            y=np.asarray(y,dtype=float)
            if np.isfinite(y).any():
                ax.bar(np.arange(len(labels))+(i-2)*.155,y,width=.15,color=colors[i],label=m)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_title(title,loc='left')
        ax.axhline(0,color='#aaa',lw=.7)
        ax.legend(ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.07))
        finish(fig,name)
    for k in ['pearson','coverage','compression']:
        group(k,{'pearson':'Pearson r','coverage':'Raw coverage','compression':'Prediction SD / reference SD'}[k],
              list(T),[[val(m,k,t) for t in T] for m in ms])
    group('errors','Absolute and quadratic error in score points',['MAE','RMSE'],
          [[val(m,k) for k in ('mae','rmse')] for m in ms])
    group('runtime','Generation time per author (s)',['Standalone','Incremental'],
          [[stats['conditions'][m][k]/stats['users'] for k in ('standalone_s','incremental_s')] for m in ms])
    group('unsupported','Unsupported responses (%) · questionnaire conditions only',list(T),
          [[stats['conditions'][m]['unsupported_pct'][t] if m in ('C2','C4','C5') else np.nan for t in T] for m in ms])
    for name,methods in [('macro',ms),('ablation',['C4','C5'])]:
        fig,ax=plt.subplots(figsize=(6,3.5))
        for m in methods:
            ax.scatter(m,val(m,'pearson'),color=colors[ms.index(m)])
            ax.vlines(m,val(m,'pearson',field='lower'),val(m,'pearson',field='upper'),color=colors[ms.index(m)])
        ax.axhline(0,color='grey',lw=.6)
        ax.set_title('Macro Pearson r with 95% bootstrap intervals')
        finish(fig,name)
    # A labels snapshot is never exported. Read only evaluator-produced histogram counts.
    grid=read(out/'bins.json')
    for kind in ('joint','distribution'):
        fig,axes=plt.subplots(5,5,figsize=(11,10),sharex=True,sharey=True)
        for j,m in enumerate(ms):
            for i,t in enumerate(T):
                ax=axes[j,i]
                h=np.array(grid[m][t])
                if kind=='joint':
                    ax.imshow(h.T,origin='lower',extent=[0,100,0,100],cmap='Blues',aspect='auto')
                    ax.plot([0,100],[0,100],lw=.5,color='grey')
                else:
                    ax.stairs(h.sum(0),np.arange(0,101,5),color=colors[j])
                    ax.stairs(h.sum(1),np.arange(0,101,5),color='black',linestyle=':')
                if j==0:
                    ax.set_title(t)
                if i==0:
                    ax.set_ylabel(m)
        fig.supxlabel('Self-report' if kind=='joint' else 'Score · dotted reference and solid raw predictions')
        fig.supylabel('Raw prediction' if kind=='joint' else 'Authors')
        finish(fig,kind)
    lines=['# Locked evaluation of TraitScope Architecture 1',
           f"Manifest {run['manifest']} · configuration {run['hash']} · {stats['users']} authors · {policy}",
           'Intervals are paired percentile bootstrap intervals from 2,000 draws. Undefined statistics appear as NA.',
           '|Method|Macro Pearson|95% interval|Spearman|MAE|RMSE|Coverage|SD ratio|','|---|---:|---|---:|---:|---:|---:|---:|']
    def fmt(x):
        return f'{float(x):.3f}' if x is not None and x!='' and np.isfinite(float(x)) else 'NA'
    for m in ms+['mean']:
        ci=' to '.join(fmt(val(m,'pearson',field=f)) for f in ('lower','upper'))
        lines.append('|'.join([m,fmt(val(m,'pearson')),ci]+[fmt(val(m,k)) for k in ('spearman','mae','rmse','coverage','compression')]))
    lines+=['','## Paired effects','']
    for r in table(out/'paired.csv'):
        if r['policy']==policy and r['metric']=='pearson':
            lines.append(f"- {r['contrast']} Δr {fmt(r['value'])} [{fmt(r['lower'])}, {fmt(r['upper'])}]")
    lines+=['','## Error analysis','']
    for m in ms:
        worst=max(T,key=lambda t:val(m,'mae',t))
        lines.append(f"- {m} · largest trait MAE {worst} ({fmt(val(m,'mae',worst))}), failure rate {stats['conditions'][m]['failure_rate']:.1%}.")
    lines+=['','Inspect paired intervals before interpreting direction. Missing predictions, heterogeneous instruments and restricted variance can alter correlations. Questionnaire answers are simulated and have no item-level ground truth. See metrics.csv for both missing-data policies and paired.csv for the interaction.']
    save(out/'results.md','\n'.join(lines))
