"""Offline processing only. Run after native.py, with matplotlib available."""
from pathlib import Path
import csv,json,statistics,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('test_results' if '--test' in sys.argv else 'results')
dest=root/'analysis'
dest.mkdir(exist_ok=True)
def read(name):return json.loads((root/name).read_text())
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
cs=[1,4,8]
modes=['off','on']
metrics=['median_ttft_ms','p95_ttft_ms','p99_ttft_ms','successful_rps']
trials=[];depth=[];summary=[];quality=[];series={}
for m in modes:
    for f in sorted(root.glob(m+'_s3_r*/score.json')):
        q=json.loads(f.read_text())['overall']
        quality.append(dict(run=f.parent.name,**{k:v for k,v in q.items() if not isinstance(v,dict)},q_pro=q['proactive_performance_score']['q_pro']))
for c in cs:
    compare=read(f'compare{c}.json')
    for m in modes:
        j=read(f'{m}_c{c}.json')
        a=j['aggregate'];r=j['repeats_detail'];t=j['trajectory_stats']
        assert j['backend']==('mock' if '--test' in sys.argv else 'vllm')
        assert j['experiment_meta']['effective_concurrency']==c and j['cache_mode']==m
        assert len(r)==5 and t['num_sessions']==10
        assert sum(i['count'] for i in j['by_seq_idx'].values())==a['total_timed_requests']==5*t['requests_per_repeat']
        assert sum(i['ok_requests']+i['failed_requests'] for i in r)==a['total_timed_requests']
        tag=dict(cache=m,concurrency=c)
        for i in r:trials.append({**tag,**i})
        for idx,v in j['by_seq_idx'].items():depth.append(dict(**tag,seq_idx=int(idx),**v))
        row={**tag,**t,**{k:v for k,v in a.items() if k!='usage_totals'},**a['usage_totals']}
        for key in metrics:
            xs=[x[key] for x in r]
            avg=statistics.mean(xs);sd=statistics.stdev(xs)
            assert abs(sd-j['repeat_summary'][key]['std'])<0.00051
            row[key+'_mean']=avg;row[key+'_sd']=sd
            series[m,c,key]=(avg,sd)
        for key in ['q_pro','pps_fixed','pps_anchored']:
            row[key]=compare['unified_pps'][m+'_'+key]
        summary.append(row)
save('trials.csv',trials);save('by_depth.csv',depth);save('summary.csv',summary);save('behavior.csv',quality)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdc7d0','font.size':11,'text.color':'#182b3e','xtick.color':'#364958','ytick.color':'#364958'})
colors=['#a84626','#006d77']
def finish(fig,title,sub,name):
    fig.text(.065,.945,title,fontsize=18,weight='bold')
    fig.text(.065,.894,sub,fontsize=10.5)
    fig.legend(*fig.axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.96,.98),ncol=2,frameon=False)
    fig.subplots_adjust(top=.78,left=.075,right=.97,bottom=.13,wspace=.40,hspace=.55)
    fig.savefig(dest/name,dpi=170,bbox_inches='tight')
    plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(11,7.5))
for ax,key,label in zip(axs.flat,metrics,['Median TTFT (s)','p95 TTFT (s)','p99 TTFT (s)','Successful requests / s']):
    scale=1000 if key.endswith('_ms') else 1
    for m,shift,color in zip(modes,[-.09,.09],colors):
        vals=[series[m,c,key] for c in cs]
        ax.errorbar([i+shift for i in range(3)],[v[0]/scale for v in vals],yerr=[v[1]/scale for v in vals],color=color,marker='o',capsize=5,lw=1.8,linestyle='none',label='APC '+m.upper())
    ax.set_xticks(range(3),['C1','C4','C8']);ax.set_xlim(-.45,2.45);ax.set_title(label,loc='left');ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
    if ax.get_ylim()[0]>0:ax.set_ylim(bottom=0)
finish(fig,'Pump3   /   Five repeats per configuration','Points show the mean of five repeat statistics. Bars show ±1 sample standard deviation. C denotes client concurrency.','error_bars.png')
fig,axs=plt.subplots(1,3,figsize=(12,4.8),sharey=False)
for ax,c in zip(axs,cs):
    for m,color in zip(modes,colors):
        rows=[d for d in depth if d['concurrency']==c and d['cache']==m]
        ax.plot([d['seq_idx'] for d in rows],[d['median_ttft_ms']/1000 for d in rows],marker='o',color=color,label='APC '+m.upper())
    ax.set_title('Concurrency '+str(c),loc='left');ax.set_xlabel('Request index (zero-based)');ax.grid(axis='y',alpha=.23);ax.set_ylim(bottom=0)
for ax in axs: ax.set_ylabel('Median TTFT (s)')
finish(fig,'Pump3   /   Latency by request depth','Each point pools five repeats at one request index. Vertical scales differ across panels.','depth.png')
print(len(trials),'trials',sum(r['ok_requests'] for r in trials),'successful',sum(r['failed_requests'] for r in trials),'failed')
