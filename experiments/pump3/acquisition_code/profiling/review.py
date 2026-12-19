from pathlib import Path
import hashlib,gzip,json,csv,collections,statistics,shutil,re,zipfile,sys
base=Path('package')
ana=base/'analysis';ana.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def sheet(p,rows):
 with p.open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def events(p):
 with gzip.open(p,'rb') as f:
  for l in f:
   if b'"traceEvents": [' in l:break
  buf=[]
  for l in f:
   if l.startswith(b'  {'):buf=[l]
   elif l.startswith(b'  }') and buf:
    yield json.loads(b''.join(buf)+b'}');buf=[]
   elif buf:buf.append(l)
def category(n):
 for name,pat in [('GEMM / quantization','gemm|matmul|dequant|awq|cutlass::Kernel'),('Other attention','attention|fmha|flash|xformers'),('Normalization','norm'),('KV operations','cache|kv_'),('Elementwise','elementwise|silu|activation|rotary')]:
  if re.search(pat,n,re.I):return name
 return 'Other'
def analyze(folder):
 case=folder.name;cfg=read(folder/'case_config.original.json');d=folder/'diagnostics';c=cfg['concurrency']
 trace=folder/'trace.pt.trace.json.gz'
 assert sha(trace)==cfg['trace_sha256'] and cfg['progress_at_end']['peak']==c
 report=read(d/'replay_benchmark_report.json')
 assert report['aggregate']['ok_requests']==60
 req=list(map(json.loads,(d/'request_results.jsonl').read_text().splitlines()))
 assert len(req)==60 and len({(r['source_session_id'],r['clone_idx'],r['seq_idx']) for r in req})==60
 assert all(x['response']['error']['status']=='ok' for x in req)
 assert cfg['progress_before_start_api']['active']==c
 samples=list(csv.DictReader((d/'resource_samples.csv').open()))
 rs={'samples':len(samples)}
 for k in list(samples[0])[2:]:
  vals=[float(x[k]) for x in samples if re.fullmatch(r'[0-9.]+',x[k])]
  if vals:rs[k]=dict(mean=statistics.mean(vals),min=min(vals),max=max(vals))
 save(d/'resource_summary.json',rs)
 counts=collections.Counter();kern=collections.defaultdict(list);launch={};frames=collections.defaultdict(list);fw=[]
 lo=float('inf');hi=0
 for e in events(trace):
  cat=e.get('cat','');counts[cat]+=1;n=e.get('name','');t=e.get('ts',0);dur=e.get('dur',0);a=e.get('args',{});co=a.get('correlation')
  if cat=='python_function' and 'prefix_prefill.py' in n:frames[e['tid']].append((t,t+dur,n))
  if cat in ['cuda_runtime','cuda_driver'] and 'LaunchKernel' in n:launch[co]=(e['tid'],t,n)
  if cat in ['kernel','gpu_memcpy','gpu_memset']:lo=min(t,lo);hi=max(hi,t+dur)
  if cat=='kernel':
   kern[n].append(dur)
   if n=='_fwd_kernel':fw.append((co,t,dur))
 assert counts['kernel'] and counts['python_function'] and counts['cuda_runtime']
 links=[]
 for co,t,dur in fw:
  tid,ts,n=launch.get(co,(None,None,None))
  matches=[nm for start,end,nm in frames[tid] if start<=ts<=end]
  if matches:links.append(dict(correlation=co,launch=n,source_frame=matches[-1],kernel_ts=t,kernel_duration_us=dur))
 evidence=dict(case=case,symbol='_fwd_kernel',kernel_events=len(fw),source_linked_events=len(links),links=links)
 raw=[];review=[]
 for n,v in sorted(kern.items(),key=lambda a:-sum(a[1])):
  row=dict(kernel_name=n,heuristic_category=category(n),event_count=len(v),summed_duration_us=sum(v))
  raw.append(row)
  cat='Prefix attention' if n=='_fwd_kernel' and len(links)==len(fw) and links else category(n)
  review.append(dict(case=case,**row,reviewed_category=cat))
 sheet(folder/'kernel_summary.csv',raw)
 tot=sum(x['summed_duration_us'] for x in raw)/1e6
 pref=sum(x['summed_duration_us'] for x in review if x['reviewed_category']=='Prefix attention')/1e6
 span=(hi-lo)/1e6
 result=dict(case=case,total_kernel_events=counts['kernel'],summed_kernel_duration_s=tot,prefix_attention_s=pref,prefix_share_of_summed_kernel_duration_pct=100*pref/tot)
 window=dict(case=case,cuda_span_s=span,event_counts=counts,profile_api_wait_s=(cfg['stop_api_call_unix_ns']-cfg['start_api_return_unix_ns'])/1e9,requests=60,failed=0,peak=c,profile_replay_seconds=report['aggregate']['total_wall_ms']/1000)
 print(result,span,len(links),len(fw),flush=True)
 return review,result,evidence,window
if __name__=='__main__':
 cases=[];windows=[];sources=[];rows=[];index={}
 for mode in ['off','on']:
  for c in (1,4,8):
   p=base/'cases'/f'{mode}_c{c}'
   r,s,l,w=analyze(p);cases.append(s);windows.append(w);sources.append(l);rows+=r
   cfg=read(p/'case_config.original.json')
   index[p.name]=dict(original_file=cfg['original_file'],sha256=cfg['trace_sha256'],path=f'cases/{p.name}/trace.pt.trace.json.gz')
 sheet(ana/'reviewed_kernel_categories.csv',rows);sheet(ana/'reviewed_kernel_case_summary.csv',cases)
 save(ana/'kernel_source_evidence.json',sources);save(ana/'profile_window_review.json',windows);save(base/'index.json',index)
