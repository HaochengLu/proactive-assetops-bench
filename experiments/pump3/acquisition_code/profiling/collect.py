import os,json,time,threading,subprocess,hashlib,signal,csv,sys,urllib.request,shutil,traceback,importlib.metadata as meta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path.home()/'pump3_formal_v2'
sys.path.insert(0,str(root))
from framework import replay
os.chdir(Path(__file__).resolve().parent)
base='http://127.0.0.1:8000'
out=Path('package'); proto=out/'protocol';proto.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def info(*args):print(time.ctime(),*args,flush=True)
src=root/'results/fixed.jsonl'
assert sha(src)=='b764981797da5fe76e33807d22434d2984f609372c4a589f6d30a052b4ed0ac3'
fixed=proto/'fixed.jsonl';shutil.copy(src,fixed)
rows=list(map(json.loads,fixed.read_text().splitlines()));assert len(rows)==30
model=rows[0]['inference_config']['model']
patch=Path(meta.distribution('vllm').locate_file('vllm/attention/ops/prefix_prefill.py'))
assert sha(patch)=='6c4a29ec91daca81452aadc96ca48417f917cffbe78177a1a7ea37a44524aafa'
shutil.copy(patch,proto/'prefix_prefill_patched.py')
script=(Path.home()/'pump3_gcp/serve_qwen7b.sh').read_text().replace('unset VLLM_TORCH_PROFILER_DIR','export VLLM_TORCH_PROFILER_DIR')
(proto/'serve_profile.sh').write_text(script)
save(proto/'experiment.json',dict(upstream_commit=(root/'revision.txt').read_text().strip(),packages={n:meta.version(n) for n in ['torch','vllm','triton','transformers','xformers']},model_config=rows[0]['inference_config'],kernel_sha256=sha(patch),workload_sha256=sha(fixed),profile_window_seconds=10,session_multiplier=2,repeats=1,hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],text=True),prompt='midpoint V2',profile_timing_separation=True))
def api(path,payload=None,post=False):
    req=urllib.request.Request(base+path,data=json.dumps(payload).encode() if payload else None,method='POST' if post or payload else 'GET',headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=420) as f:return f.read()
def sample(d,stop):
    with (d/'resource_samples.csv').open('w') as f:
        w=csv.writer(f);w.writerow('unix_ns,gpu_uuid,gpu_util_pct,memory_util_pct,gpu_memory_used_mib,gpu_memory_total_mib,power_w,temperature_c,sm_clock_mhz,memory_clock_mhz,host_mem_available_kib,host_swap_free_kib,host_load_1m'.split(','))
        while not stop.is_set():
            t=time.time_ns()
            data=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem','--format=csv,noheader,nounits'],text=True)
            mem=dict((l.split(':')[0],l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines())
            w.writerow([t,*data.strip().split(', '),mem['MemAvailable'],mem['SwapFree'],os.getloadavg()[0]]);f.flush()
            stop.wait(1)
def collect(case):
    mode,cc=case.split('_c');c=int(cc)
    work=out/'cases'/case
    if (work/'done').exists():return
    if work.exists():work.rename(Path(case+str(time.time_ns())))
    d=work/'diagnostics';d.mkdir(parents=True)
    raw=Path('raw')/case/str(time.time_ns());raw.mkdir(parents=True)
    log=raw/'server.log'
    cfg=dict(case_id=case,cache_mode=mode,concurrency=c,requests_sha256=sha(fixed),formal_metrics_eligible=False,profile_seconds_requested=10,profile_start_after_completed=max(c,2),status='running')
    def record():save(work/'case_config.original.json',cfg)
    record();info(case,'loading')
    with log.open('w') as f:
        proc=subprocess.Popen(['bash',str(proto/'serve_profile.sh'),mode],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,VLLM_TORCH_PROFILER_DIR=str(raw.resolve())))
    try:
        for i in range(180):
            if proc.poll()!=None:raise RuntimeError(log.read_text()[-700:])
            try:api('/health');break
            except OSError:time.sleep(3)
        else:raise TimeoutError('load')
        assert ("'enable_prefix_caching': "+str(mode=='on')) in log.read_text()
        env=Path(f'/proc/{proc.pid}/environ').read_bytes().decode().split('\0')
        save(work/'server_process.json',dict(argv=Path(f'/proc/{proc.pid}/cmdline').read_bytes().decode().strip('\0').split('\0'),environment={k:v.replace(str(Path.home()),'~') for k,v in (s.split('=',1) for s in env if '=' in s) if k in ['VLLM_TORCH_PROFILER_DIR','VLLM_ATTENTION_BACKEND','VLLM_USE_V1','VLLM_SERVER_DEV_MODE','OMP_NUM_THREADS']}))
        def reset(p):
            if mode=='off':save(p,dict(mode=mode,disabled=True));return
            offset=log.stat().st_size;api('/reset_prefix_cache?device=gpu',post=True)
            for _ in range(80):
                if b'Successfully reset prefix cache' in log.read_bytes()[offset:]:
                    save(p,dict(mode=mode,confirmed=True,evidence='Successfully reset prefix cache',unix_ns=time.time_ns()));return
                time.sleep(.25)
            raise RuntimeError('reset failed')
        reset(work/'prewarm_reset_check.json')
        def warm(_):
            v=json.loads(api('/v1/chat/completions',dict(model=model,messages=rows[5]['messages'],temperature=0,seed=42,max_tokens=16,stream=False)))
            return dict(usage=v['usage'],finish_reason=v['choices'][0]['finish_reason'])
        with ThreadPoolExecutor(c) as pool:save(work/'warmup.json',[dict(wave=i,requests=list(pool.map(warm,range(c)))) for i in (1,2)])
        reset(work/'cache_reset.json')
        (work/'metrics_before_replay.txt').write_bytes(api('/metrics'))
        lock=threading.Lock();go=threading.Event();stop=threading.Event()
        prog=dict(started=0,active=0,peak=0,completed=0)
        orig=replay._run_session
        def session(reqs,client,epoch_id=None,clone_idx=None):
            start=time.time_ns()
            it=iter(reqs)
            class Journal:
                def generate(self,messages):
                    row=next(it)
                    with lock:
                        prog['started']+=1;prog['active']+=1;prog['peak']=max(prog['peak'],prog['active'])
                        if not go.is_set() and prog['completed']>=max(2,c) and prog['active']==c:
                            cfg['progress_at_trigger']=prog.copy();go.set()
                    t=time.time_ns();r=client.generate(messages);end=time.time_ns()
                    data=dict(source_session_id=row['session_id'],clone_idx=clone_idx,scenario_id=row['scenario_id'],seq_idx=row['seq_idx'],turn_idx=row['turn_idx'],step_idx=row['step_idx'],llm_request_messages=messages,start_ns=t,end_ns=end,response=r)
                    with lock:
                        prog['completed']+=1;prog['active']-=1
                        with (d/'request_results.jsonl').open('a') as fp:print(json.dumps(data,ensure_ascii=False),file=fp)
                    return r
            result=orig(reqs,Journal(),epoch_id,clone_idx)
            with lock:
                with (d/'session_results.jsonl').open('a') as fp:print(json.dumps(dict(source_session_id=reqs[0]['session_id'],clone_idx=clone_idx,start_ns=start,end_ns=time.time_ns(),wall_ms=result['wall_ms'])),file=fp)
            return result
        def window():
            if not go.wait(480):raise TimeoutError('no trigger')
            cfg['progress_before_start_api']=prog.copy()
            info(case,'profiling',prog)
            cfg['start_api_call_unix_ns']=time.time_ns();api('/start_profile',post=True)
            cfg['start_api_return_unix_ns']=time.time_ns()
            time.sleep(10)
            cfg['stop_api_call_unix_ns']=time.time_ns();api('/stop_profile',post=True)
            cfg['stop_api_return_unix_ns']=time.time_ns();record();info(case,'trace written')
        replay._run_session=session
        info(case,'replay')
        with ThreadPoolExecutor(2) as pool:
            res=pool.submit(sample,d,stop);prof=pool.submit(window)
            try:
                report=replay.run_benchmark(fixed,d/'replay_benchmark_report.json',backend='vllm',model=model,cache_mode=mode,concurrency=c,repeats=1,session_multiplier=2,timeout=420,gpu_tag='T4',dtype='half')
            finally:stop.set();replay._run_session=orig
            res.result();prof.result()
        (work/'metrics_after_replay.txt').write_bytes(api('/metrics'))
        traces=list(raw.rglob('*.pt.trace.json.gz'));assert len(traces)==1,traces
        trace=traces[0];shutil.copy(trace,work/'trace.pt.trace.json.gz')
        cfg.update(progress_at_end=prog,profiled_replay_requests=report['aggregate']['total_timed_requests'],profiled_replay_failed_requests=report['aggregate']['failed_requests'],trace_sha256=sha(trace),trace_bytes=trace.stat().st_size,original_file=trace.name)
        record();assert prog['peak']==c and prog['completed']==60 and cfg['profiled_replay_failed_requests']==0
        cfg['status']='completed';record();(work/'done').touch();info(case,'DONE',trace.stat().st_size)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(35)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        time.sleep(4)
for case in ('on_c4','off_c4','off_c1','on_c1','on_c8','off_c8'):
    collect(case)
info('FINISHED')
