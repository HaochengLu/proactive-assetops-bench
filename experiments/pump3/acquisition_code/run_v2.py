from pathlib import Path
import sys,json,time,subprocess,os,signal,urllib.request,hashlib
from concurrent.futures import ThreadPoolExecutor
import midpoint_prompt as prompt
from framework import replay
from framework import run,score,export,compare
for key in ('GLOBAL_SYSTEM_PREFIX','append_turn_messages','build_initial_messages'):
    setattr(run,key,getattr(prompt,key))
mock='--test' in sys.argv
pilot='--pilot' in sys.argv
out=Path(('test_' if mock else '')+('pilot' if pilot else 'results'))
out.mkdir(exist_ok=True)
public,gt=Path('pump3/public'),Path('pump3/gt')
sc=next(public.glob('*.json'))
model='Qwen/Qwen2.5-7B-Instruct-AWQ'
shared=dict(model=model,backend='mock' if mock else 'vllm',timeout=360,gpu_tag='mock' if mock else 'T4',dtype='float16')
base='http://127.0.0.1:8000'
def post(path,body=None):
    r=urllib.request.Request(base+path,data=json.dumps(body).encode() if body else None,method='POST',headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(r,timeout=360) as f:return f.read()
def warm(_):
    q=dict(model=model,messages=[prompt.build_system_message(json.loads(sc.read_text())),dict(role='user',content='Return one wait action JSON with empty evidence and reported_needs; tool_call null.')],temperature=0,seed=42,max_tokens=16,stream=False)
    assert json.loads(post('/v1/chat/completions',q))['choices']
def prepare(c,i):
    print(time.ctime(),'START',mode,c,i+1,flush=True)
    if mock:return
    with ThreadPoolExecutor(max_workers=c) as pool:
        for _ in range(2):list(pool.map(warm,range(c)))
    if mode=='on':
        pos=log.stat().st_size
        post('/reset_prefix_cache?device=gpu')
        for _ in range(60):
            if b'Successfully reset prefix cache' in log.read_bytes()[pos:]:break
            time.sleep(.25)
        else:raise RuntimeError('no reset log')

def behavior(k,i):
    d=out/f'{mode}_s{k}_r{i}'
    if (d/'done').exists():return
    print('Behavior',d,flush=True)
    prepare(1,i-1)
    run.run_replay([sc],d,cache_mode=mode,max_tokens=2048,max_steps_per_tick=k,repeat_idx=i,run_id=d.name,**shared)
    path=d/'run_log.jsonl'
    for row in map(json.loads,path.read_text().splitlines()):
        if row['error']['status'].startswith('api_'):raise RuntimeError(row['error'])
    score.score_run(public,gt,path,d/'score.json')
    export.export_logs(path,d/'requests.jsonl',d/'actions.jsonl')
    (d/'done').touch()
    print('BEHAVIOR SAVED',d,json.loads((d/'run_summary.json').read_text())['total_requests'],flush=True)
def freeze():
    path=out/'fixed.jsonl'
    lines=[]
    for copy in range(1):
        for i in range(1,2 if pilot else 6):
            for line in (out/f'off_s3_r{i}/requests.jsonl').read_text().splitlines():
                row=json.loads(line)
                row['session_id']+=f'-{copy}'
                lines.append(json.dumps(row,ensure_ascii=False))
    data='\n'.join(lines)+'\n'
    if path.exists():assert data==path.read_text()
    else:path.write_text(data)
    print('fixed',len(lines),hashlib.sha256(data.encode()).hexdigest(),flush=True)
    return path
def batch():
    for i in range(1,6 if mode=='off' and not pilot else 2):
        behavior(3,i)
    path=freeze()
    for c in ([1] if pilot else [4,8,1] if mode=='off' else [1,8,4]):
        p=out/f'{mode}_c{c}.json'
        if p.exists() and len(json.loads(p.read_text())['repeats_detail'])==(1 if pilot else 5):continue
        print(time.ctime(),'PERF',p,flush=True)
        prepare(c,0)
        replay.run_benchmark(path,p,cache_mode=mode,concurrency=c,repeats=1 if pilot else 5,session_multiplier=1 if pilot else 2,**shared)
        a=json.loads(p.read_text())['aggregate']
        print(time.ctime(),p,a,flush=True)
def serve():
    if mock:return batch()
    with log.open('w') as f:
        proc=subprocess.Popen(['bash',str(Path.home()/'pump3_gcp/run.sh'),mode],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(180):
                if proc.poll() is not None:raise RuntimeError(log.read_text()[-1200:])
                try:
                    with urllib.request.urlopen(base+'/health',timeout=3) as r:
                        if r.status==200:break
                except OSError:pass
                time.sleep(3)
            else:raise TimeoutError()
            assert ("'enable_prefix_caching': "+str(mode=='on')) in log.read_text()
            batch()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            time.sleep(3)
digest=hashlib.sha256(prompt.build_system_message(json.loads(sc.read_text()))['content'].encode()).hexdigest()
assert digest=='ed0c59db295af568e6bc0e6594303237fd888d7cf45f166a81290eca9d828c66'
print('V2',digest)
for mode in ['off','on']:
    if '--off-only' in sys.argv and mode=='on':
        print('OFF FINISHED')
        sys.exit(0)
    if all((out/f'{mode}_c{c}.json').exists() for c in ([1] if pilot else [1,4,8])):continue
    log=out/f'server_{mode}_{int(time.time())}.log'
    serve()
for c in ([1] if pilot else [1,4,8]):
    a,b=[out/f'{m}_s3_r1' for m in ['off','on']]
    compare.compare_runs(a/'run_summary.json',b/'run_summary.json',out/f'compare{c}.json',a/'run_log.jsonl',b/'run_log.jsonl',a/'score.json',b/'score.json',out/f'off_c{c}.json',out/f'on_c{c}.json',out_md_path=out/f'compare{c}.md')
print('FINISHED')
