import json,urllib.request,socket,subprocess,time,sys,os,hashlib
W='/tmp/astra3'; SRV=open('/tmp/astra3/srv-path.txt').read().strip()
M=W+'/models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
ROOT='Explain how a cold front causes thunderstorms. Walk through the physics step by step with an example from the Great Plains.'
SHARED=[ROOT+' Write plainly.' ,ROOT+' Use technical terms.',ROOT+' Give one paragraph.',ROOT+' Include a diagram in words.']
DISTINCT=['Explain a semaphore and a mutex to a junior developer with a concrete example.','Explain how a cold front causes thunderstorms, step by step.','Write a short story about a lighthouse keeper who finds a strange shell.','Derive the quadratic formula from ax^2+bx+c=0 showing each step.']
def freeport():
    s=socket.socket(); s.bind(('127.0.0.1',0)); p=s.getsockname()[1]; s.close(); return p
def start(par,ub=None):
    port=freeport()
    cmd=[SRV,'-m',M,'--host','127.0.0.1','--port',str(port),'--parallel',str(par),'--ctx-size','8192','--temp','0','-ngl','99','--no-webui']
    if ub: cmd+=['-ub',str(ub)]
    log=open(f'{W}/out/srv-p{par}-ub{ub}.log','wb')
    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    t=time.time()
    while time.time()-t<300:
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2); return p,port
        except Exception: time.sleep(1)
    p.kill(); raise RuntimeError('server never healthy')
def comp(port,prompt,slot=None):
    body={'prompt':prompt,'temperature':0,'n_predict':64,'cache_prompt':False,'return_tokens':True}
    if slot is not None: body['id_slot']=slot
    r=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    d=json.load(urllib.request.urlopen(r,timeout=600))
    tk=d.get('tokens') or {}
    if isinstance(tk,dict): tk=tk.get('predicted',[])
    toks=[t['id'] if isinstance(t,dict) else t for t in tk]
    return {'tok':toks,'text':d.get('content',''),'stop':d.get('stop_type'),'truncated':d.get('truncated')}
import concurrent.futures as cf
def run_set(port,prompts,concurrent_n):
    out=[None]*len(prompts)
    with cf.ThreadPoolExecutor(concurrent_n) as ex:
        futs={ex.submit(comp,port,pr,i if concurrent_n>1 else None):i for i,pr in enumerate(prompts)}
        for f in cf.as_completed(futs): out[futs[f]]=f.result()
    return out
res={'note':'greedy temp=0 n_predict=64, full token-ID compare; tokens field per llama-server'}
groups={'shared':SHARED,'distinct':DISTINCT}
# B=1 serial reference
p,port=start(1)
for name,pr in groups.items():
    res[f'serial_{name}']=run_set(port,pr,1)
p.terminate(); p.wait()
# B=2 and B=4 concurrent
for par in (2,4):
    p,port=start(par)
    for name,pr in groups.items():
        res[f'p{par}_{name}_r1']=run_set(port,pr,par)
    res[f'p{par}_shared_r2']=run_set(port,SHARED,par)  # same-width rerun
    p.terminate(); p.wait()
# B=4 with -ub 1 (ubatch isolation)
p,port=start(4,ub=1)
res['p4ub1_shared']=run_set(port,SHARED,4)
res['p4ub1_distinct']=run_set(port,DISTINCT,4)
p.terminate(); p.wait()
json.dump(res,open(f'{W}/out/width-invariance.json','w'))
# summary
def diffpos(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y: return i
    return None if len(a)==len(b) else min(len(a),len(b))
print('=== WIDTH-INVARIANCE MATRIX ===')
for name in groups:
    ref=[r['tok'] for r in res[f'serial_{name}']]
    for par in (2,4):
        d=[diffpos(r['tok'],ref[i]) if r['tok'] else 'EMPTY' for i,r in enumerate(res[f'p{par}_{name}_r1'])]
        print(f'{name} B={par}: first-divergence positions {d}')
print('shared B=4 rerun vs run1:',[diffpos(res['p4_shared_r2'][i]['tok'],res['p4_shared_r1'][i]['tok']) for i in range(4)])
print('shared B=2 rerun check vs serial:',[diffpos(r['tok'],res['serial_shared'][i]['tok']) for i,r in enumerate(res['p2_shared_r1'])])
print('ub1 shared:',[diffpos(r['tok'],res['serial_shared'][i]['tok']) for i,r in enumerate(res['p4ub1_shared'])])
print('ub1 distinct:',[diffpos(r['tok'],res['serial_distinct'][i]['tok']) for i,r in enumerate(res['p4ub1_distinct'])])
print('MATRIX-DONE')
