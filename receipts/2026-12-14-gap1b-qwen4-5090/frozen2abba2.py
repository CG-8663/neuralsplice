"""frozen2 ABBA: 12 sealed prompts x arms x fwd+rev. native-orig pins OFF control,
managed arms LS_CUDA_VERIFY=1 LS_Q4_FA256=1 LS_Q4_SPLIT_VERIFY=1. Warmup each server."""
from pathlib import Path
import subprocess as sp,sys,time,json,socket,os,urllib.request as u,hashlib
root=Path('NSBENCH'); out=root/'frozen2abba';out.mkdir(exist_ok=True)
model=root/'models/qwen4-35b-a3b-iq3xxs-00001-of-00002.gguf';dflash=root/'matching.gguf';srv=root/'llama-server';py=sys.executable
prompts=json.load(open(root/'frozen2-prompts.json'))['prompts']
def prompt(q):return '<|im_start|>user\n'+q+' /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
PIN_NOSPLIT=dict(LS_CUDA_VERIFY='1',LS_Q4_FA256='1')
PIN=dict(LS_CUDA_VERIFY='1',LS_Q4_FA256='1',LS_Q4_SPLIT_VERIFY='1')
def envm(extra):
    return os.environ|dict(
        PATH=str(root)+':/usr/bin:/bin',LLAMA_ARG_LOG_VERBOSITY='4',
        LS_LLAMACPP_BIN='/tmp/ls-worker-p235',LS_TOKENIZER_BIN=str(root/'native/ls-tokenizer'),
        LS_LLAMA_SERVER_BIN=str(srv),
        PYTHONPATH=f'{root}/final5/public/lib/python3.12/site-packages',
        HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='0',
        LLAMA_ARG_THREADS='4',LLAMA_ARG_THREADS_BATCH='4',
        SPLICE_CORE_BIN='NSBENCH/runtime/bin/splice-core',
        LD_LIBRARY_PATH=str(root/'build/bin'),XDG_RUNTIME_DIR=str(out))|extra
def get(url,data=None,timeout=300):
 req=u.Request(url,json.dumps(data).encode(),{'Content-Type':'application/json'}) if data else url
 with u.urlopen(req,timeout=timeout) as r:return json.load(r)
def boot(cmd,log,ev):
 with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 b='http://127.0.0.1:'+str(port)
 with log.open('wb') as f:p=sp.Popen(cmd+['--port',str(port)],stdout=f,stderr=sp.STDOUT,env=envm(ev),start_new_session=True)
 deadline=time.monotonic()+300
 while p.poll() is None and time.monotonic()<deadline:
  try:get(b+'/v1/models');return b,p
  except OSError:time.sleep(.3)
 raise RuntimeError(log.read_text()[-800:])
def stop(p):
 if p.poll() is None:p.terminate()
 try:p.wait(timeout=20)
 except sp.TimeoutExpired:os.killpg(p.pid,9);p.wait()
BASE=[str(srv),'-lv','4','--ctx-size','8192','--parallel','1','--temp','0','--model',str(model),'--host','127.0.0.1']
COMB=['--spec-type','ngram-simple,draft-dflash','--spec-ngram-simple-size-n','8','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1','--model-draft',str(dflash)]
ARMS={
 'native':  (BASE, PIN),
 'ngram8':  (BASE+['--spec-type','ngram-simple','--spec-ngram-simple-size-n','8','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1'], PIN),
 'dflash':  (BASE+['--spec-type','draft-dflash','--model-draft',str(dflash)], PIN),
 'k0plain': (BASE+COMB, dict(PIN,LS_REFLEX_POLICY=str(root/'force-plain.splm'))),
 'learned': (BASE+COMB, dict(PIN,LS_REFLEX_POLICY=str(root/'devcap5-vm.splm'))),
 'k0worker':([py,'-m','layersplice.splice_cli','serve','--model',str(model),'--n-ctx','8192','--splice-only','--metacontroller','on','--meta-weights',str(root/'oracle/force-k0.bin'),'--meta-max-k','8'], PIN),
 'natorig': (BASE, dict(LS_CUDA_VERIFY='0')),
}
rows=[]
order=sys.argv[1:] or ['native','k0plain','ngram8','dflash','learned','k0worker','natorig']
for label in order:
    cmd,ev=ARMS[label];log=out/f'{label}.log'
    try:b,p=boot(cmd,log,ev)
    except Exception as e:print(label,'BOOTFAIL',e,flush=True);continue
    penv=open(f'/proc/{p.pid}/environ','rb').read().split(b'\0')
    vflag=[e.decode() for e in penv if e.startswith(b'LS_CUDA_VERIFY') or e.startswith(b'LS_Q4') or e.startswith(b'LS_REFLEX')]
    mapped=[ln.split()[-1] for ln in open(f'/proc/{p.pid}/maps') if 'libggml-cuda' in ln]
    libsha=hashlib.sha256(open(mapped[0],'rb').read()).hexdigest()[:16] if mapped else None
    try:
        # warmup, unscored
        wu=dict(prompt='In the beginning',temperature=0,cache_prompt=False)
        (get(b+'/v1/completions',dict(wu,max_tokens=8)) if label=='k0worker' else get(b+'/completion',dict(wu,n_predict=8)))
        for rep,seq in ((0,list(prompts.items())),(1,list(reversed(list(prompts.items()))))):
            for dom,q in seq:
                t=time.perf_counter()
                if label=='k0worker':
                    r=get(b+'/v1/completions',dict(prompt=prompt(q),temperature=0,max_tokens=128,cache_prompt=False))
                    ids=r['choices'][0].get('token_ids');fr=r['choices'][0].get('finish_reason')
                else:
                    raw=get(b+'/completion',dict(prompt=prompt(q),return_tokens=True,n_predict=128,temperature=0,cache_prompt=False))
                    ids=raw['tokens'];fr=raw.get('stop_type') or 'stop'
                w=(time.perf_counter()-t)*1000
                rows.append(dict(split='frozen2',request_id=f'{dom}:r{rep}',arm=label,token_ids=ids,wall_ms=round(w,1),finish=fr,
                                 verify_flag=vflag,libcuda_sha=libsha,prompt_sha=hashlib.sha256(prompt(q).encode()).hexdigest()[:16]))
                print(label,dom,f'r{rep}','n',len(ids),'wall',round(w),flush=True)
    finally:
        (out/'frozen2abba-partial.json').write_text(json.dumps(rows))
        (out/f'{label}-manifest.json').write_text(json.dumps(dict(arm=label,cmd=cmd,env=vflag,libcuda_sha=libsha)))
        stop(p)
(out/'frozen2abba.json').write_text(json.dumps(rows))
print('FROZEN2_DONE',len(rows),flush=True)
