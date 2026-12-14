"""frozen3 palindromic ABBA: 8 arms x mirrored legs (ABCD...DCBA), prompts fwd then
rev per leg, warmed, cache_prompt=false, strict 128. Managed K0 = splice stack on
new splice-core (EOG emit fix) + build239 libs. No scoring changes in flight."""
from pathlib import Path
import subprocess as sp,sys,time,json,socket,os,urllib.request as u,hashlib
root=Path('NSBENCH'); out=root/os.environ.get('F3OUT','frozen3');out.mkdir(exist_ok=True)
model=root/'models/qwen4-35b-a3b-iq3xxs-00001-of-00002.gguf';dflash=root/'matching.gguf'
srv=root/'build239/bin/llama-server'; vpy=root/'venv/bin/python'
prompts=json.load(open(root/'frozen3-prompts.json'))['prompts']
def prompt(q):return '<|im_start|>user\n'+q+' /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
PLAIN_US='4993'
PIN=dict(LS_CUDA_VERIFY='1',LS_Q4_SPLIT_VERIFY='1')
def envm(extra):
    return os.environ|dict(
        PATH=str(root)+':/usr/bin:/bin',LLAMA_ARG_LOG_VERBOSITY='4',
        LS_LLAMA_SERVER_BIN=str(srv),
        LS_LLAMACPP_BIN=str(root/'worker/ls-worker-llamacpp'),
        SPLICE_CORE_BIN=str(root/'splice-core-eog'),
        HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='0',
        LLAMA_ARG_THREADS='4',LLAMA_ARG_THREADS_BATCH='4',
        LD_LIBRARY_PATH=str(root/'build239/bin'),XDG_RUNTIME_DIR=str(out))|extra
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
NGRAM=['--spec-type','ngram-simple','--spec-ngram-simple-size-n','8','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1']
DFL=['--spec-type','draft-dflash','--model-draft',str(dflash)]
K0=[str(vpy),'-m','layersplice.splice_cli','serve','--model',str(model),'--n-ctx','8192','--splice-only','--metacontroller','on','--meta-weights',str(root/'oracle/force-k0.bin'),'--meta-max-k','8']
ARMS={
 'natorig':(BASE,dict(LS_CUDA_VERIFY='0')),
 'fplain':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'force-0-plain.splm'))),
 'ngram8':(BASE+NGRAM,PIN),
 'dflash':(BASE+DFL,PIN),
 'k0':(K0,PIN),
 'learned':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'resident-dev.splm'))),
 'dfdrop':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'force-2-dflash.splm'),LS_REFLEX_PLAIN_US=PLAIN_US)),
 'combined':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'resident-dev.splm'),LS_REFLEX_PLAIN_US=PLAIN_US)),
 'f1res':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'force-1-ngram.splm'))),
 'f2res':(BASE+COMB,dict(PIN,LS_REFLEX_POLICY=str(root/'force-2-dflash.splm'))),
}
PRIMARY=['natorig','fplain','ngram8','dflash','k0','learned','dfdrop','combined','f1res','f2res']
legs=sys.argv[1:] or PRIMARY+PRIMARY[::-1]
doms=list(prompts.items())
rows=[];input_ids={}
for li,label in enumerate(legs):
    cmd,ev=ARMS[label];log=out/f'leg{li}-{label}.log'
    try:b,p=boot(cmd,log,ev)
    except Exception as e:print(label,'BOOTFAIL',e,flush=True);continue
    penv=open(f'/proc/{p.pid}/environ','rb').read().split(b'\0')
    vflag=[e.decode() for e in penv if e.startswith(b'LS_') or e.startswith(b'SPLICE')]
    mapped={}
    for ln in open(f'/proc/{p.pid}/maps'):
        if '.so' in ln and ('libllama' in ln or 'libggml' in ln): mapped[ln.split()[-1].strip()]=None
    libshas={Path(k).name:hashlib.sha256(open(k,'rb').read()).hexdigest()[:16] for k in mapped}
    log_start=log.stat().st_size
    try:
        k0=label=='k0'
        try:
            if k0:get(b+'/v1/completions',dict(prompt='In the beginning',max_tokens=8,temperature=0,cache_prompt=False,return_tokens=True))
            else:get(b+'/completion',dict(prompt='In the beginning',n_predict=8,temperature=0,cache_prompt=False))
        except Exception as e: print(label,'WARMUPFAIL',e,flush=True)
        if not input_ids and not k0:
            for dom,q in doms:
                r=get(b+'/tokenize',{'content':prompt(q),'add_special':True})
                input_ids[dom]=r.get('tokens');assert input_ids[dom]
        for rep,seq in ((0,doms),(1,list(reversed(doms)))):
            for dom,q in seq:
                t=time.perf_counter()
                try:
                    if k0:
                        r=get(b+'/v1/completions',dict(prompt=prompt(q),temperature=0,max_tokens=128,cache_prompt=False,return_tokens=True))
                        ch=r['choices'][0];ids=ch.get('token_ids');fr=ch.get('finish_reason');tm={}
                    else:
                        raw=get(b+'/completion',dict(prompt=prompt(q),return_tokens=True,n_predict=128,temperature=0,cache_prompt=False))
                        ids=raw['tokens'];fr=raw.get('stop_type') or 'stop';tm=raw.get('timings') or {}
                except Exception as e:
                    ids=None;fr='error:'+str(e)[:80];tm={}
                w=(time.perf_counter()-t)*1000
                rows.append(dict(split='frozen3',request_id=f'{dom}:leg{li}:r{rep}',arm=label,leg=li,
                                 input_ids=input_ids.get(dom),token_ids=ids,
                                 text_nonempty=bool(ids),error=ids is None,
                                 wall_ms=round(w,1),
                                 predicted_ms=tm.get('predicted_ms'),predicted_n=tm.get('predicted_n'),
                                 proposed=tm.get('draft_n'),accepted=tm.get('draft_n_accepted'),
                                 finish=fr,
                                 prompt_sha=hashlib.sha256(prompt(q).encode()).hexdigest()[:16],
                                 verify_env=vflag,libcuda_sha=libshas.get('libggml-cuda.so'),libshas=libshas))
                print(label,f'leg{li}',dom,f'r{rep}','n',len(ids) if ids else 'ERR','wall',round(w),
                      'prop',tm.get('draft_n'),'acc',tm.get('draft_n_accepted'),flush=True)
    finally:
        (out/'frozen3-partial.json').write_text(json.dumps(rows))
        seg=log.read_bytes()[log_start:].decode('utf-8','replace')
        (out/f'leg{li}-{label}-seg.log').write_text(seg)
        req=[l for l in seg.splitlines() if 'requested=' in l]
        byp=[l for l in seg.splitlines() if 'bypass draft KV' in l]
        (out/f'leg{li}-{label}-manifest.json').write_text(json.dumps(dict(arm=label,leg=li,cmd=cmd,env=vflag,libshas=libshas,
            requested_lines=len(req),bypass_lines=len(byp))))
        stop(p)
(out/'frozen3.json').write_text(json.dumps(rows))
print('FROZEN3_DONE',len(rows),flush=True)
