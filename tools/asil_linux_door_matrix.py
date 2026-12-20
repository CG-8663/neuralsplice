#!/usr/bin/env python3
"""Apple Silicon Linux engine-door serving matrix."""
from __future__ import annotations
import argparse, concurrent.futures, json, statistics, sys, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any
WEATHER_TOOL=[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
def _get(url,timeout):
  with urllib.request.urlopen(url,timeout=timeout) as r: return json.loads(r.read())
def _chat(door,body,timeout):
  url=f"{door.rstrip('/')}/v1/chat/completions"
  req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
  with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read())
def _sse(door,body,timeout):
  url=f"{door.rstrip('/')}/v1/chat/completions"
  req=urllib.request.Request(url,data=json.dumps({**body,"stream":True}).encode(),headers={"Content-Type":"application/json"})
  deltas=[]
  with urllib.request.urlopen(req,timeout=timeout) as r:
    for raw in r:
      if raw.startswith(b"data:"): 
        chunk=raw[5:].strip()
        if chunk==b"[DONE]": break
        deltas.append(json.loads(chunk))
  return len(deltas),deltas
def _err(e):
  return {"http":e.code} if isinstance(e,urllib.error.HTTPError) else {"error":str(e)}
def pick_model(door,timeout,prefer):
  if prefer: return prefer
  for e in _get(f"{door.rstrip('/')}/v1/models",timeout).get("data") or []:
    mid=(e.get("id") or "").strip()
    if mid and not e.get("alias_of"): return mid
  raise ValueError("no model advertised")
def conductor_files(state_dir):
  if not state_dir: return []
  root=Path(state_dir).expanduser()
  return sorted(p.name for p in root.glob("conductor-*.json")) if root.is_dir() else []
def run(args):
  door=args.door.rstrip("/")
  out={"door":door,"host_matrix":"asil-linux-15128"}
  try: out["health"]=_get(f"{door}/health",args.timeout)
  except Exception as e: print(json.dumps({"error":str(e)})); return 2
  try:
    out["models"]=_get(f"{door}/v1/models",args.timeout)
    model=pick_model(door,args.timeout,args.model); out["model"]=model
  except Exception as e:
    out["models_error"]=_err(e); print(json.dumps(out,indent=2)); return 1
  out["conductor_advisories"]=conductor_files(args.state_dir)
  ok_all=True
  try:
    t0=time.perf_counter(); base=_chat(door,{"model":model,"messages":[{"role":"user","content":"hi /no_think"}],"max_tokens":8,"temperature":0},args.timeout)
    out["buffered_s"]=round(time.perf_counter()-t0,3); out["buffered_len"]=len((base["choices"][0]["message"].get("content") or ""))
  except urllib.error.HTTPError as err:
    out["buffered_error"]=err.code; print(json.dumps(out,indent=2)); return 1
  try:
    t0=time.perf_counter(); nd,ds=_sse(door,{"model":model,"messages":[{"role":"user","content":"1 2 3 /no_think"}],"max_tokens":12,"temperature":0},args.timeout)
    out["sse"]={"ok":True,"deltas":nd,"wall_s":round(time.perf_counter()-t0,3)}
  except Exception as e:
    ok_all=False; nd=0
    out["sse"]={"ok":False,**_err(e)}
  thread=[{"role":"user","content":"name NEMO /no_think"},{"role":"assistant","content":"ok"}]
  mt=[]
  try:
    for i in range(args.multiturn):
      thread.append({"role":"user","content":f"name? {i} /no_think"})
      t1=time.perf_counter(); reply=_chat(door,{"model":model,"messages":list(thread),"max_tokens":16,"temperature":0},args.timeout)
      mt.append(round(time.perf_counter()-t1,3)); thread.append(reply["choices"][0]["message"])
    out["multiturn"]={"ok":True,"times_s":mt}
  except Exception as e:
    ok_all=False; out["multiturn"]={"ok":False,"times_s":mt,**_err(e)}
  def job(ix):
    t=time.perf_counter(); _chat(door,{"model":model,"messages":[{"role":"user","content":f"c{ix} /no_think"}],"max_tokens":8,"temperature":0},args.timeout); return time.perf_counter()-t
  t0=time.perf_counter(); conc=[]; failed={}
  with concurrent.futures.ThreadPoolExecutor(args.concurrent) as ex:
    futs={ex.submit(job,ix):ix for ix in range(args.concurrent)}
    for f in concurrent.futures.as_completed(futs):
      try: conc.append(f.result())
      except Exception as e: failed[str(futs[f])]=_err(e)
  out["concurrent"]={"n":args.concurrent,"ok":len(conc),"wall_s":round(time.perf_counter()-t0,3),
                     "p50_s":round(statistics.median(conc),3) if conc else None}
  if failed: ok_all=False; out["concurrent"]["failed"]=failed
  try:
    tr=_chat(door,{"model":model,"messages":[{"role":"user","content":"Paris weather tool /no_think"}],"tools":WEATHER_TOOL,"max_tokens":64,"temperature":0},args.timeout)
    c=tr["choices"][0]; out["tools"]={"ok":True,"finish":c.get("finish_reason"),"tool_calls":bool(c["message"].get("tool_calls"))}
  except Exception as e: ok_all=False; out["tools"]={"ok":False,**_err(e)}
  try:
    th=_chat(door,{"model":model,"messages":[{"role":"user","content":"2+2"}],"max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":True}},args.timeout)
    m=th["choices"][0]["message"]; rc=(m.get("reasoning_content") or "").strip(); ct=(m.get("content") or "").strip()
    out["reasoning"]={"ok":True,"has_rc":bool(rc),"separated":bool(rc) and rc!=ct}
  except Exception as e: ok_all=False; out["reasoning"]={"ok":False,**_err(e)}
  print(json.dumps(out,indent=2)); return 0 if ok_all and nd>0 else 1
def main():
  p=argparse.ArgumentParser(); p.add_argument("--door",default="http://127.0.0.1:18092"); p.add_argument("--model"); p.add_argument("--multiturn",type=int,default=3); p.add_argument("--concurrent",type=int,default=3); p.add_argument("--timeout",type=float,default=180.0); p.add_argument("--state-dir"); return run(p.parse_args())
if __name__=="__main__": sys.exit(main())
