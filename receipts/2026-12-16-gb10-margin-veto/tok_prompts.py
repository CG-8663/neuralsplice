#!/usr/bin/env python3
"""Chat-template and tokenize every prompt with a stock llama-server. usage: tok_prompts.py PORT prompts.json OUT_DIR"""
import json
import sys
import time
import urllib.request

port, prompts, out = int(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
base = f"http://127.0.0.1:{port}"


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


deadline = time.time() + 300
while True:
    try:
        urllib.request.urlopen(base + "/health", timeout=2).read()
        break
    except Exception:  # noqa: BLE001
        if time.time() > deadline:
            sys.exit("tokenizer server never came up")
        time.sleep(0.5)
for group in prompts.values():
    for name, text in group.items():
        prompt = post("/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
        ids = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        assert len(ids) > 8, (name, ids)
        with open(f"{out}/ids-{name}.json", "w") as f:
            json.dump(ids, f)
        print(name, len(ids), "tokens", repr(prompt[-40:]))
