"""Build the real-prose ABBA corpus: real HumanEval / GSM8K / ShareGPT
prompts -> one JSONL of {"id", "prompt", "max_tokens", "source"}.

No `datasets` dependency — pulls raw public files:
  humaneval  github.com/openai/human-eval .../HumanEval.jsonl.gz
  gsm8k      github.com/openai/grade-school-math .../test.jsonl
  sharegpt   hf.co anon8231489123/ShareGPT_Vicuna_unfiltered
             (big; only the first --n-sharegpt conversations are kept)

usage:
  python tools/make_real_corpus.py --out corpus.jsonl \
      [--n-humaneval 164] [--n-gsm8k 200] [--n-sharegpt 200]
"""

import argparse
import gzip
import json
import urllib.request


def get(url, dest=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if dest:
        open(dest, "wb").write(data)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-sharegpt", type=int, default=200)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=384)
    ap.add_argument("--sharegpt-max-tokens", type=int, default=384)
    ap.add_argument("--humaneval-max-tokens", type=int, default=256)
    a = ap.parse_args()

    rows = []

    he = get("https://raw.githubusercontent.com/openai/human-eval/"
             "master/data/HumanEval.jsonl.gz")
    for line in gzip.decompress(he).decode().splitlines()[:a.n_humaneval]:
        d = json.loads(line)
        rows.append({"id": d["task_id"], "source": "humaneval",
                     "prompt": "# Complete this function.\n" + d["prompt"],
                     "max_tokens": a.humaneval_max_tokens})

    gs = get("https://raw.githubusercontent.com/openai/grade-school-math/"
             "master/grade_school_math/data/test.jsonl")
    for i, line in enumerate(gs.decode().splitlines()[:a.n_gsm8k]):
        d = json.loads(line)
        rows.append({"id": f"gsm8k-{i}", "source": "gsm8k",
                     "prompt": d["question"] + "\nAnswer:",
                     "max_tokens": a.gsm8k_max_tokens})

    try:
        sg = json.loads(get(
            "https://huggingface.co/datasets/anon8231489123/"
            "ShareGPT_Vicuna_unfiltered/resolve/main/"
            "ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json"))
        n = 0
        for conv in sg:
            if n >= a.n_sharegpt:
                break
            msgs = conv.get("conversations") or []
            if msgs and msgs[0].get("from") == "human":
                text = msgs[0]["value"].strip()
                if 20 < len(text) < 12000:
                    rows.append({"id": f"sharegpt-{conv.get('id', n)}",
                                 "source": "sharegpt", "prompt": text,
                                 "max_tokens": a.sharegpt_max_tokens})
                    n += 1
    except Exception as e:  # noqa: BLE001 - big file; note and continue
        print(f"[corpus] sharegpt skipped: {e}")

    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(dict(Counter(r["source"] for r in rows)), "->", a.out)


if __name__ == "__main__":
    main()
