"""Prefix-resident (CoRE/APP) handoff stream sizes vs full streams at 16K-64K.

For each model, token count and encoding this prints the full XKV stream and the
resident-hit stream (only the tail crosses; the shared prefix stays on the
decode node) with wire-ceiling transfer times per link. `--receipt PATH` writes
the same numbers as JSON. `--config PATH` adds rows for a real Hugging Face
config.json — including a hybrid's recurrent STATE frames — so a mainstream
pairing (a consumer NVIDIA prefill host, an Apple Silicon decode host) is priced
on its actual model, not a stand-in.

usage: PYTHONPATH=xkv-bridge:xkv-bridge/tools python xkv-bridge/tools/residency_win.py \
    [--tail N] [--config CONFIG.json ...] [--receipt PATH]
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

from cost_table import CHUNK, FORMATS, MODELS, TOKENS

from xkv import costmodel, node, wire

TAIL = 256  # the new turn; the preceding tokens are the resident shared prefix
LENGTHS = sorted({*TOKENS, 32768})


def delta_desc(desc: wire.Descriptor, prefix: int) -> wire.Descriptor:
    return replace(desc, prefix_hash="resident", tail_offset_tokens=prefix, extra={**desc.extra, "prefix_hit": True})


def _row(name: str, desc: wire.Descriptor, enc: str, tail: int) -> dict | None:
    # A tail that is not a strict subsequence of the prompt leaves no resident
    # prefix: the hit arm would be a full stream (or, past it, a negative
    # tail_offset_tokens that inflates stream_bytes), so the row is skipped
    # rather than priced as a meaningless ratio.
    if not 0 < tail < desc.n_tokens:
        return None
    full = costmodel.stream_bytes(desc, CHUNK)
    hit = costmodel.stream_bytes(delta_desc(desc, desc.n_tokens - tail), CHUNK)
    return {
        "model": name,
        "n_tokens": desc.n_tokens,
        "encoding": enc,
        "tail_tokens": tail,
        "full_bytes": full,
        "hit_bytes": hit,
        "ratio": hit / full,
        "links": {
            link.name: {"full_s": link.transfer_s(full), "hit_s": link.transfer_s(hit)}
            for link in costmodel.LINKS.values()
        },
    }


def rows(tail: int = TAIL, configs: list[str] = ()) -> list[dict]:
    out, skipped = [], set()
    for name, (layers, h, d) in MODELS.items():
        for n in LENGTHS:
            for enc, fmt in FORMATS.items():
                desc = wire.Descriptor(name, layers, h, d, d, "split_half", 5e5, n, 0, fmt, fmt)
                row = _row(name, desc, enc, tail)
                if row is None:
                    skipped.add(n)
                else:
                    out.append(row)
    for path in configs:
        c = node.model_config(path)
        name = Path(path).stem
        for n in LENGTHS:
            for enc, fmt in FORMATS.items():
                row = _row(name, node.descriptor(c, n, model_id=name, k=fmt), enc, tail)
                if row is None:
                    skipped.add(n)
                else:
                    out.append(row)
    if skipped:
        print(f"residency_win: --tail {tail} leaves no resident prefix at token counts "
              f"{sorted(skipped)}; those rows are skipped, not priced", file=sys.stderr)
    return out


def main() -> None:
    args = sys.argv[1:]
    tail = int(args[args.index("--tail") + 1]) if "--tail" in args else TAIL
    configs = [args[i + 1] for i, a in enumerate(args) if a == "--config"]
    data = rows(tail, configs)
    if "--receipt" in args:
        Path(args[args.index("--receipt") + 1]).write_text(
            json.dumps(
                {
                    "bench": "prefix-resident handoff stream sizes",
                    "tail_tokens": tail,
                    "configs": configs,
                    "note": "wire-ceiling times from costmodel.LINKS, not measured runs",
                    "rows": data,
                },
                indent=1,
            )
        )
        return
    links = list(costmodel.LINKS.values())
    head = " | ".join(f"{link.name} full→hit" for link in links)
    print(f"| Model | Tokens | Enc | Full MiB | Hit MiB | {head} |")
    print("|---|---|---|---|---|" + "---|" * len(links))
    for r in data:
        times = " | ".join(
            f"{r['links'][link.name]['full_s']:.3f}→{r['links'][link.name]['hit_s']:.3f} s" for link in links
        )
        print(
            f"| {r['model']} | {r['n_tokens']} | {r['encoding']} | {r['full_bytes'] / 2**20:.1f} "
            f"| {r['hit_bytes'] / 2**20:.1f} | {times} |"
        )


if __name__ == "__main__":
    main()
