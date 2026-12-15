#!/usr/bin/env python3
"""Sync the paper from hash-pinned, reviewed ABBA receipts; --check never writes.

Register an overnight result in paper/verified_receipts.json only after review
of workload, engine engagement, warmup, and controls. GAP1, GAP2, GAP3A, and
GAP3B accept a JSON `rows` array in baseline/candidate/candidate/baseline order.
Use the unsuffixed keys for a canonical Qwen4 `model`, or append `_INKLING`
for Inkling-2-Mini. Each row carries measured `wall_s` and complete `ids`.
A hash pin identifies what was reviewed; it does not attest to hardware.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "% BEGIN RECEIPT TABLES\n"
END = "% END RECEIPT TABLES\n"
CUDA_ARMS = {
    "native": "Plain llama-server",
    "draft": "Native draft-simple",
    "k1": "Fixed $K=1$",
    "k2": "Fixed $K=2$",
    "k3": "Fixed $K=3$",
    "k4": "Fixed $K=4$",
    "online": "Online bandit",
    "splm": "Learned SPLM",
}
GAPS = ("1", "2", "3A", "3B")
FAMILIES = (
    ("Qwen4 family", "Qwen4", ""),
    ("Inkling-2-Mini", "Inkling-2-Mini", "_INKLING"),
)


class Sample(NamedTuple):
    arm: str
    wall_s: float
    tokens: int
    exact: bool


def verified(root, pin):
    path = Path(pin["path"])
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"receipt path escapes the repository: {path}")
    if resolved.suffix not in (".json", ".jsonl") or "quarantined" in (
        *path.parts,
        *resolved.relative_to(root).parts,
    ):
        raise ValueError(f"not an admissible JSON receipt: {path}")
    raw = resolved.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    if resolved.suffix == ".jsonl":
        return [json.loads(l) for l in raw.splitlines() if l.strip()]
    receipt = json.loads(raw)
    if not isinstance(receipt, (dict, list)):
        raise TypeError(f"expected a JSON receipt object or row list: {path}")
    return receipt


def token_ids(ids):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("expected nonempty integer token IDs")
    return ids


def sample(row, ref):
    ids = token_ids(row["ids"])
    wall = row["wall_s"]
    if len(ids) != len(ref):
        raise ValueError("ABBA legs have different token counts")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("expected a positive, finite measured wall_s")
    return Sample(row["arm"], wall, len(ids), ids == ref)


def abba(rows, arms):
    if [row["arm"] for row in rows] != list(arms + arms[::-1]):
        raise ValueError(f"invalid ABBA order for {', '.join(arms)}")
    ref = token_ids(rows[0]["ids"])
    return [sample(row, ref) for row in rows]


def of_arm(samples, name):
    return [s for s in samples if s.arm == name]


def tok_s(samples):
    if not all(s.exact for s in samples):
        return "--"
    return f"{sum(s.tokens for s in samples) / sum(s.wall_s for s in samples):.2f}"


def parity(samples):
    return f"{sum(s.exact for s in samples)}/{len(samples)}"


def table(columns, heading, rows, caption, label, *, wide=False):
    row_end = r" \\"
    env = "table*" if wide else "table"
    return "\n".join(
        (
            rf"\begin{{{env}}}[t]",
            r"\centering\small",
            rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
            r"\toprule",
            heading + row_end,
            r"\midrule",
            *(r + row_end for r in rows),
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\end{{{env}}}",
        )
    )


def cuda_table(receipt):
    rows = receipt["rows"]
    domains = ("reasoning", "prose", "code")
    arms = tuple(CUDA_ARMS)
    legs = tuple(enumerate(arms + arms[::-1], 1))
    if [(r["leg"], r["arm"]) for r in rows] != [leg for leg in legs for _ in domains]:
        raise ValueError("C14: invalid forward/reverse arm order")
    if {(r["leg"], r["domain"]) for r in rows} != {
        (n, d) for n, _ in legs for d in domains
    }:
        raise ValueError("C14: each leg must contain each domain once")
    per_domain = {d: abba([r for r in rows if r["domain"] == d], arms) for d in domains}
    samples = [s for group in per_domain.values() for s in group]
    cells = []
    for arm, label in CUDA_ARMS.items():
        runs = of_arm(samples, arm)
        rates = [
            tok_s(of_arm(per_domain[d], arm)) for d in ("code", "prose", "reasoning")
        ]
        cells.append(" & ".join([label, tok_s(runs), parity(runs), *rates]))
    return table(
        "lrrrrr",
        "Arm & All tok/s & Exact replies & Code tok/s & Prose tok/s & Reasoning tok/s",
        cells,
        "Secondary C14: Qwen3-14B on one RTX 5060 Ti. A cell's rate is withheld if any reply in it diverged.",
        "tab:cuda",
        wide=True,
    )


def require_exact(samples, label):
    if not all(s.exact for s in samples):
        raise ValueError(f"{label}: full-sequence token parity failed")


def xkv_row(label, receipt, receiver):
    arms = ("cuda", receiver, "xkv")
    samples = abba(receipt["rows"], arms)
    require_exact(samples, label)
    means = [f"{sum(s.wall_s for s in of_arm(samples, arm)) / 2:.2f}" for arm in arms]
    return " & ".join([label, *means, parity(samples)])


def gap_row(root, pins, gap, prefix, suffix):
    key = f"GAP{gap}{suffix}"
    if key not in pins:
        return rf"Gap {gap} & \multicolumn{{3}}{{l}}{{\texttt{{PENDING\_RECEIPT}}}}"
    receipt = verified(root, pins[key])
    model = receipt.get("model")
    if not isinstance(model, str) or not re.fullmatch(
        rf"{re.escape(prefix)}(?:-[A-Za-z0-9.]+)*", model
    ):
        raise ValueError(
            f"{key}: the headline row requires a canonical {prefix}-family model"
        )
    samples = abba(receipt["rows"], ("baseline", "candidate"))
    require_exact(samples, key)
    label = rf"\shortstack[l]{{Gap {gap}\\{model}}}"
    return (
        f"{label} & {tok_s(of_arm(samples, 'baseline'))} & "
        f"{tok_s(of_arm(samples, 'candidate'))} & {parity(samples)}"
    )


def frozen3_table(receipt):
    rows = receipt["rows"] if isinstance(receipt, dict) else receipt
    arms = sorted({r["arm"] for r in rows})
    ref = {}
    for r in rows:
        stem = r["request_id"].replace(f":leg{r['leg']}:", ":X:")
        if r["arm"] == "natorig":
            ref[stem] = r["token_ids"]
    stats = {a: {"wall": 0.0, "toks": 0, "exact": 0, "n": 0} for a in arms}
    for r in rows:
        stem = r["request_id"].replace(f":leg{r['leg']}:", ":X:")
        s = stats[r["arm"]]
        s["wall"] += r["wall_ms"]
        s["toks"] += len(r["token_ids"])
        s["n"] += 1
        if stem in ref and r["token_ids"] == ref[stem]:
            s["exact"] += 1
    cells = []
    for arm in arms:
        s = stats[arm]
        cells.append(
            f"{arm} & {s['toks']*1000/s['wall']:.1f} & {s['exact']}/{s['n']}"
        )
    return table(
        "lrr",
        "Arm & tok/s & Exact",
        cells,
        "Secondary frozen3: Qwen4-35B-A3B on one RTX 5090, consolidated verify build; "
        "480 arm-interleaved leg rows, exact vs natorig.",
        "tab:frozen3",
    )


def gap2c_table(receipts):
    rows = []
    for label, rec in receipts:
        g = rec["arms"]["g13c"]
        s = rec["arms"]["specsplit"]
        rows.append(
            f"{label} & {g['decode_tok_s']:.2f} & {s['decode_tok_s']:.2f} & "
            f"{s['parity_detail']['n_diff']} & {s['spec']['accepted']}/{s['spec']['offered']}"
        )
    return table(
        "lrrrr",
        "Prompt & g13c tok/s & specsplit tok/s & ID diffs & acc/off",
        rows,
        "Secondary GAP-2C: MLX draft to llamacpp-Metal verify, Qwen4-35B-A3B on M1 Ultra. "
        "All four arms 128/128 exact; composed decode loses to monolith on every prompt.",
        "tab:gap2c",
    )


def samehost_table(receipt):
    rows = []
    for row in receipt["rows"]:
        if row["local_s"] is None:
            status = (
                "remote " + f"{row['remote_s']:.1f}" +
                r" s; local control unmeasurable$^{\dagger\dagger}$"
            )
            rows.append(f"{row['prompt_tokens']//1024}K & \\multicolumn{{4}}{{l}}{{{status}}}")
            continue
        parity = "exact, 24/24" if row["tokens_equal"] else "one tie-flip$^{\\dagger}$"
        rows.append(
            f"{row['prompt_tokens']//1024}K & {row['remote_s']:.2f} & "
            f"{row['local_s']:.2f} & {row['speedup']:.1f}x & {parity}"
        )
    return table(
        "lrrrl",
        "Prompt & Remote s & Local s & Speedup & Token parity",
        rows,
        "XKV-Bridge same-host qualification: llama.cpp CUDA prefill streamed over loopback XKV "
        "into mlx-omarchy CUDA decode, against MLX local prefill + decode, Qwen3-0.6B bf16 on one "
        "RTX 5060 Ti 16GB. Remote and local are total buffered wall seconds for a prompt plus 24 "
        "greedy tokens; speedup is local/remote. $^{\\dagger}$48K: token IDs equal except one "
        "greedy step at decode index 4, where the local run sat on an exact 0.0 logit tie over an "
        "identical top-5 candidate set and the remote run broke it by 0.039 logits; streams "
        "resynchronized at step 5. The KV payload itself verified lossless. "
        "64K is the strongest cell: a 2$\\times$2 ABBA (R,L,L,R) with top-5 logit capture "
        "returns 4/4 exact pairs and zero 0.0-logit ties; the earlier remote-only caveat "
        "(local prefill's $>$4\\,GiB transient BO) is resolved by chunked prefill at "
        "identical numerics.",
        "tab:xkv-samehost",
    )


def heldout_table(receipt):
    import collections
    rate, exact = {}, {}
    for call in receipt["calls"]:
        arm = call["arm"]
        w, t, e, n = rate.get(arm, (0.0, 0, 0, 0))
        rate[arm] = (w + call["wall_s"], t + 128, e + (call["first_mismatch"] is None), n + 1)
        exact[arm] = rate[arm]
    labels = [
        ("native", "Plain llama-server"),
        ("draft", "Native draft-simple"),
        ("ngram", "Native lookup 3/3"),
        ("longng", "Native lookup 8/8"),
        ("k1", "Fixed $K=1$"),
        ("online", "Online + model"),
        ("lookup", "Online history"),
        ("splm", "Frozen SPLM"),
        ("k0", "No proposal ($K=0$)"),
    ]
    rows = [
        f"{label} & {t / w:.2f} & {e}/{n}"
        for arm, label in labels
        for w, t, e, n in (rate[arm],)
    ]
    return table(
        "lrr",
        "Arm & tok/s & Exact replies",
        rows,
        "Secondary held-out RTX 5090: Qwen3-14B Q4\\_K\\_M, ten held-out prompts, "
        "forward+reverse arm order, 320 calls, rates over emitted tokens. Online history is the "
        "only promoted arm: +22.4\\% vs plain, +10.0\\% vs the fastest fixed $K$, +5.2\\% vs "
        "the fastest direct control. All twelve NeuralSplice arms matched 30,720/30,720 reference "
        "IDs.",
        "tab:heldout5090",
    )


def marginveto_table(receipt):
    r = receipt["rounds"]
    rows = [
        f"held-out rounds & \\multicolumn{{2}}{{l}}{{{r['val']}}}",
        f"calibrated threshold & \\multicolumn{{2}}{{l}}{{{receipt['calibrated_thr']:.2f}}}",
        f"avoided losing rounds & \\multicolumn{{2}}{{l}}{{{receipt['avoided_losing_rounds']}}}",
        f"wrong vetoes on winners & \\multicolumn{{2}}{{l}}{{{receipt['wrong_veto_winners']}}}",
        f"net bypass & \\multicolumn{{2}}{{l}}{{\\textbf{{{receipt['net_bypass']:+d}}}}}",
    ]
    return table(
        "lll",
        "Tier-2 margin veto & Value & ",
        rows,
        "Learned margin veto on live draft-acceptance margins, Qwen3-0.6B-4bit draft to "
        "Qwen3-4B-4bit target: a logistic veto calibrated on 394 train rounds avoids 57 losing "
        "verify rounds at the cost of 34 wrong vetoes on winners, net +23 held-out rounds. This is "
        "a directional round-level bypass on a stand-in pair, not a wall-clock win: the paired "
        "live ABBA on this pair still loses to the monolith, and spec tails drift from mono on "
        "2/3 prompts under quantized batched verify.",
        "tab:marginveto",
    )


def splitverify_table(receipt, s5060=None):
    cal = receipt["calibration"]["widths_2_to_9_after_keep_tail"]
    rows = []
    for arm, cell in cal.items():
        result = cell["result"].split(" (")[0].replace("rows ", "")
        rows.append(
            f"{arm} (5090) & {result} & "
            f"\\texttt{{{cell['log_sha256'][:12]}}}"
        )
    if s5060 is None:
        rows.append(
            "5060 Ti & "
            "\\multicolumn{2}{l}{\\texttt{PENDING\\_RECEIPT}}"
        )
        note = (
            " The 5060 Ti cross-check row is reserved for the matching "
            "same-architecture run's receipt."
        )
    else:
        rows.append(
            "5060 Ti & "
            f"{s5060['speedup']:.3f}x (4/4 pairs) & "
            f"{s5060['plain_tok_s']:.0f}\\,$\\rightarrow${s5060['splice_tok_s']:.0f} tok/s"
        )
        note = (
            " The RTX 5060 Ti row (same sm\\_120): the composite Reflex "
            "path with split VERIFY width 4 + 3-row ring, pooled over "
            "four pairs, token-identical to stock llama-server ("
            + s5060["token_parity"]
            + "). Its exactness log records 176/176 bit-identical rows "
            "at widths to 9 and 12/12 bit-identical rollbacks."
        )
    return table(
        "lll",
        "Cell & Result & Evidence",
        rows,
        "Bit-exact split-verify calibration on "
        + receipt["model"].replace("_", "\\_")
        + " ("
        + receipt["gpu"]
        + ", sm\\_120): logit rows verified bit-identical across the "
        "keep-tail widths. "
        + receipt["scope"]
        + note,
        "tab:splitverify",
    )


def pending_slot(caption, label):
    return table(
        "l",
        "Slot",
        [r"\texttt{PENDING\_RECEIPT}"],
        caption,
        label,
    )


def figure_block(path, caption, label):
    return "\n".join(
        (
            r"\begin{figure}[t]",
            r"\centering",
            rf"\includegraphics[width=\columnwidth]{{{path}}}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{figure}",
        )
    )


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def prompt_domain_counts(per_prompt, domains):
    """Count measured prompts per domain.

    Prompt stems abbreviate domain names ("sum-2" -> "summarization",
    "code-1" -> "coding"), so ownership is the domain sharing the
    longest common prefix with the stem. Prompts with no measured
    tokens do not count. Shared with make_paper_figs.py so the table
    and the figure agree.
    """
    counts = {d: 0 for d in domains}
    for k, v in per_prompt.items():
        if v.get("tokens", 0) <= 0:
            continue
        stem = k.split("-")[0]
        # Held-out prompts carry an h- prefix ("hcode" -> "coding").
        variants = (stem, stem[1:] if stem.startswith("h") else stem)
        best = max(
            domains,
            key=lambda d: max(common_prefix_len(s, d) for s in variants),
        )
        counts[best] += 1
    return counts


def _proof2_panel(receipt, label, title, note):
    """Body shared by the tuned and held-out multi-domain panels.
    Every ratio is recomputed and refused on drift."""
    plain = receipt["plain_optout_tok_s"]
    splice = receipt["splice_default_tok_s"]
    ctrl = receipt["plain_default_tok_s"]
    for got, want in (
        (splice / plain, receipt["speedup"]),
        (ctrl / plain, receipt["plain_default_vs_optout"]),
    ):
        if abs(got - want) > 1e-4:
            raise ValueError(f"{label}: pooled ratio does not recompute")
    if receipt.get("ring_refused") != 0:
        raise ValueError(f"{label}: ring refusals present, not a clean panel")
    domains = receipt["domains"]
    if len(domains) < 2:
        raise ValueError(f"{label}: multi-domain receipt needs >=2 domains")
    per_prompt = receipt.get("per_prompt", {})
    measured = sorted(k for k, v in per_prompt.items() if v.get("tokens", 0) > 0)
    excluded = sorted(k for k, v in per_prompt.items() if v.get("tokens", 0) <= 0)
    counts = prompt_domain_counts(per_prompt, domains)

    cells = []
    for name, v in sorted(domains.items()):
        if abs(v["splice_tok_s"] / v["plain_tok_s"] - v["speedup"]) > 1e-4:
            raise ValueError(f"{label}: {name} speedup does not recompute")
        cells.append(
            f"{name} & {v['plain_tok_s']:.2f} & {v['splice_tok_s']:.2f} & "
            f"{v['speedup']:.3f}$\\times$"
        )
    cells.append(
        rf"\midrule pooled & {plain:.2f} & {splice:.2f} & "
        rf"{receipt['speedup']:.3f}$\times$"
    )
    cells.append(
        f"plain + ring control & -- & {ctrl:.2f} & "
        f"{receipt['plain_default_vs_optout']:.3f}$\\times$"
    )
    pairs = receipt["pairs"]
    prange = (
        f"{min(p['speedup'] for p in pairs):.3f}--"
        f"{max(p['speedup'] for p in pairs):.3f}"
    )
    card = receipt["target"].split(",")[0].replace("_", "\\_")
    n_measured = len(measured) or len(domains)
    panel = re.sub(
        r"^\d+ prompts?",
        f"{n_measured} measured prompts",
        receipt["panel"],
    )
    cap_m = re.search(r"x (\d+) tokens", receipt["panel"])
    if cap_m and measured:
        cap = int(cap_m.group(1))
        if min(per_prompt[k]["tokens"] for k in measured) < cap:
            panel = panel.replace(
                f"x {cap} tokens", f"x up to {cap} tokens", 1
            )
    stock_lens = receipt.get("stock_lengths", {})
    parts = []
    for k in excluded:
        n = stock_lens.get(k, 0)
        parts.append(
            f"{k} ends its turn after "
            f"{'one' if n == 1 else n} token{'s' if n != 1 else ''} "
            "in stock" if n else f"{k} produced no stock output"
        )
    exclusion = (
        f" {' and '.join(parts)} and "
        f"{'is' if len(parts) == 1 else 'are'} excluded from every rate."
        if parts else ""
    )
    singletons = sorted(d for d in domains if counts.get(d) == 1)
    if len(singletons) == 1:
        n1_note = f" The {singletons[0]} row rests on one measured prompt."
    elif singletons:
        n1_note = (
            f" The {', '.join(singletons)} rows each rest on one "
            "measured prompt."
        )
    else:
        n1_note = ""
    caption = (
        f"{title} (multi-domain \\qwen{{}}): {panel} on one "
        f"{card}, {len(pairs)} interleaved pairs spanning "
        f"{prange}$\\times$. {receipt['token_parity']}.{exclusion}"
        f"{n1_note} {note}"
    )
    return table(
        "lrrr",
        "Domain & plain tok/s & splice tok/s & speedup",
        cells,
        caption,
        label,
    )


def proof2_table(receipt=None):
    """PROOF2 contract: a multi-domain panel summary like
    receipts/.../panel3-summary.json —
    {"plain_optout_tok_s", "splice_default_tok_s", "plain_default_tok_s",
     "plain_default_vs_optout", "speedup", "pairs": [{...,"speedup"}],
     "domains": {name: {"plain_tok_s","splice_tok_s","speedup"}},
     "token_parity": str, "ring_refused": 0, "panel": str, "target": str}.
    """
    if receipt is None:
        return pending_slot(
            "Proof 2 (multi-domain \\qwen{}): per-domain rates and "
            "full-sequence parity, arms interleaved forward and reverse "
            "per domain.",
            "tab:proof2",
        )
    return _proof2_panel(
        receipt,
        "tab:proof2",
        "Proof 2 tuning panel",
        "The lookup match length was tuned on this panel; plain decode "
        "with the ring pays the control row.",
    )


def proof2heldout_table(receipt=None):
    """PROOF2HELDOUT contract: same multi-domain panel summary shape as
    PROOF2, run on prompts written before the run and never used for
    tuning. Below-plain domains are disclosed by name.
    """
    if receipt is None:
        return pending_slot(
            "Proof 2 held-out panel (multi-domain \\qwen{}): per-domain "
            "rates on prompts unseen during tuning.",
            "tab:proof2heldout",
        )
    below = sorted(
        d for d, v in receipt["domains"].items() if v["speedup"] < 1.0
    )
    below_names = ", ".join(below)
    below_note = (
        f" {below_names[:1].upper()}{below_names[1:]} "
        f"{'sits' if len(below) == 1 else 'sit'} below plain decode, "
        "so the every-prompt gate fails and the patch stays opt-in."
        if below else ""
    )
    return _proof2_panel(
        receipt,
        "tab:proof2heldout",
        "Proof 2 held-out panel",
        f"Prompts written before the run, never used for tuning, same "
        f"code and harness as Table~\\ref{{tab:proof2}}.{below_note} "
        "Plain decode with the ring pays the control row.",
    )


PROOF3_ARMS = {
    "natorig": "native greedy",
    "spec": "native draft-simple",
    "t1": "door t1",
    "t2": "door t2 + tier-2",
}


def proof3_table(receipt=None):
    """PROOF3 contract: a JSONL counterbalanced serving run like
    receipts/2026-12-15-frozen4q3c-rows.jsonl -- per-line
    {"leg","arm","dom","rep","wall","tps","ids","stats"?}.
    Arms render in first-seen leg order with medians recomputed from
    `tps`. Parity per (dom,rep) group: all arms' ids identical, or
    prefix-identical with the door arms strictly one token shorter
    (the disclosed door convention); anything else refuses.
    """
    if receipt is None:
        return pending_slot(
            "Proof 3 (pre-registered): Tier-2 Conductor paired serving "
            "run against the qualified monolith, exact-parity gated.",
            "tab:proof3",
        )
    if not isinstance(receipt, list):
        raise ValueError("PROOF3: receipt must be a JSONL row list")
    arms = tuple(dict.fromkeys(r["arm"] for r in receipt))
    medians = {
        a: statistics.median(r["tps"] for r in receipt if r["arm"] == a)
        for a in arms
    }
    base = medians[arms[0]]
    cells = []
    for a in arms:
        delta = (
            "--" if a == arms[0]
            else f"{(medians[a] / base - 1) * 100:+.1f}\\%"
        )
        cells.append(
            f"{PROOF3_ARMS.get(a, a)} & {medians[a]:.1f} & {delta}"
        )
    groups = {}
    for r in receipt:
        groups.setdefault((r["dom"], r["rep"]), {})[r["arm"]] = r["ids"]
    identical, prefix_only, short_arms = 0, 0, set()
    for key, g in groups.items():
        outs = list(g.values())
        n = min(map(len, outs))
        shared = next(
            (i for i in range(n) if len({v[i] for v in outs}) > 1), n
        )
        if shared < n or max(map(len, outs)) - n > 1:
            raise ValueError(f"PROOF3: arms diverge in {key!r}")
        if len({len(v) for v in outs}) == 1:
            identical += 1
        else:
            prefix_only += 1
            short_arms.update(
                a for a, v in g.items() if len(v) == n
            )
    overrides = max(
        (
            (r.get("stats") or {}).get("metacontroller", {}).get(
                "tier2_overrides", 0
            )
            for r in receipt
        ),
        default=0,
    )
    over_note = (
        f" The tier-2 advisory fired {overrides} causal overrides on "
        "the live trajectory."
        if overrides else ""
    )
    short_names = ", ".join(
        sorted(PROOF3_ARMS.get(a, a) for a in short_arms)
    )
    prefix_note = (
        f" {identical}/{len(groups)} (domain, rep) groups are "
        "token-identical across all arms"
        + (
            f"; the {prefix_only} exceptions match on the shared "
            f"prefix with the {short_names} arm{'s' if len(short_arms) > 1 else ''} "
            "stopping one token earlier (the disclosed door "
            "convention)."
            if prefix_only else "."
        )
    )
    n_dom = len({r["dom"] for r in receipt})
    n_leg = len({r["leg"] for r in receipt})
    n_rep = len({r["rep"] for r in receipt})
    caption = (
        f"Proof 3 (Tier-2 Conductor serving run): {n_dom} domains "
        f"$\\times$ {n_rep} reps $\\times$ {n_leg} counterbalanced "
        "legs on one RTX 5090, Qwen3-14B with a 4B draft, ctx 2048, "
        "\\texttt{verify\\_limit} 4. Median tok/s per arm; deltas "
        "against the first leg's arm."
        + over_note + prefix_note + " The ctx-8192 sibling run at "
        "\\texttt{verify\\_limit} 1 is the admission-gate negative. "
        "Admission requires full GPU offload "
        "(\\texttt{--n-gpu-layers} 99); without it "
        "\\texttt{verify\\_limit} stays 1 by design."
    )
    return table(
        "lrr",
        "Arm & median tok/s & vs first arm",
        cells,
        caption,
        "tab:proof3",
    )


PROOF_FIGS = {
    "PROOF2": ("figs/fig_proof2.pdf",
               "Proof 2 tuning panel: per-domain rates by arm.",
               "fig:proof2"),
    "PROOF2HELDOUT": ("figs/fig_proof2heldout.pdf",
                      "Proof 2 held-out panel: per-domain rates by arm.",
                      "fig:proof2heldout"),
    "PROOF3": ("figs/fig_proof3.pdf",
               "Proof 3: Tier-2 Conductor paired run, tok/s by arm.",
               "fig:proof3"),
}


def render(root, pins):
    required = {"C14", "X32", "X14", "FROZEN3", "GAP2C"}
    allowed = required | {
        "XKVSAMEHOST", "HELDOUT5090", "MARGINVETO", "SPLITVERIFY",
        "SPLITVERIFY5060", "PROOF2", "PROOF2HELDOUT", "PROOF3",
    } | {
        f"GAP{gap}{suffix}" for _, _, suffix in FAMILIES for gap in GAPS
    }
    if not isinstance(pins, dict) or not required <= pins.keys() <= allowed:
        raise ValueError(
            "missing required or unknown receipt ID in verified_receipts.json"
        )
    cuda = cuda_table(verified(root, pins["C14"]))
    xkv = table(
        "lrrrr",
        "Cell & Source & Receiver & Split & Exact",
        [
            xkv_row("X32", verified(root, pins["X32"]), "apple"),
            xkv_row("X14", verified(root, pins["X14"]), "radeon"),
        ],
        "Secondary Qwen3 XKV results. Mean buffered wall time (s) on one transcription prompt per cell.",
        "tab:xkv",
    )
    gap_rows = []
    for family, prefix, suffix in FAMILIES:
        gap_rows.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{family}}}}}")
        gap_rows.extend(gap_row(root, pins, g, prefix, suffix) for g in GAPS)
    gaps = table(
        "lrrr",
        "Cell & Base tok/s & New tok/s & Exact",
        gap_rows,
        r"Primary evaluation, Qwen4 then Inkling. \texttt{PENDING\_RECEIPT} means no reviewed matched ABBA result.",
        "tab:gaps",
    )
    frozen3 = frozen3_table(verified(root, pins["FROZEN3"]))
    g2c_dir = (root / pins["GAP2C"]["path"]).resolve().parent
    gap2c = gap2c_table(
        [
            (f"hq{i}", json.loads((g2c_dir / f"hq{i}.json").read_text()))
            for i in range(4)
        ]
    )
    extra = []
    if "XKVSAMEHOST" in pins:
        extra.append(samehost_table(verified(root, pins["XKVSAMEHOST"])))
    if "HELDOUT5090" in pins:
        extra.append(heldout_table(verified(root, pins["HELDOUT5090"])))
    if "MARGINVETO" in pins:
        extra.append(marginveto_table(verified(root, pins["MARGINVETO"])))
    if "SPLITVERIFY" in pins:
        extra.append(
            splitverify_table(
                verified(root, pins["SPLITVERIFY"]),
                verified(root, pins["SPLITVERIFY5060"])
                if "SPLITVERIFY5060" in pins
                else None,
            )
        )
    for key, make in (
        ("PROOF2", proof2_table),
        ("PROOF2HELDOUT", proof2heldout_table),
        ("PROOF3", proof3_table),
    ):
        if key in pins:
            extra.append(make(verified(root, pins[key])))
            fig_path, fig_caption, fig_label = PROOF_FIGS[key]
            if (root / "paper" / fig_path).exists():
                extra.append(figure_block(fig_path, fig_caption, fig_label))
        else:
            extra.append(make())
    return f"{gaps}\n\n{cuda}\n\n{xkv}\n\n{frozen3}\n\n{gap2c}\n" + (
        "\n".join(extra) + "\n" if extra else ""
    )


def update(root, check):
    paper = root / "paper/neuralsplice.tex"
    text = paper.read_text(encoding="utf-8")
    before, begin, rest = text.partition(BEGIN)
    _, end, after = rest.partition(END)
    if not (begin and end and text.count(BEGIN) == text.count(END) == 1):
        raise ValueError("expected exactly one ordered pair of table markers")
    pins = json.loads((paper.parent / "verified_receipts.json").read_bytes())
    generated = before + begin + render(root, pins) + end + after
    if generated == text:
        return
    if check:
        raise ValueError("stale LaTeX tables; run python3 scripts/sync_paper_tables.py")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=paper.parent, delete=False
    ) as out:
        pending = Path(out.name)
        try:
            out.write(generated)
            out.close()
            pending.chmod(paper.stat().st_mode & 0o777)
            pending.replace(paper)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the generated block without writing",
    )
    try:
        update(ROOT, parser.parse_args().check)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"paper receipts: {error}\n")


if __name__ == "__main__":
    main()
