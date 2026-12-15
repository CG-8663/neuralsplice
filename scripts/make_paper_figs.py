#!/usr/bin/env python3
"""Regenerate paper/figs/*.pdf from the pinned run registry.

Reads the same receipt files verified_receipts.json pins (with the same
sha256 check the table synchronizer uses) so the figures cannot drift
from the tables. Requires matplotlib.

    python3 scripts/make_paper_figs.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_paper_tables import prompt_domain_counts

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figs"

BLUE = "#2166ac"
GREY = "#9e9e9e"
RED = "#b2182b"
DARK = "#333333"

plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "figure.dpi": 200,
    "axes.edgecolor": DARK,
    "axes.linewidth": 0.5,
})


def verified(root, name):
    pin = json.loads((root / "paper" / "verified_receipts.json").read_text())[name]
    path = root / pin["path"]
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    assert got == pin["sha256"], f"{name}: pin mismatch for {path}"
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in data.splitlines() if l.strip()]
    return json.loads(data)


def fig_samehost(receipt):
    rows = [r for r in receipt["rows"] if r["local_s"] is not None]
    ctx = [r["prompt_tokens"] // 1024 for r in rows]
    local = [r["local_s"] for r in rows]
    remote = [r["remote_s"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(3.2, 1.9))
    w = 0.38
    ax.bar([i - w / 2 for i in x], local, w, label="MLX local prefill+decode",
           color=GREY, edgecolor=DARK, linewidth=0.4)
    ax.bar([i + w / 2 for i in x], remote, w, label="XKV remote prefill + local decode",
           color=BLUE, edgecolor=DARK, linewidth=0.4)
    for i, r in enumerate(rows):
        ax.annotate(f"{r['speedup']:.1f}x", (i + w / 2, r["remote_s"]),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=6.5, color=BLUE, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{c}K" for c in ctx])
    ax.set_xlabel("prompt tokens")
    ax.set_ylabel("buffered wall time (s)")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_samehost.pdf")
    plt.close(fig)


def fig_heldout(receipt):
    rate = {}
    for call in receipt["calls"]:
        arm = call["arm"]
        w, t, e, n = rate.get(arm, (0.0, 0, 0, 0))
        rate[arm] = (w + call["wall_s"], t + 128,
                     e + (call["first_mismatch"] is None), n + 1)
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
    names, rates, exact = [], [], []
    for arm, label in labels:
        w, t, e, n = rate[arm]
        names.append(label.replace("$", ""))
        rates.append(t / w)
        exact.append(e == n)
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    y = range(len(names))
    colors = [BLUE if ok else GREY for ok in exact]
    hatches = ["" if ok else "//" for ok in exact]
    bars = ax.barh(list(y), rates, color=colors, edgecolor=DARK, linewidth=0.4)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    for i, r in enumerate(rates):
        ax.annotate(f"{r:.1f}", (r, i), textcoords="offset points",
                    xytext=(3, 0), va="center", fontsize=6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("emitted tok/s")
    ax.axvline(rates[0], color=RED, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_heldout.pdf")
    plt.close(fig)


def fig_frozen3(receipt):
    rows = receipt["rows"] if isinstance(receipt, dict) else receipt
    stats = {}
    for r in rows:
        s = stats.setdefault(r["arm"], {"wall": 0.0, "toks": 0})
        s["wall"] += r["wall_ms"]
        s["toks"] += len(r["token_ids"])
    arms = sorted(stats)
    rates = [stats[a]["toks"] * 1000 / stats[a]["wall"] for a in arms]
    fig, ax = plt.subplots(figsize=(3.2, 1.9))
    colors = [BLUE if a == "dflash" else GREY for a in arms]
    ax.bar(arms, rates, color=colors, edgecolor=DARK, linewidth=0.4)
    for i, r in enumerate(rates):
        ax.annotate(f"{r:.0f}", (i, r), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=5.8)
    ax.set_ylabel("tok/s")
    ax.set_ylim(0, max(rates) * 1.18)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_frozen3.pdf")
    plt.close(fig)


def _proof2_panel_fig(receipt, out):
    """Shared body for the tuned and held-out multi-domain panels:
    grouped bars, plain vs splice per domain, speedup annotated."""
    domains = sorted(receipt["domains"])
    plain = [receipt["domains"][d]["plain_tok_s"] for d in domains]
    splice = [receipt["domains"][d]["splice_tok_s"] for d in domains]
    counts = prompt_domain_counts(receipt.get("per_prompt", {}), domains)
    fig, ax = plt.subplots(figsize=(3.2, 1.9))
    x = list(range(len(domains)))
    w = 0.38
    ax.bar([i - w / 2 for i in x], plain, w, label="plain decode",
           color=GREY, edgecolor=DARK, linewidth=0.4)
    ax.bar([i + w / 2 for i in x], splice, w, label="splice",
           color=BLUE, edgecolor=DARK, linewidth=0.4)
    for i, d in enumerate(domains):
        sp = receipt['domains'][d]['speedup']
        ax.annotate(f"{sp:.2f}x",
                    (i + w / 2, splice[i]), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=6.5,
                    color=BLUE if sp >= 1.0 else RED, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{d[:4]}.\n({counts[d]})" if counts[d] == 1 else f"{d[:4]}."
        for d in domains
    ])
    ax.axhline(0, color=DARK, linewidth=0.4)
    ax.set_ylabel("tok/s")
    ax.set_ylim(0, max(splice) * 1.2)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / out)
    plt.close(fig)


def fig_proof2(receipt):
    """Proof 2 tuning panel (multi-domain Qwen4)."""
    _proof2_panel_fig(receipt, "fig_proof2.pdf")


def fig_proof2heldout(receipt):
    """Proof 2 held-out panel (multi-domain Qwen4)."""
    _proof2_panel_fig(receipt, "fig_proof2heldout.pdf")


PROOF3_LABELS = {
    "natorig": "native\ngreedy",
    "spec": "native\ndraft-simple",
    "t1": "door t1",
    "t2": "door t2\n+ tier-2",
}


def fig_proof3(receipt):
    """Proof 3 (Tier-2 Conductor): median tok/s per arm from the
    counterbalanced serving run, delta vs the native arm annotated.

    Receipt contract: JSONL row list with {"arm","tps"} per row.
    """
    import statistics
    arms = tuple(dict.fromkeys(r["arm"] for r in receipt))
    medians = [
        statistics.median(r["tps"] for r in receipt if r["arm"] == a)
        for a in arms
    ]
    base = medians[0]
    fig, ax = plt.subplots(figsize=(3.2, 1.9))
    colors = [GREY if a in ("natorig", "spec") else BLUE for a in arms]
    ax.bar(range(len(arms)), medians, color=colors, edgecolor=DARK,
           linewidth=0.4)
    for i, (a, m) in enumerate(zip(arms, medians)):
        delta = f"{m:.1f}" if a == arms[0] else f"{m / base - 1:+.1%}"
        ax.annotate(delta, (i, m), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=5.8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([PROOF3_LABELS.get(a, a) for a in arms])
    ax.set_ylabel("median tok/s")
    ax.set_ylim(0, max(medians) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_proof3.pdf")
    plt.close(fig)


def main():
    pins = json.loads((ROOT / "paper" / "verified_receipts.json").read_text())
    FIGS.mkdir(exist_ok=True)
    fig_samehost(verified(ROOT, "XKVSAMEHOST"))
    fig_heldout(verified(ROOT, "HELDOUT5090"))
    fig_frozen3(verified(ROOT, "FROZEN3"))
    if "PROOF2" in pins:
        fig_proof2(verified(ROOT, "PROOF2"))
    if "PROOF2HELDOUT" in pins:
        fig_proof2heldout(verified(ROOT, "PROOF2HELDOUT"))
    if "PROOF3" in pins:
        fig_proof3(verified(ROOT, "PROOF3"))
    print("wrote", sorted(p.name for p in FIGS.glob("*.pdf")))


if __name__ == "__main__":
    sys.exit(main())
