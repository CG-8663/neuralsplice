#!/usr/bin/env python3
"""Regenerate paper/figs/*.pdf from the pinned run registry.

Every plotted number comes from sync_paper_tables.render, the same
hash-checked computation that fills the tables, so figures cannot drift
from them. Requires matplotlib.

    python3 scripts/make_paper_figs.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_paper_tables as sync

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sync.ROOT
FIGS = ROOT / "paper" / "figs"

BLUE = "#2166ac"
GREY = "#9e9e9e"
RED = "#b2182b"
DARK = "#333333"

plt.rcParams.update({
    "font.size": 7.5,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.edgecolor": DARK,
    "axes.linewidth": 0.5,
    "pdf.fonttype": 42,
})


def fig_xkv(v):
    """Bridge against receiver-local wall time: where the cut pays and where it loses."""
    groups = [
        ("RTX 5060 Ti (MLX CUDA)", [("16K", "xkv.16k"), ("48K", "xkv.48k")]),
        ("M1 Max (MLX Vulkan)", [("64K", "xkv.64k")]),
        ("RTX 3090 receiver", [("16K", "xkv3090.16k"), ("48K", "xkv3090.48k")]),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    w, x, ticks, names = 0.38, 0, [], []
    for title, cells in groups:
        start = x
        for name, key in cells:
            local, remote = float(v[f"{key}.local"]), float(v[f"{key}.remote"])
            ax.bar(x - w / 2, local, w, color=GREY, edgecolor=DARK, linewidth=0.4,
                   label="receiver prefills alone" if x == 0 else None)
            ax.bar(x + w / 2, remote, w, color=BLUE, edgecolor=DARK, linewidth=0.4,
                   label="bridge from CUDA prefill" if x == 0 else None)
            ratio = float(v[f"{key}.speedup"])
            ax.annotate(f"{ratio:.2f}$\\times$", (x, max(local, remote)),
                        textcoords="offset points", xytext=(0, 3), ha="center",
                        fontsize=6.5, color=BLUE if ratio > 1 else RED)
            ticks.append(x)
            names.append(name)
            x += 1
        ax.text((start + x - 1) / 2, -0.24, title, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.5)
        x += 0.5
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_ylabel("buffered wall time (s)")
    ax.set_yscale("log")
    ax.set_ylim(1, 9000)
    ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_xkv.pdf")
    plt.close(fig)


def fig_cost(v, gb10):
    """Left: VERIFY cost by width. Right: what lookup yields on the GB10 panel."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    widths = [1, 2, 3, 4]
    left.plot(widths, widths, color=GREY, linestyle="--", linewidth=0.8)
    left.text(3.45, 3.62, "serial replay", color=DARK, fontsize=6.5, rotation=33, ha="center")
    left.plot(widths, [1] * 4, color=GREY, linestyle=":", linewidth=0.8)
    left.text(4.0, 1.07, "free batching", color=DARK, fontsize=6.5, ha="right")
    for tag, name, color, marker in (
        ("5060", "RTX 5060 Ti (sm_120)", RED, "s"),
        ("gb10", "GB10 (sm_121)", BLUE, "o"),
    ):
        cost = [1.0] + [float(v[f"cost.{tag}.c{w}"]) for w in (2, 3, 4)]
        left.plot(widths, cost, color=color, marker=marker, markersize=3.5,
                  linewidth=1.0, label=name)
        left.annotate(f"$c_4={cost[-1]:.2f}$", (4, cost[-1]), textcoords="offset points",
                      xytext=(4, -2), fontsize=6.5, color=color)
    left.set_xticks(widths)
    left.set_xlim(0.8, 4.75)
    left.set_ylim(0.8, 4.2)
    left.set_xlabel("VERIFY width $W$ (rows)")
    left.set_ylabel("cost in plain decode steps")
    left.legend(frameon=False, loc="upper left")

    legs = len(gb10["pairs"])
    xs = [i / 100 for i in range(0, 46)]
    right.plot([100 * x for x in xs], [1 / (1 - x) for x in xs], color=GREY,
               linestyle="--", linewidth=0.8)
    right.text(24, 1.375, "cap if VERIFY were free", color=DARK, fontsize=6.5,
               rotation=34, ha="center")
    right.axhline(1.0, color=DARK, linewidth=0.5)
    # Label positions in data coordinates; the low-yield prompts cluster.
    places = {"hedit-2": (37, 1.33), "hedit-1": (5, 1.23), "hreason-1": (15, 1.045),
              "hsum-1": (14.5, 0.975), "hcode-2": (15, 0.92), "hsum-2": (15, 0.868),
              "hcode-1": (-1.5, 0.87), "hreason-2": (-1.5, 1.14)}
    for name, p in gb10["prompts"].items():
        share = 100 * p["accepted"] / (legs * p["n_decode"])
        ok = p["speedup"] >= 1
        right.plot(share, p["speedup"], marker="o", markersize=3.5,
                   color=BLUE if ok else RED, linestyle="none")
        right.annotate(name, (share, p["speedup"]),
                       xytext=places[name], fontsize=6, va="center",
                       arrowprops={"arrowstyle": "-", "linewidth": 0.4, "color": GREY,
                                   "shrinkA": 0, "shrinkB": 2})
    right.set_xlim(-2, 45)
    right.set_ylim(0.82, 1.5)
    right.set_xlabel("accepted lookup drafts, % of emitted tokens")
    right.set_ylabel("speedup over plain decode")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    fig.savefig(FIGS / "fig_cost.pdf")
    plt.close(fig)


def main():
    pins = json.loads((ROOT / sync.PINS).read_text())
    values = sync.render(ROOT, pins).values
    FIGS.mkdir(exist_ok=True)
    fig_xkv(values)
    fig_cost(values, sync.verified(ROOT, pins["GB10HELDOUT"]))
    print("wrote", sorted(p.name for p in FIGS.glob("*.pdf")))


if __name__ == "__main__":
    sys.exit(main())
