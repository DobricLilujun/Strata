#!/usr/bin/env python3
"""Draw the DeepSeek-V4.1-Flash context figure for a Jetson AGX Thor.

  docs/images/thor-deepseek-ctx.png
    prefill tok/s against the context window, decode tok/s against the context window,
    and the warm-up inside the first request (the engine's own STAT stream).

Reads docs/bench-results/2026-12-28-jetson-thor-sm110-deepseek-v41/results-thor1.json and
.../serve-thor1.txt.  Okabe-Ito palette, legend below the panels, no clipped text.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.environ.get("STRATA_REPO", "/home/sedanrobot2/strata-thor-work")
OUT = os.path.join(REPO, "docs/bench-results/2026-12-28-jetson-thor-sm110-deepseek-v41")
IMG = os.path.join(REPO, "docs/images")
BLUE, ORANGE, GREEN, VGRAY = "#0072B2", "#E69F00", "#009E73", "#666666"


def stat_stream():
    """The engine's STAT progress lines, de-duplicated (one per checkpoint, not per token)."""
    rows, prev = [], None
    with open(os.path.join(OUT, "serve-thor1.txt")) as f:
        for ln in f:
            if ln.startswith("STAT") and ln != prev:
                prev = ln
                g = dict(re.findall(r"(\w+)=([-0-9.]+)", ln))
                rows.append({k: float(v) for k, v in g.items()})
    return rows


def main():
    rows = json.load(open(os.path.join(OUT, "results-thor1.json")))["rows"]
    ctx = [r["context"] for r in rows]
    pre = [r["prefill_tok_s"] for r in rows]
    dec = [r["decode_tok_s"] for r in rows]
    stats = stat_stream()

    fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.1))
    lbl = ["4K", "16K", "32K", "64K", "128K"]
    x = range(len(ctx))

    ax[0].plot(x, pre, "-o", color=BLUE, lw=2, ms=7)
    for i, v in enumerate(pre):
        ax[0].annotate("%.0f" % v, (i, v), textcoords="offset points", xytext=(0, 9),
                       ha="center", fontsize=8, color=BLUE)
    ax[0].set_title("Prompt read (prefill)", fontsize=10)
    ax[0].set_ylabel("tokens / s")

    ax[1].plot(x, dec, "-o", color=ORANGE, lw=2, ms=7)
    ax[1].plot([0], [dec[0]], "o", mfc="white", mec=ORANGE, mew=2, ms=10,
               label="first request (cold expert cache)")
    for i, v in enumerate(dec):
        ax[1].annotate("%.1f" % v, (i, v), textcoords="offset points", xytext=(0, 9),
                       ha="center", fontsize=8, color=ORANGE)
    ax[1].set_ylim(0, max(dec) * 1.25)
    ax[1].set_title("Generation (decode)", fontsize=10)
    ax[1].set_ylabel("tokens / s")

    n = range(1, len(stats) + 1)
    ax[2].plot(n, [s["tok_s"] for s in stats], "-o", color=GREEN, lw=1.6, ms=3.5,
               label="decode tok/s")
    ax[2].set_ylim(0, max(s["tok_s"] for s in stats) * 1.2)
    ax2 = ax[2].twinx()
    ax2.plot(n, [s["vram_hit"] * 100 for s in stats], "--", color=VGRAY, lw=1.4,
             label="experts resident in VRAM (%)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% of expert lookups", color=VGRAY, fontsize=9)
    ax[2].set_title("Across the run, checkpoint by checkpoint", fontsize=10)
    ax[2].set_ylabel("tokens / s", color=GREEN)
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, frameon=False)

    for a in (ax[0], ax[1], ax[2]):
        a.set_xticks(list(x) if a is not ax[2] else list(n)[::12])
        a.set_xticklabels(lbl if a is not ax[2] else [str(v) for v in list(n)[::12]], fontsize=9)
        a.set_xlabel("server context window", fontsize=9) if a is not ax[2] else a.set_xlabel(
            "STAT checkpoints", fontsize=9)
        a.grid(alpha=0.25, ls=":")
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False) if a is ax[2] else a.spines["right"].set_visible(False)
    ax[0].legend(["IQ1_S + Engram, 6 experts per word, kv=fp4"], fontsize=8,
                 loc="lower right", frameon=False)
    ax[1].legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("DeepSeek-V4.1-Flash-1214 IQ1_S on a Jetson AGX Thor (sm_110) — 199.71 GiB of weights, "
                 "122.8 GiB of memory", fontsize=11)
    fig.text(0.5, 0.028, "one conversation; GEN with no sampling keys (the engine's default); "
                         "every request reads its whole prompt (STRATA_DS4_REUSE=0); one slot, so decode is per-conversation",
             ha="center", fontsize=8, color=VGRAY)
    fig.text(0.5, 0.010, "the drops in the right panel are the start of each new request; "
                         "the 4 K row carries the cold expert cache because the ladder ran ascending",
             ha="center", fontsize=8, color=VGRAY)
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    path = os.path.join(IMG, "thor-deepseek-ctx.png")
    fig.savefig(path, dpi=150)
    print("写出 %s（STAT %d 点）" % (path, len(stats)))


if __name__ == "__main__":
    main()
