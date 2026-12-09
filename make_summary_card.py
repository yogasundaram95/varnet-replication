"""Render results/summary_card.png from results/metrics.json.

    python make_summary_card.py                  # uses results/
    python make_summary_card.py --results path

The card's numbers come straight from metrics.json, so the headline figure
always matches the latest evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from varnet.generator import CLASSES

BG, FG, MUTED, ACCENT = "#0f172a", "#e2e8f0", "#94a3b8", "#93c5fd"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    res = Path(p.parse_args().results)
    m = json.loads((res / "metrics.json").read_text())
    four = m["four_class"]
    cm = np.asarray(four["confusion"])
    lo, hi = four.get("f1_95ci", [None, None])

    fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.10, 0.14, 0.38, 0.72])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "#1e293b")
    names = [c.title() for c in CLASSES]
    ax.set_xticks(range(4), names, rotation=20, color=FG, fontsize=11)
    ax.set_yticks(range(4), names, color=FG, fontsize=11)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=11)
    ax.set_ylabel("True", color=MUTED, fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    x = 0.54
    fig.text(x, 0.74, "VARnet replication", color=FG, fontsize=28, weight="bold")
    fig.text(x, 0.65, "NEOWISE light-curve classification", color=ACCENT, fontsize=16)
    fig.text(x, 0.47, f"Macro F1 {four['f1']:.3f}", color=FG, fontsize=26, weight="bold")
    ci = f"95% CI {lo:.3f}–{hi:.3f} · " if lo is not None else ""
    fig.text(x, 0.40, f"{ci}held-out synthetic test ({m['test_size']:,} curves)",
             color=MUTED, fontsize=12)
    fig.text(x, 0.24, "PyTorch · wavelet + learned Fourier CNN", color=MUTED, fontsize=12)
    seen = m.get("curves_seen")
    if seen:
        fig.text(x, 0.19, f"{seen / 1e6:.2f}M training curves", color=MUTED, fontsize=12)
    fig.savefig(res / "summary_card.png", facecolor=BG)
    plt.close(fig)
    print(f"wrote {res / 'summary_card.png'}")


if __name__ == "__main__":
    main()
