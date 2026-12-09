"""Train and evaluate the VARnet replication on synthetic light curves.

Paper settings (Paz 2024, Section 4.1): AdamW, lr = 8.5e-5,
weight decay = 10**-5.5, 53 epochs = 1.06M unique curves (20k per epoch),
macro precision / recall / F1, 4-class and real-vs-bogus confusion matrices.

Default here is a laptop-scale run; pass --paper-scale for the full setting.

    python train.py                 # ~100k curves, laptop scale
    python train.py --paper-scale   # 53 epochs x 20,000 curves (GPU advised)

To re-score a saved model without retraining, use evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from varnet.data import fixed_set, synthetic_batch
from varnet.evaluation import full_report, macro_scores, pick_device, predict
from varnet.generator import CLASSES, make_curve
from varnet.model import VARnet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--per-epoch", type=int, default=4000, help="new synthetic curves per epoch")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--samples", type=int, default=700, help="FEFT output length (paper: 700)")
    p.add_argument("--lr", type=float, default=8.5e-5)
    p.add_argument("--wd", type=float, default=10 ** -5.5)
    p.add_argument("--val", type=int, default=2000)
    p.add_argument("--test", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--paper-scale", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.paper_scale:
        args.epochs, args.per_epoch = 53, 20000
    return args


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["val_f1"] for h in history])
    ax[1].set_title("Validation macro F1"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_examples(path):
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True)
    for c in range(4):
        for k in range(3):
            t, f, e = make_curve(c, rng)
            axes[c, k].errorbar(t, f, yerr=e, fmt=".", ms=2, lw=0.3)
            axes[c, k].set_title(CLASSES[c], fontsize=9)
    fig.supxlabel("days"); fig.supylabel("W1 flux (Jy)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device={device}  epochs={args.epochs}  curves/epoch={args.per_epoch}")

    print("building fixed validation and test sets ...")
    val_x, val_y = fixed_set(args.val, seed=10_001)
    test_x, test_y = fixed_set(args.test, seed=20_002)

    model = VARnet(samples=args.samples).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    steps = args.per_epoch // args.batch
    history, best_f1 = [], -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train(); run = 0.0
        for _ in range(steps):
            x, y = synthetic_batch(args.batch, rng)          # never-repeating data
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item()
        vloss, yt, yp = predict(model, val_x, val_y, device)
        v = macro_scores(yt, yp)
        history.append(dict(epoch=epoch, train_loss=run / steps, val_loss=vloss,
                            val_precision=v["precision"], val_recall=v["recall"], val_f1=v["f1"]))
        print(f"epoch {epoch:3d}  train {run / steps:.3f}  val loss {vloss:.3f}  "
              f"macro F1 {v['f1']:.3f}  ({time.time() - t0:.0f}s)")
        if v["f1"] > best_f1:
            best_f1 = v["f1"]
            torch.save(model.state_dict(), out / "varnet_best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out / "varnet_best.pt", map_location=device, weights_only=True))
    results = full_report(model, test_x, test_y, device, out, extra=dict(
        setting=vars(args), training_device=device, curves_seen=args.epochs * steps * args.batch))
    print(json.dumps({k: results[k] for k in ("four_class", "real_bogus", "batch_consistency")}, indent=2))
    plot_history(history, out / "training_curves.png")
    plot_examples(out / "synthetic_examples.png")
    print(f"saved results to {out}/")


if __name__ == "__main__":
    main()
