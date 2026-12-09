"""Evaluation shared by train.py and evaluate.py."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .data import collate, preprocess
from .generator import CLASSES, make_curve

PAPER_REFERENCE = dict(
    note="Paper metrics are on 231 REAL NEOWISE sources, not synthetic data",
    four_class=dict(precision=0.918, recall=0.910, f1=0.914, accuracy=0.922),
    real_bogus=dict(precision=0.973, recall=0.975, f1=0.974, accuracy=0.974),
)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    """GPU work is asynchronous; wait for it before reading a timer."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, xs, ys, device):
    """Return (mean cross-entropy, y_true, y_pred) over pre-batched data."""
    model.eval()
    preds, loss = [], 0.0
    for x, y in zip(xs, ys):
        logits = model(x.to(device))
        loss += F.cross_entropy(logits, y.to(device), reduction="sum").item()
        preds.append(logits.argmax(1).cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(preds).numpy()
    return loss / len(y_true), y_true, y_pred


def macro_scores(y_true, y_pred) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return dict(precision=float(pr), recall=float(rc), f1=float(f1),
                accuracy=float((y_true == y_pred).mean()))


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% percentile bootstrap intervals for macro F1 and accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, accs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        f1s[b] = f1_score(y_true[i], y_pred[i], average="macro", zero_division=0)
        accs[b] = (y_true[i] == y_pred[i]).mean()
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(f1_95ci=q(f1s), accuracy_95ci=q(accs), n_boot=n_boot)


@torch.no_grad()
def batch_consistency(model, device, n: int = 256, seed: int = 99) -> dict:
    """Classify the same curves one at a time and as one batch. With
    fixed-length padding the two must agree."""
    model.eval()
    rng = np.random.default_rng(seed)
    curves = [preprocess(*make_curve(int(c), rng)) for c in rng.integers(0, 4, n)]
    batched = torch.softmax(model(collate(curves).to(device)), 1).cpu()
    single = torch.cat([torch.softmax(model(collate([c]).to(device)), 1).cpu()
                        for c in curves])
    return dict(curves=n,
                label_changes=int((batched.argmax(1) != single.argmax(1)).sum()),
                max_probability_difference=float((batched - single).abs().max()))


@torch.no_grad()
def time_inference(model, x, device, repeats: int = 20) -> dict:
    model.eval()
    x = x.to(device)
    for _ in range(3):
        model(x)
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    sync(device)
    per_source = (time.perf_counter() - start) / (repeats * x.shape[0])
    return dict(microseconds_per_source=per_source * 1e6, batch_size=int(x.shape[0]),
                device=device, machine=platform.platform(), processor=platform.processor())


def plot_cm(cm, labels, title, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def full_report(model, test_x, test_y, device, out: Path, extra: dict | None = None) -> dict:
    """Score the test set, write metrics.json and the confusion matrices."""
    _, y_true, y_pred = predict(model, test_x, test_y, device)
    rb_true, rb_pred = (y_true > 0).astype(int), (y_pred > 0).astype(int)
    cm4 = confusion_matrix(y_true, y_pred, labels=range(4))
    cm2 = confusion_matrix(rb_true, rb_pred, labels=[0, 1])

    results = dict(extra or {})
    results.update(
        device=device,
        test_set="synthetic, held out (seed 20002)",
        test_size=int(len(y_true)),
        input_length=int(test_x[0].shape[-1]),
        four_class={**macro_scores(y_true, y_pred), **bootstrap_ci(y_true, y_pred),
                    "confusion": cm4.tolist()},
        real_bogus={**macro_scores(rb_true, rb_pred), **bootstrap_ci(rb_true, rb_pred),
                    "confusion": cm2.tolist()},
        batch_consistency=batch_consistency(model, device),
        inference=time_inference(model, test_x[0], device),
        paper_reference=PAPER_REFERENCE,
    )
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_cm(cm4, [c.title() for c in CLASSES], "4-class (synthetic test set)",
            out / "confusion_4class.png")
    plot_cm(cm2, ["Null", "Variable"], "Real vs. bogus (synthetic test set)",
            out / "confusion_real_bogus.png")
    return results
