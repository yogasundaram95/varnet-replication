"""Re-score a saved VARnet model on the held-out synthetic test set.

    python evaluate.py                  # uses results/varnet_best.pt
    python evaluate.py --results path   # another results folder

Rewrites <results>/metrics.json and the two confusion-matrix figures. The
training settings already stored in metrics.json are kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from varnet.data import fixed_set
from varnet.evaluation import full_report, pick_device
from varnet.model import VARnet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--test", type=int, default=4000)
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    args = p.parse_args()

    res = Path(args.results)
    device = args.device or pick_device()
    state = torch.load(res / "varnet_best.pt", map_location=device, weights_only=True)
    model = VARnet(samples=state["feft.alpha"].numel()).to(device)
    model.load_state_dict(state)

    keep = {}
    old = res / "metrics.json"
    if old.exists():
        prev = json.loads(old.read_text())
        keep = {k: prev[k] for k in ("setting", "curves_seen", "training_device") if k in prev}
        if "training_device" not in keep and "device" in prev:
            keep["training_device"] = prev["device"]

    test_x, test_y = fixed_set(args.test, seed=20_002)
    r = full_report(model, test_x, test_y, device, res, extra=keep)
    f = r["four_class"]
    print(f"4-class macro F1 {f['f1']:.4f}  (95% CI {f['f1_95ci'][0]:.4f}-{f['f1_95ci'][1]:.4f})  "
          f"accuracy {f['accuracy']:.4f}")
    print(f"real/bogus macro F1 {r['real_bogus']['f1']:.4f}")
    print(f"batch consistency: {r['batch_consistency']}")
    print(f"wrote {res / 'metrics.json'}")


if __name__ == "__main__":
    main()
