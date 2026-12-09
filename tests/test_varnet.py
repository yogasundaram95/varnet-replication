"""Fast checks for the VARnet replication. Run with: pytest -q"""
from pathlib import Path

import numpy as np
import pytest
import torch

from varnet.data import MAX_LEN, collate, magnitude_to_flux, preprocess, synthetic_batch
from varnet.generator import CLASSES, ZERO_POINT_JY, make_curve, time_sampling
from varnet.model import BIOR22_HI, BIOR22_LO, FEFT, VARnet

ROOT = Path(__file__).resolve().parents[1]


def curves(n, seed=0):
    rng = np.random.default_rng(seed)
    return [preprocess(*make_curve(int(c), rng)) for c in rng.integers(0, 4, n)]


# ------------------------------------------------------------- generator ---
def test_generator_never_exceeds_input_length():
    assert max(len(time_sampling(np.random.default_rng(s))) for s in range(2000)) <= MAX_LEN


@pytest.mark.parametrize("label", range(len(CLASSES)))
def test_every_class_produces_valid_curves(label):
    rng = np.random.default_rng(label)
    for _ in range(20):
        t, f, e = make_curve(label, rng)
        assert len(t) == len(f) == len(e) >= 10
        assert np.all(np.isfinite(f)) and np.all(e > 0)
        assert np.all(np.diff(t) > 0)


# ----------------------------------------------------------------- data ---
def test_collate_has_fixed_shape():
    x = collate(curves(5))
    assert x.shape == (5, 3, MAX_LEN)


def test_collate_rejects_too_long_curves():
    with pytest.raises(ValueError):
        collate([np.zeros((3, MAX_LEN + 2), np.float32)])


def test_batch_has_labels_for_every_curve():
    x, y = synthetic_batch(8, np.random.default_rng(0))
    assert x.shape[0] == y.shape[0] == 8 and y.dtype == torch.int64


def test_magnitude_to_flux_uses_generator_zero_point():
    assert magnitude_to_flux(0.0) == pytest.approx(ZERO_POINT_JY)
    flux, err = magnitude_to_flux(np.array([10.0]), np.array([0.1]))
    assert err[0] == pytest.approx(flux[0] * np.log(10) / 2.5 * 0.1)


# ---------------------------------------------------------------- model ---
def test_wavelet_filters_match_pywavelets():
    pywt = pytest.importorskip("pywt")
    w = pywt.Wavelet("bior2.2")
    np.testing.assert_allclose(w.dec_lo, BIOR22_LO)
    np.testing.assert_allclose(w.dec_hi, BIOR22_HI)


def test_feft_output_shape():
    assert FEFT(32)(torch.randn(2, 4, 100)).shape == (2, 4, 32)


def test_prediction_does_not_depend_on_batch_mates():
    """Regression test: with per-batch padding, a star's prediction changed
    with the other stars in its batch."""
    torch.manual_seed(0)
    model = VARnet(samples=64).eval()
    cs = curves(12, seed=3)
    with torch.no_grad():
        batched = model(collate(cs))
        single = torch.cat([model(collate([c])) for c in cs])
    torch.testing.assert_close(batched, single, rtol=1e-4, atol=1e-5)


def test_saved_weights_load():
    path = ROOT / "results" / "varnet_best.pt"
    if not path.exists():
        pytest.skip("no saved model")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = VARnet(samples=state["feft.alpha"].numel())
    model.load_state_dict(state)
    with torch.no_grad():
        assert model(collate(curves(2))).shape == (2, 4)
