"""Preprocessing (Paz 2024, Section 2.2) and batching."""
from __future__ import annotations

import numpy as np
import torch

from .generator import CLASSES, TOTAL_DAYS, ZERO_POINT_JY, make_curve

# Every curve is zero-padded to this fixed length, in training AND inference.
# The network is not padding-invariant (ReLU(bias) is non-zero on padded
# positions and the FEFT normalises by the padded length), so padding to the
# longest curve *in the batch* made a star's prediction depend on which other
# stars shared its batch. A fixed length removes that dependence.
# The generator produces at most 1,150 points per curve; 1,152 keeps it even
# for the wavelet transform.
MAX_LEN = 1152


def iqr(x: np.ndarray) -> float:
    q75, q25 = np.percentile(x, [75, 25])
    return float(q75 - q25) or 1e-12


def magnitude_to_flux(mag: np.ndarray, mag_err: np.ndarray | None = None):
    """Paper Eq. 1: Vega magnitude -> flux density in Jy, using the WISE W1
    zero point (309.54 Jy, Jarrett et al. 2011; the paper's Eq. 1 prints
    309.25, but Algorithm 2 and the generator use 309.54). The same constant
    is used for synthetic and real data. If `mag_err` is given, also returns
    the propagated flux uncertainty."""
    mag = np.asarray(mag, dtype=float)
    flux = ZERO_POINT_JY * 10 ** (-mag / 2.5)
    if mag_err is None:
        return flux
    return flux, flux * np.log(10) / 2.5 * np.asarray(mag_err, dtype=float)


def preprocess(t: np.ndarray, flux: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Return a (3, T) array: [brightness, uncertainty, time].
    Eq. 2-4: flux -> arcsinh((flux - median) / IQR)
    Eq. 5:   err  -> arcsinh(err / IQR(flux))
    time     -> (t - t0) / 4000
    Real NEOWISE magnitudes must first be converted with `magnitude_to_flux`."""
    order = np.argsort(t)
    t, flux, err = t[order], flux[order], err[order]
    scale = iqr(flux)
    f = np.arcsinh((flux - np.median(flux)) / scale)
    e = np.arcsinh(err / scale)
    tt = (t - t[0]) / TOTAL_DAYS
    return np.stack([f, e, tt]).astype(np.float32)


def collate(series: list[np.ndarray], length: int = MAX_LEN) -> torch.Tensor:
    """Zero-pad a list of (3, T_i) arrays to a fixed (B, 3, length).
    The output for one curve is identical whether it is batched alone or with
    others. Curves longer than `length` raise an error rather than being
    silently truncated."""
    if length % 2:
        raise ValueError("length must be even for the wavelet transform")
    out = np.zeros((len(series), 3, length), np.float32)
    for i, s in enumerate(series):
        if s.shape[1] > length:
            raise ValueError(
                f"curve has {s.shape[1]} points, more than the fixed input length "
                f"{length}; bin or split it before classifying")
        out[i, :, : s.shape[1]] = s
    return torch.from_numpy(out)


def synthetic_batch(batch_size: int, rng: np.random.Generator):
    """Balanced batch generated on demand (pseudo-online learning, Sec 2.3)."""
    labels = rng.integers(0, len(CLASSES), batch_size)
    series = [preprocess(*make_curve(int(y), rng)) for y in labels]
    return collate(series), torch.from_numpy(labels.astype(np.int64))


def fixed_set(n: int, seed: int):
    """A reproducible held-out synthetic set, generated in chunks."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for start in range(0, n, 256):
        x, y = synthetic_batch(min(256, n - start), rng)
        xs.append(x); ys.append(y)
    return xs, ys
