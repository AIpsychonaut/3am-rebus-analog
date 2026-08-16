"""Study 2 actuators. Does not replace precision_collapse.py (v1).

Write attenuation (primary):
    h_out' = h_in + β (h_out - h_in)
β=1 identity; β<1 weakens the block write and spares the incoming carry.

Attention precision (Plan B only): scale Q by 1/sqrt(τ) so attention logits
are divided by τ.
"""
from __future__ import annotations

import math

import numpy as np

LATE_BAND = list(range(20, 28))  # 20–27 inclusive; v1 hook 23 sits inside
EARLY_BAND = list(range(4, 12))  # 4–11
BETAS = [1.00, 0.90, 0.80, 0.70]
PRIMARY_BETA = 0.80
ATTN_TAUS = [1.0, 1.3, 1.6, 2.0]
INTEGRITY_FLOOR = 0.90


def write_attenuate(h_in: np.ndarray, h_out: np.ndarray, beta: float) -> np.ndarray:
    h_in = np.asarray(h_in, dtype=np.float64)
    h_out = np.asarray(h_out, dtype=np.float64)
    return h_in + float(beta) * (h_out - h_in)


def write_rms(h_in: np.ndarray, h_out: np.ndarray) -> float:
    d = np.asarray(h_out, dtype=np.float64) - np.asarray(h_in, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d) + 1e-12))


def q_scale_for_tau(tau: float) -> float:
    """Multiply Q by this to divide attention logits by τ."""
    t = float(tau)
    if t <= 0:
        raise ValueError("tau must be positive")
    return 1.0 / math.sqrt(t)


def check() -> None:
    rng = np.random.default_rng(0)
    h_in = rng.normal(size=(2, 8, 16))
    write = rng.normal(size=(2, 8, 16)) * 0.3
    h_out = h_in + write
    assert np.allclose(write_attenuate(h_in, h_out, 1.0), h_out)
    assert np.allclose(write_attenuate(h_in, h_out, 0.0), h_in)
    mid = write_attenuate(h_in, h_out, 0.8)
    assert np.allclose(mid, h_in + 0.8 * write)
    # Spare the carry: result stays closer to h_in than full collapse-to-mean would.
    h_bar = np.mean(h_out, axis=(0, 1), keepdims=True)
    collapsed = h_bar + 0.8 * (h_out - h_bar)
    dist_write = float(np.mean((mid - h_in) ** 2))
    dist_amp = float(np.mean((collapsed - h_in) ** 2))
    assert dist_write < dist_amp
    assert abs(q_scale_for_tau(1.0) - 1.0) < 1e-12
    assert abs(q_scale_for_tau(4.0) - 0.5) < 1e-12
    assert LATE_BAND[0] == 20 and LATE_BAND[-1] == 27 and 23 in LATE_BAND
    assert PRIMARY_BETA == 0.80
    print("rebus_v2: ok")


if __name__ == "__main__":
    check()
