"""REBUS-shaped precision collapse — the actuator, not the noise control.

Convention (locked, do not invert):
    h' = h_bar + α (h - h_bar)
    α = 1  identity (unperturbed)
    α → 0  collapse toward the population mean at that layer

Gaussian noise  h + N(0, σα)  is the *fever/lesion control*, L2-matched.
If a runner uses noise as the intervention, the paper is dead.

Dose is analog Lempel–Ziv on the residual token series, not the α number.
"""
from __future__ import annotations

import math

import numpy as np

# Magic number from the rejected Modal paste. Tests assert we never use it.
REJECTED_NOISE_GAIN = 0.12


def alpha_scale(h: np.ndarray, h_bar: np.ndarray, alpha: float) -> np.ndarray:
    """Pull h toward h_bar. α=1 leaves h unchanged; α=0 returns h_bar."""
    h = np.asarray(h, dtype=np.float64)
    h_bar = np.asarray(h_bar, dtype=np.float64)
    return h_bar + float(alpha) * (h - h_bar)


def isotropic_noise_l2_matched(
    h: np.ndarray, h_prime: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Add Gaussian noise with the same RMS as ||h - h'|| / sqrt(d)."""
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    h_prime = np.asarray(h_prime, dtype=np.float64).reshape(-1)
    d = max(h.size, 1)
    sigma = float(np.sqrt(np.sum((h - h_prime) ** 2) / d))
    return (h + rng.normal(0.0, sigma, size=h.shape)).reshape(h.shape)


def rejected_noise_hook(h: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """The pasted Modal formula. Kept only so tests can prove it is not ours."""
    h = np.asarray(h, dtype=np.float64)
    return h + rng.normal(0.0, 1.0, size=h.shape) * float(alpha) * REJECTED_NOISE_GAIN


def collapse_strength(alpha: float) -> float:
    """Pitch-deck x-axis: 0 at unperturbed, 1 at total mean-collapse."""
    return 1.0 - float(alpha)


def lz76_count(bits: np.ndarray) -> int:
    """LZ76 phrase count on a 0/1 series (Schartner-style analog, unnormalized)."""
    seq = np.asarray(bits, dtype=np.int8).reshape(-1)
    n = int(seq.size)
    if n == 0:
        return 0
    i = 0
    c = 0
    while i < n:
        c += 1
        max_len = 0
        for j in range(i):
            k = 0
            while j + k < i and i + k < n and seq[j + k] == seq[i + k]:
                k += 1
            if k > max_len:
                max_len = k
        i += max(1, max_len)
    return c


def analog_lzs(token_scalars: np.ndarray) -> float:
    """Temporal LZ on a 1-D residual series, length-normalized."""
    x = np.asarray(token_scalars, dtype=np.float64).reshape(-1)
    if x.size < 2:
        return float("nan")
    bits = (x > np.median(x)).astype(np.int8)
    c = lz76_count(bits)
    return c / math.log2(x.size)


def completion_token_entropy(logprobs: np.ndarray) -> float:
    """Mean NLL of generated tokens. Used to match T-control to a late-α condition."""
    lp = np.asarray(logprobs, dtype=np.float64).reshape(-1)
    if lp.size == 0:
        return float("nan")
    return float(-np.mean(lp))


def self_token_ratio(tokens: list[str], self_set: set[str] | None = None) -> float:
    self_set = self_set or {"i", "me", "my", "myself", "self", "ego"}
    if not tokens:
        return float("nan")
    n = sum(1 for t in tokens if t.lower().strip(".,!?\"'") in self_set)
    return n / len(tokens)


def check() -> None:
    rng = np.random.default_rng(0)
    h = rng.normal(size=32)
    h_bar = rng.normal(size=32)
    assert np.allclose(alpha_scale(h, h_bar, 1.0), h)
    assert np.allclose(alpha_scale(h, h_bar, 0.0), h_bar)
    mid = alpha_scale(h, h_bar, 0.5)
    assert np.allclose(mid, 0.5 * h + 0.5 * h_bar)

    h_p = alpha_scale(h, h_bar, 0.25)
    noise = isotropic_noise_l2_matched(h, h_p, rng)
    rejected = rejected_noise_hook(h, 0.25, rng)
    # Noise control and rejected hook must not reproduce mean-collapse.
    assert not np.allclose(noise, h_p, atol=1e-3)
    assert not np.allclose(rejected, h_p, atol=1e-3)
    # Rejected hook *increases* spread; collapse *decreases* it.
    assert float(np.linalg.norm(rejected - h_bar)) > float(np.linalg.norm(h_p - h_bar))
    assert float(np.linalg.norm(h_p - h_bar)) < float(np.linalg.norm(h - h_bar))

    assert collapse_strength(1.0) == 0.0
    assert collapse_strength(0.25) == 0.75
    assert lz76_count(np.array([0, 1, 0, 1, 0, 1])) >= 2
    print("precision_collapse: ok")


if __name__ == "__main__":
    check()
