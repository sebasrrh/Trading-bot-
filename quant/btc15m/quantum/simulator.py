"""Exact batched statevector simulator (numpy, CPU).

A batch of B states on n qubits is a complex array of shape (B, 2, ..., 2)
with one axis per qubit (qubit 0 is axis 1). Gates act on one axis (or two,
for CNOT) for the whole batch at once, with per-sample angles where needed
(data encoding). Exact: no shots unless ``sample_shots`` is used, so finite
shot noise can be studied separately.

Conventions: RY(t) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]],
RX(t) = [[cos t/2, -i sin t/2], [-i sin t/2, cos t/2]],
RZ(t) = diag(e^{-it/2}, e^{it/2}); Z expectation <Z_i> = P(0) - P(1).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def zero_state(batch: int, n: int) -> np.ndarray:
    psi = np.zeros((batch,) + (2,) * n, dtype=np.complex128)
    psi[(slice(None),) + (0,) * n] = 1.0
    return psi


def _rot_matrices(kind: str, theta: np.ndarray) -> np.ndarray:
    """(B, 2, 2) rotation matrices for angles theta of shape (B,)."""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    m = np.empty(theta.shape + (2, 2), dtype=np.complex128)
    if kind == "ry":
        m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -s, s, c
    elif kind == "rx":
        m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -1j * s, -1j * s, c
    elif kind == "rz":
        m[..., 0, 0], m[..., 1, 1] = np.exp(-0.5j * theta), np.exp(0.5j * theta)
        m[..., 0, 1] = m[..., 1, 0] = 0.0
    else:
        raise ValueError(kind)
    return m


def rot(psi: np.ndarray, kind: str, q: int, theta) -> np.ndarray:
    """Apply a rotation on qubit q; theta is a scalar or one angle per sample."""
    B = psi.shape[0]
    th = np.broadcast_to(np.asarray(theta, dtype=np.float64), (B,))
    m = _rot_matrices(kind, th)
    x = np.moveaxis(psi, q + 1, 1)  # (B, 2, rest...)
    shp = x.shape
    x = x.reshape(B, 2, -1)
    y = np.einsum("bij,bjk->bik", m, x)
    return np.moveaxis(y.reshape(shp), 1, q + 1)


def cnot(psi: np.ndarray, c: int, t: int) -> np.ndarray:
    out = psi.copy()
    idx1 = [slice(None)] * psi.ndim
    idx1[c + 1] = 1
    sub = out[tuple(idx1)]  # control = 1
    tt = t + 1 - (1 if t > c else 0)  # target axis after removing the control axis
    out[tuple(idx1)] = np.flip(sub, axis=tt)
    return out


def cz(psi: np.ndarray, a: int, b: int) -> np.ndarray:
    out = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[a + 1], idx[b + 1] = 1, 1
    out[tuple(idx)] *= -1.0
    return out


def probs(psi: np.ndarray) -> np.ndarray:
    """(B, 2**n) computational-basis probabilities (Born rule)."""
    return (np.abs(psi) ** 2).reshape(psi.shape[0], -1)


def expect_z(psi: np.ndarray) -> np.ndarray:
    """(B, n) expectation values <Z_i>."""
    p = np.abs(psi) ** 2
    n = psi.ndim - 1
    out = np.empty((psi.shape[0], n))
    for q in range(n):
        m = np.moveaxis(p, q + 1, 1).reshape(psi.shape[0], 2, -1).sum(axis=2)
        out[:, q] = m[:, 0] - m[:, 1]
    return out


def flat(psi: np.ndarray) -> np.ndarray:
    return psi.reshape(psi.shape[0], -1)


def sample_shots(p: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Empirical probabilities from ``shots`` measurements per sample."""
    out = np.empty_like(p)
    for i in range(p.shape[0]):
        out[i] = rng.multinomial(shots, p[i] / p[i].sum()) / shots
    return out


def z_from_probs(p: np.ndarray, n: int) -> np.ndarray:
    """<Z_i> from (B, 2**n) probabilities (e.g. after shot sampling)."""
    t = p.reshape((p.shape[0],) + (2,) * n)
    out = np.empty((p.shape[0], n))
    for q in range(n):
        m = np.moveaxis(t, q + 1, 1).reshape(p.shape[0], 2, -1).sum(axis=2)
        out[:, q] = m[:, 0] - m[:, 1]
    return out


def entangle(psi: np.ndarray, n: int, pattern: str) -> np.ndarray:
    """Entangling block: 'ring', 'linear', 'full' (CNOTs) or 'none'."""
    if pattern == "none" or n < 2:
        return psi
    if pattern == "linear":
        pairs = [(i, i + 1) for i in range(n - 1)]
    elif pattern == "ring":
        pairs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    elif pattern == "full":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        raise ValueError(pattern)
    for c, t in pairs:
        psi = cnot(psi, c, t)
    return psi


def encode_angles(psi: np.ndarray, x: np.ndarray, kind: str = "ry", scale: float = 1.0) -> np.ndarray:
    """Angle encoding: qubit i gets rotation(scale * x_i); x is (B, n)."""
    for q in range(x.shape[1]):
        psi = rot(psi, kind, q, scale * x[:, q])
    return psi


def unitary_check(n: int, rng: Optional[np.random.Generator] = None) -> float:
    """Norm drift after a random deep circuit (numerical-stability check)."""
    rng = rng or np.random.default_rng(0)
    psi = zero_state(3, n)
    for _ in range(50):
        for q in range(n):
            psi = rot(psi, ["rx", "ry", "rz"][rng.integers(3)], q, rng.normal(size=3))
        psi = entangle(psi, n, "ring")
    return float(np.max(np.abs(np.sum(np.abs(flat(psi)) ** 2, axis=1) - 1.0)))
