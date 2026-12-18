"""Parameterized circuits and parameter-shift gradients.

Circuit for features x (B, n) and parameters theta (L, n, 3):

    |psi(x, theta)> = U_L ... U_1 U_enc(x) |0>^n,   U_l = E . prod_i RZ RY RX (theta_l,i)

with E an entangling block of CNOTs ('ring', 'linear', 'full', 'none').
With ``reupload`` the encoding is repeated before every layer, which
widens the Fourier spectrum the model can represent (Schuld, Sweke &
Meyer, Phys. Rev. A 103, 032430, 2021).

Every trainable gate is exp(-i t P / 2) with P a Pauli, so for any
observable expectation f (Z expectations, or Born probabilities, which are
expectations of projectors):  df/dt = [f(t + pi/2) - f(t - pi/2)] / 2,
exactly (parameter-shift rule).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from . import simulator as sim

GATES = ("rx", "ry", "rz")


@dataclass(frozen=True)
class CircuitConfig:
    n_qubits: int = 4
    layers: int = 2
    entangle: str = "ring"
    encoding: str = "ry"  # rotation used to encode features
    reupload: bool = False
    scale: float = 1.0  # angle = scale * x (features are standardized and squashed first)

    def n_params(self) -> int:
        return self.layers * self.n_qubits * 3

    def to_dict(self) -> dict:
        return asdict(self)


def run(x: np.ndarray, theta: np.ndarray, cfg: CircuitConfig) -> np.ndarray:
    """Final statevector, (B, 2, ..., 2)."""
    n = cfg.n_qubits
    th = theta.reshape(cfg.layers, n, 3)
    psi = sim.zero_state(x.shape[0], n)
    psi = sim.encode_angles(psi, x[:, :n], cfg.encoding, cfg.scale)
    for layer in range(cfg.layers):
        if cfg.reupload and layer > 0:
            psi = sim.encode_angles(psi, x[:, :n], cfg.encoding, cfg.scale)
        for q in range(n):
            for g in range(3):
                psi = sim.rot(psi, GATES[g], q, th[layer, q, g])
        psi = sim.entangle(psi, n, cfg.entangle)
    return psi


def shift_grad(f: Callable[[np.ndarray], np.ndarray], theta: np.ndarray) -> np.ndarray:
    """Jacobian of f (outputs (B, m)) w.r.t. theta by the parameter-shift rule:
    returns (P, B, m)."""
    flat = theta.ravel()
    out = []
    for k in range(flat.size):
        tp, tm = flat.copy(), flat.copy()
        tp[k] += np.pi / 2
        tm[k] -= np.pi / 2
        out.append(0.5 * (f(tp.reshape(theta.shape)) - f(tm.reshape(theta.shape))))
    return np.stack(out)


def squash(x: np.ndarray) -> np.ndarray:
    """Standardized features -> angles in (-pi/2, pi/2) (keeps encoding injective)."""
    return np.arctan(x)


def gradient_variance(cfg: CircuitConfig, n_draws: int = 64, seed: int = 0) -> float:
    """Var over random theta of d<Z_0>/d theta_0 at a random input: a barren-
    plateau diagnostic (it shrinks exponentially with qubits on a plateau)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1, cfg.n_qubits))
    g = []
    for _ in range(n_draws):
        th = rng.uniform(0, 2 * np.pi, size=cfg.n_params())

        def f(t):
            return sim.expect_z(run(squash(x), t, cfg))[:, :1]

        tp, tm = th.copy(), th.copy()
        tp[0] += np.pi / 2
        tm[0] -= np.pi / 2
        g.append(float(0.5 * (f(tp) - f(tm))[0, 0]))
    return float(np.var(g))
