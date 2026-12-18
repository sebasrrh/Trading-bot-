"""Model B: fidelity quantum kernels for an SVM.

    K(x_i, x_j) = |<phi(x_i)|phi(x_j)>|^2,   |phi(x)> = U_phi(x)|0>^n

Feature maps:
  'angle' : prod_i RY(s x_i). A product state, so
            K = prod_i cos^2(s (x_i - x_j) / 2): a classical kernel in closed
            form. Kept as a control: any gain it shows is not quantum.
  'zz'    : the second-order Pauli-Z map of Havlicek et al. (Nature 567,
            209, 2019), repeated r times:
            [H^n, RZ(2 s x_i) on each qubit, then for each pair (i, j):
             CNOT(i,j) RZ(2 s^2 (pi - x_i)(pi - x_j)) on j CNOT(i,j)].
  'iqp_ring': like 'zz' but only nearest-neighbour pairs on a ring.

The bandwidth s matters: with large s the off-diagonal entries concentrate
(Thanasilp, Wang, Cerezo & Holmes, Nat. Commun. 15, 5200, 2024), and the
Gram matrix tends to the identity, which generalizes badly. ``diagnostics``
reports that concentration, the smallest eigenvalue (positive
semidefiniteness) and the condition number.

The SVM itself is scikit-learn's SVC with a precomputed kernel (soft margin,
C), the dual of  min 1/2 ||w||^2 + C sum xi  s.t. y (w.phi + b) >= 1 - xi.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from . import simulator as sim
from .circuits import squash


@dataclass(frozen=True)
class KernelConfig:
    feature_map: str = "zz"
    n_qubits: int = 4
    reps: int = 2
    scale: float = 0.5
    C: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _h(psi: np.ndarray, q: int) -> np.ndarray:
    # H = RY(pi/2) Z (up to a global phase, the same for every sample)
    return sim.rot(sim.rot(psi, "rz", q, np.pi), "ry", q, np.pi / 2)


def feature_states(x: np.ndarray, cfg: KernelConfig) -> np.ndarray:
    """(B, 2**n) statevectors |phi(x)>; x already standardized."""
    n = cfg.n_qubits
    a = squash(x[:, :n])  # angles in (-pi/2, pi/2)
    s = cfg.scale
    psi = sim.zero_state(len(a), n)
    if cfg.feature_map == "angle":
        return sim.flat(sim.encode_angles(psi, a, "ry", s))
    if cfg.feature_map == "zz":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif cfg.feature_map == "iqp_ring":
        pairs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    else:
        raise ValueError(cfg.feature_map)
    for _ in range(cfg.reps):
        for q in range(n):
            psi = _h(psi, q)
            psi = sim.rot(psi, "rz", q, 2.0 * s * a[:, q])
        for i, j in pairs:
            psi = sim.cnot(psi, i, j)
            psi = sim.rot(psi, "rz", j, 2.0 * s * s * (np.pi - a[:, i]) * (np.pi - a[:, j]))
            psi = sim.cnot(psi, i, j)
    return sim.flat(psi)


def gram(sa: np.ndarray, sb: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """|<a|b>|^2 for all pairs of statevectors (in row chunks to bound memory)."""
    out = np.empty((len(sa), len(sb)))
    for i in range(0, len(sa), chunk):
        out[i:i + chunk] = np.abs(sa[i:i + chunk].conj() @ sb.T) ** 2
    return out


def diagnostics(k: np.ndarray) -> dict:
    off = k[~np.eye(len(k), dtype=bool)]
    ev = np.linalg.eigvalsh(0.5 * (k + k.T))
    return {"offdiag_mean": float(off.mean()), "offdiag_var": float(off.var()), "min_eig": float(ev.min()),
            "cond": float(ev.max() / max(ev.min(), 1e-12)), "n": int(len(k))}


class QuantumGram:
    """Gram-matrix provider for evaluation.SVMCal (precomputed kernel)."""

    def __init__(self, cfg: KernelConfig) -> None:
        self.cfg = cfg
        self.diag: dict = {}

    def prepare(self, x_train: np.ndarray) -> None:
        self.s_train = feature_states(x_train, self.cfg)
        self.diag = diagnostics(gram(self.s_train[:1500], self.s_train[:1500]))

    def kernel(self, x: np.ndarray, x_train: np.ndarray) -> np.ndarray:
        s = self.s_train if x is x_train else feature_states(x, self.cfg)
        return gram(s, self.s_train)

    def describe(self) -> dict:
        return {"feature_map": self.cfg.to_dict(), "diagnostics": self.diag}


class QuantumKernelSVM:
    name = "qsvm"

    def __init__(self, cfg: KernelConfig = KernelConfig(), seed: int = 0) -> None:
        self.cfg, self.seed = cfg, seed
        self.diag: dict = {}

    def fit(self, x: np.ndarray, y: np.ndarray) -> "QuantumKernelSVM":
        from sklearn.svm import SVC

        t0 = time.perf_counter()
        self.s_train = feature_states(x, self.cfg)
        k = gram(self.s_train, self.s_train)
        self.diag = diagnostics(k[:1500, :1500])
        self.svc = SVC(kernel="precomputed", C=self.cfg.C, probability=True, random_state=self.seed).fit(k, y)
        self.train_s = time.perf_counter() - t0
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        k = gram(feature_states(x, self.cfg), self.s_train)
        return self.svc.predict_proba(k)

    @property
    def classes_(self):
        return self.svc.classes_

    def describe(self) -> dict:
        return {"model": self.name, "kernel": self.cfg.to_dict(), "diagnostics": self.diag}
