"""Model A (VQC, binary) and Model C (QNN, three classes).

VQC:  z_i(x) = <psi(x,theta)| Z_i |psi(x,theta)>,  p(up|x) = sigmoid(w0 + w . z)
      L = BCE + lam ||w||^2.  Circuit gradients by parameter shift, w exactly.

QNN:  p(y|x,theta) = Tr[Pi_y U rho0 U^dagger] with projectors on the first two
      qubits: |00> -> UP, |01> -> DOWN, |1*> -> NEUTRAL.  No classical head:
      the Born probabilities are the prediction. L = cross-entropy.

Both: Adam, mini-batches, gradient clipping (global norm), early stopping on
a chronologically later validation slice, fixed seeds.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from . import simulator as sim
from .circuits import CircuitConfig, run, shift_grad, squash


@dataclass
class TrainConfig:
    lr: float = 0.05
    epochs: int = 30
    batch: int = 128
    l2: float = 1e-3
    clip: float = 1.0
    patience: int = 5
    seed: int = 0
    shots: int = 0  # 0 = exact expectations; >0 = finite-shot estimates at inference
    # global depolarizing channel at inference, rho -> (1 - noise) rho + noise I / 2^n:
    # every <Z_i> shrinks by (1 - noise); a crude stand-in for hardware noise
    noise: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class _Adam:
    def __init__(self, lr: float) -> None:
        self.lr, self.m, self.v, self.t = lr, None, None, 0

    def step(self, p: np.ndarray, g: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m, self.v = np.zeros_like(p), np.zeros_like(p)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        return p - self.lr * mh / (np.sqrt(vh) + 1e-8)


def _clip(g: np.ndarray, c: float) -> np.ndarray:
    n = np.linalg.norm(g)
    return g * (c / n) if c > 0 and n > c else g


@dataclass
class TrainLog:
    epochs_run: int = 0
    best_val: float = np.inf
    train_s: float = 0.0
    grad_norms: list = field(default_factory=list)
    val_curve: list = field(default_factory=list)


class VQCClassifier:
    """Binary: P(up). Fit on (x, y in {0,1})."""

    name = "vqc"

    def __init__(self, circ: CircuitConfig = CircuitConfig(), train: TrainConfig = TrainConfig()) -> None:
        self.circ, self.tc = circ, train
        rng = np.random.default_rng(train.seed)
        # small initial angles: near-identity layers keep gradients away from a plateau at the start
        self.theta = rng.normal(scale=0.1, size=circ.n_params())
        self.w = np.zeros(circ.n_qubits + 1)
        self.log = TrainLog()

    def _z(self, xs: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return sim.expect_z(run(xs, theta, self.circ))

    def _p(self, z: np.ndarray, w: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(w[0] + z @ w[1:])))

    def _loss(self, xs, y, theta, w) -> float:
        p = np.clip(self._p(self._z(xs, theta), w), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.tc.l2 * np.sum(w[1:] ** 2))

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "VQCClassifier":
        t0 = time.perf_counter()
        xs, xv = squash(x), squash(x_val)
        rng = np.random.default_rng(self.tc.seed + 1)
        opt_t, opt_w = _Adam(self.tc.lr), _Adam(self.tc.lr)
        best = (np.inf, self.theta.copy(), self.w.copy())
        bad = 0
        for ep in range(self.tc.epochs):
            order = rng.permutation(len(xs))
            for s in range(0, len(xs), self.tc.batch):
                b = order[s:s + self.tc.batch]
                xb, yb = xs[b], y[b].astype(float)
                z = self._z(xb, self.theta)
                p = self._p(z, self.w)
                r = (p - yb) / len(b)  # dBCE/dlogit
                gw = np.concatenate([[r.sum()], z.T @ r]) + np.concatenate([[0.0], 2 * self.tc.l2 * self.w[1:]])
                jz = shift_grad(lambda t: self._z(xb, t), self.theta)  # (P, B, n)
                gt = np.einsum("pbn,n,b->p", jz, self.w[1:], r)
                g = _clip(np.concatenate([gt, gw]), self.tc.clip)
                self.log.grad_norms.append(float(np.linalg.norm(gt)))
                self.theta = opt_t.step(self.theta, g[: gt.size])
                self.w = opt_w.step(self.w, g[gt.size:])
            vl = self._loss(xv, y_val.astype(float), self.theta, self.w)
            self.log.val_curve.append(vl)
            self.log.epochs_run = ep + 1
            if vl < best[0] - 1e-5:
                best, bad = (vl, self.theta.copy(), self.w.copy()), 0
            else:
                bad += 1
                if bad >= self.tc.patience:
                    break
        self.log.best_val, self.theta, self.w = best
        self.log.train_s = time.perf_counter() - t0
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        psi = run(squash(x), self.theta, self.circ)
        if self.tc.shots > 0:
            p = sim.sample_shots(sim.probs(psi), self.tc.shots, np.random.default_rng(self.tc.seed + 7))
            z = sim.z_from_probs(p, self.circ.n_qubits)
        else:
            z = sim.expect_z(psi)
        z = z * (1.0 - self.tc.noise)
        pu = self._p(z, self.w)
        return np.stack([1 - pu, pu], axis=1)

    def describe(self) -> dict:
        return {"model": self.name, "circuit": self.circ.to_dict(), "train": self.tc.to_dict(),
                "n_params": int(self.theta.size + self.w.size), "epochs_run": self.log.epochs_run}


# class order used everywhere for three-way labels
DOWN, UP, NEUTRAL = 0, 1, 2


class QNNClassifier:
    """Three classes from Born probabilities of the first two qubits."""

    name = "qnn"

    def __init__(self, circ: CircuitConfig = CircuitConfig(), train: TrainConfig = TrainConfig()) -> None:
        if circ.n_qubits < 2:
            raise ValueError("the QNN reads two qubits")
        self.circ, self.tc = circ, train
        rng = np.random.default_rng(train.seed)
        self.theta = rng.normal(scale=0.1, size=circ.n_params())
        self.log = TrainLog()

    def _class_probs(self, xs: np.ndarray, theta: np.ndarray) -> np.ndarray:
        n = self.circ.n_qubits
        p = sim.probs(run(xs, theta, self.circ)).reshape((xs.shape[0],) + (2,) * n)
        p2 = p.reshape(xs.shape[0], 2, 2, -1).sum(axis=3)  # first two qubits
        out = np.empty((xs.shape[0], 3))
        out[:, UP] = p2[:, 0, 0]
        out[:, DOWN] = p2[:, 0, 1]
        out[:, NEUTRAL] = p2[:, 1, 0] + p2[:, 1, 1]
        return out

    def _loss(self, xs, y, theta) -> float:
        p = np.clip(self._class_probs(xs, theta), 1e-9, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y)), y])))

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "QNNClassifier":
        t0 = time.perf_counter()
        xs, xv = squash(x), squash(x_val)
        rng = np.random.default_rng(self.tc.seed + 1)
        opt = _Adam(self.tc.lr)
        best, bad = (np.inf, self.theta.copy()), 0
        for ep in range(self.tc.epochs):
            order = rng.permutation(len(xs))
            for s in range(0, len(xs), self.tc.batch):
                b = order[s:s + self.tc.batch]
                xb, yb = xs[b], y[b]
                p = np.clip(self._class_probs(xb, self.theta), 1e-9, 1.0)
                dl = np.zeros_like(p)
                dl[np.arange(len(b)), yb] = -1.0 / (p[np.arange(len(b)), yb] * len(b))
                jp = shift_grad(lambda t: self._class_probs(xb, t), self.theta)  # (P, B, 3)
                g = _clip(np.einsum("pbk,bk->p", jp, dl), self.tc.clip)
                self.log.grad_norms.append(float(np.linalg.norm(g)))
                self.theta = opt.step(self.theta, g)
            vl = self._loss(xv, y_val, self.theta)
            self.log.val_curve.append(vl)
            self.log.epochs_run = ep + 1
            if vl < best[0] - 1e-5:
                best, bad = (vl, self.theta.copy()), 0
            else:
                bad += 1
                if bad >= self.tc.patience:
                    break
        self.log.best_val, self.theta = best
        self.log.train_s = time.perf_counter() - t0
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = squash(x)
        if self.tc.shots > 0:
            n = self.circ.n_qubits
            p = sim.sample_shots(sim.probs(run(xs, self.theta, self.circ)), self.tc.shots,
                                 np.random.default_rng(self.tc.seed + 7)).reshape((len(xs),) + (2,) * n)
            p2 = p.reshape(len(xs), 2, 2, -1).sum(axis=3)
            out = np.empty((len(xs), 3))
            out[:, UP], out[:, DOWN], out[:, NEUTRAL] = p2[:, 0, 0], p2[:, 0, 1], p2[:, 1, 0] + p2[:, 1, 1]
        else:
            out = self._class_probs(xs, self.theta)
        if self.tc.noise > 0:  # maximally mixed state: 1/4 UP, 1/4 DOWN, 1/2 NEUTRAL
            mixed = np.zeros(3)
            mixed[UP], mixed[DOWN], mixed[NEUTRAL] = 0.25, 0.25, 0.5
            out = (1.0 - self.tc.noise) * out + self.tc.noise * mixed
        return out

    def describe(self) -> dict:
        return {"model": self.name, "circuit": self.circ.to_dict(), "train": self.tc.to_dict(),
                "n_params": int(self.theta.size), "epochs_run": self.log.epochs_run}


def _fit_check(model, x, y, xv, yv) -> Optional[str]:
    """None, or why the fit looks unstable (non-finite values)."""
    if not np.all(np.isfinite(model.predict_proba(xv))):
        return "non-finite probabilities"
    return None
