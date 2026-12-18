"""Quantum research engine: simulator correctness, gradients, kernels,
leakage, and a small end-to-end run (synthetic data, no network)."""

import math

import numpy as np
import pytest

from btc15m.quantum import simulator as sim
from btc15m.quantum.circuits import CircuitConfig, gradient_variance, run, shift_grad
from btc15m.quantum.evaluation import EvalConfig, block_bootstrap_ci, dev_holdout, walk_forward
from btc15m.quantum.experiment import synthetic_minutes
from btc15m.quantum.features import FEATURES, PCA, build
from btc15m.quantum.quantum_kernel import KernelConfig, diagnostics, feature_states, gram
from btc15m.quantum.vqc import QNNClassifier, TrainConfig, VQCClassifier


def _dense(n, ops):
    """Reference: build the full 2^n x 2^n unitary with Kronecker products."""
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])

    def on(q, g):
        m = np.array([[1.0]])
        for k in range(n):
            m = np.kron(m, g if k == q else I)
        return m

    U = np.eye(2 ** n, dtype=complex)
    for op in ops:
        if op[0] == "cnot":
            _, c, t = op
            m0, m1 = np.array([[1.0]]), np.array([[1.0]])
            for k in range(n):
                m0 = np.kron(m0, P0 if k == c else I)
                m1 = np.kron(m1, P1 if k == c else (X if k == t else I))
            U = (m0 + m1) @ U
        else:
            kind, q, th = op
            U = on(q, sim._rot_matrices(kind, np.array([th]))[0]) @ U
    return U


def test_simulator_matches_dense_unitaries():
    rng = np.random.default_rng(1)
    n = 3
    ops = []
    for _ in range(12):
        ops.append((["rx", "ry", "rz"][rng.integers(3)], int(rng.integers(n)), float(rng.normal())))
        c, t = rng.choice(n, 2, replace=False)
        ops.append(("cnot", int(c), int(t)))
    psi = sim.zero_state(1, n)
    for op in ops:
        psi = sim.cnot(psi, op[1], op[2]) if op[0] == "cnot" else sim.rot(psi, op[0], op[1], op[2])
    ref = _dense(n, ops)[:, 0]
    assert np.allclose(sim.flat(psi)[0], ref, atol=1e-12)
    z = sim.expect_z(psi)[0]
    p = np.abs(ref) ** 2
    for q in range(n):
        bit = (np.arange(2 ** n) >> (n - 1 - q)) & 1
        assert z[q] == pytest.approx(p[bit == 0].sum() - p[bit == 1].sum(), abs=1e-12)
    assert sim.unitary_check(4) < 1e-12
    # RY(theta)|0> gives <Z> = cos(theta)
    assert sim.expect_z(sim.rot(sim.zero_state(1, 1), "ry", 0, 0.7))[0, 0] == pytest.approx(math.cos(0.7))


def test_parameter_shift_equals_finite_differences():
    rng = np.random.default_rng(2)
    cfg = CircuitConfig(n_qubits=3, layers=2, entangle="ring", reupload=True)
    x = rng.normal(size=(5, 3))
    th = rng.normal(size=cfg.n_params())

    def f(t):
        return sim.expect_z(run(np.arctan(x), t, cfg))

    j = shift_grad(f, th)
    eps = 1e-6
    for k in (0, 7, cfg.n_params() - 1):
        tp, tm = th.copy(), th.copy()
        tp[k] += eps
        tm[k] -= eps
        assert np.allclose(j[k], (f(tp) - f(tm)) / (2 * eps), atol=1e-6)


def test_barren_plateau_diagnostic_shrinks_with_qubits():
    small = gradient_variance(CircuitConfig(n_qubits=2, layers=6), n_draws=64, seed=0)
    large = gradient_variance(CircuitConfig(n_qubits=8, layers=6), n_draws=64, seed=0)
    assert large < small


def test_kernels_psd_and_angle_kernel_closed_form():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 4))
    for fm in ("zz", "iqp_ring", "angle"):
        s = feature_states(x, KernelConfig(fm, 4, 2, 0.5))
        k = gram(s, s)
        d = diagnostics(k)
        assert np.allclose(np.diag(k), 1.0) and d["min_eig"] > -1e-9 and np.allclose(k, k.T)
    # the product-state kernel is classical: prod cos^2(s (a_i - a_j) / 2)
    a = np.arctan(x)
    k = gram(*(2 * [feature_states(x, KernelConfig("angle", 4, 1, 1.0))]))
    ref = np.prod(np.cos((a[:, None, :] - a[None, :, :]) / 2) ** 2, axis=2)
    assert np.allclose(k, ref, atol=1e-12)
    # larger bandwidth -> off-diagonal entries concentrate towards 0
    lo = diagnostics(gram(*(2 * [feature_states(x, KernelConfig("zz", 4, 2, 0.1))])))["offdiag_mean"]
    hi = diagnostics(gram(*(2 * [feature_states(x, KernelConfig("zz", 4, 2, 2.0))])))["offdiag_mean"]
    assert hi < lo


def test_features_use_only_the_past():
    bars = synthetic_minutes(4.0, "random", seed=5)
    df = build(bars, cost_bps=10.0)
    assert len(df) > 100 and set(FEATURES) <= set(df.columns)
    # changing prices after a boundary does not change that row's features
    t = int(df["ts"].iloc[50])
    bars2 = {k: (v if k < t else tuple(x * 1.05 for x in v[:4]) + (v[4] * 3,)) for k, v in bars.items()}
    df2 = build(bars2, cost_bps=10.0)
    r1, r2 = df[df["ts"] == t].iloc[0], df2[df2["ts"] == t].iloc[0]
    for f in FEATURES:
        assert r1[f] == pytest.approx(r2[f], rel=1e-12, abs=1e-12), f
    assert r1["R"] != r2["R"]  # ... while the label (the future) does change
    # labels: tau = cost
    assert ((df["R"] > 1e-3) == (df["y"] == 1)).all() and ((df["R"] < -1e-3) == (df["y"] == 0)).all()


def test_splits_are_chronological_with_embargo():
    cfg = EvalConfig(folds=4, embargo=1)
    dev, hold = dev_holdout(1000, cfg)
    assert dev.max() + cfg.embargo < hold.min()
    for tr, va, te in walk_forward(len(dev), cfg):
        assert tr.max() + cfg.embargo < va.min() and va.max() + cfg.embargo < te.min() and te.max() <= dev.max()
    pca = PCA(2).fit(np.random.default_rng(0).normal(size=(200, 5)))
    assert pca.transform(np.zeros((1, 5))).shape == (1, 2)  # one row: uses the training scale
    lo, hi = block_bootstrap_ci(np.random.default_rng(1).normal(1.0, 1.0, 500), 16, 300, 0)
    assert lo < 1.0 < hi


def test_vqc_and_qnn_learn_a_separable_problem():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    tc = TrainConfig(lr=0.1, epochs=15, batch=64, seed=0)
    m = VQCClassifier(CircuitConfig(n_qubits=2, layers=1), tc).fit(x[:300], y[:300], x[300:], y[300:])
    acc = np.mean((m.predict_proba(x[300:])[:, 1] > 0.5) == y[300:])
    assert acc > 0.75 and np.isfinite(m.log.best_val)
    y3 = np.where(x[:, 0] > 0.5, 1, np.where(x[:, 0] < -0.5, 0, 2))
    # a band (NEUTRAL in the middle) needs data re-uploading: one encoding gives a
    # single Fourier frequency (Schuld, Sweke & Meyer 2021) and cannot draw it
    tc3 = TrainConfig(lr=0.1, epochs=30, batch=64, seed=0, patience=8)
    acc3 = {}
    for r in (False, True):
        q = QNNClassifier(CircuitConfig(n_qubits=2, layers=2, reupload=r), tc3).fit(x[:300], y3[:300], x[300:], y3[300:])
        p = q.predict_proba(x[300:])
        assert np.allclose(p.sum(axis=1), 1.0)
        acc3[r] = np.mean(np.argmax(p, axis=1) == y3[300:])
    assert acc3[True] > 0.8 and acc3[True] > acc3[False] + 0.2
    # finite shots: noisy but still probabilities
    m.tc.shots = 200
    ps = m.predict_proba(x[300:310])
    assert np.all((ps >= 0) & (ps <= 1))


def test_experiment_end_to_end_small(tmp_path):
    from btc15m.quantum.experiment import main

    main(["--synthetic", "signal", "--days", "8", "--out", str(tmp_path), "--epochs", "2", "--folds", "2",
          "--models", "vqc,qsvm_zz,logistic_pca,rbf_svm_pca", "--no-holdout"])
    import json

    rep = json.load(open(tmp_path / "quantum_report.json"))
    assert set(rep["walk_forward"]) == {"vqc", "qsvm_zz", "logistic_pca", "rbf_svm_pca"}
    assert {"vqc vs logistic_pca", "qsvm_zz vs rbf_svm_pca"} <= set(rep["pairs"])
    assert all(v["class"] in "ABCD" for v in rep["pairs"].values())
    assert rep["data"]["fingerprint"] and rep["fingerprint"] and (tmp_path / "quantum_report.md").exists()
    # reproducible: same inputs, same results
    main(["--synthetic", "signal", "--days", "8", "--out", str(tmp_path / "b"), "--epochs", "2", "--folds", "2",
          "--models", "vqc,logistic_pca", "--no-holdout"])
    rep2 = json.load(open(tmp_path / "b" / "quantum_report.json"))
    assert rep2["walk_forward"]["vqc"]["log_loss_pooled"] == rep["walk_forward"]["vqc"]["log_loss_pooled"]
