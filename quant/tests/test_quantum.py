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
          "--models", "vqc,qsvm_zz,logistic_pca,rbf_svm_pca,mlp_pca", "--no-holdout"])
    import json

    rep = json.load(open(tmp_path / "quantum_report.json"))
    assert set(rep["walk_forward"]) == {"vqc", "qsvm_zz", "logistic_pca", "rbf_svm_pca", "mlp_pca",
                                        "ensemble_all", "ensemble_classical"}
    assert {"vqc vs logistic_pca", "qsvm_zz vs rbf_svm_pca", "ensemble_all vs ensemble_classical"} <= set(rep["pairs"])
    w = rep["walk_forward"]["ensemble_all"]["describe"]["weights"]
    assert set(w) == {"vqc", "qsvm_zz", "rbf_svm_pca", "mlp_pca"} and abs(sum(w.values()) - 1) < 1e-3
    assert 0 <= rep["disagreement"]["share_all_agree_on_sign"] <= 1
    assert all(v["class"] in "ABCD" for v in rep["pairs"].values())
    assert rep["data"]["fingerprint"] and rep["fingerprint"] and (tmp_path / "quantum_report.md").exists()
    # reproducible: same inputs, same results
    main(["--synthetic", "signal", "--days", "8", "--out", str(tmp_path / "b"), "--epochs", "2", "--folds", "2",
          "--models", "vqc,logistic_pca", "--no-holdout"])
    rep2 = json.load(open(tmp_path / "b" / "quantum_report.json"))
    assert rep2["walk_forward"]["vqc"]["log_loss_pooled"] == rep["walk_forward"]["vqc"]["log_loss_pooled"]


def test_qubo_matches_formula_and_qaoa_reaches_optimum():
    from btc15m.quantum.qaoa import all_bitstrings, portfolio_qubo, select_strategies, solve_all

    rng = np.random.default_rng(0)
    R = rng.normal(size=(400, 5)) * 1e-3 + rng.normal(size=5) * 2e-4
    q = portfolio_qubo(R, budget=2, lam_risk=1.0, lam_budget=2.0)
    mu, S = R.mean(axis=0), np.cov(R, rowvar=False)
    sc = np.sqrt(np.mean(np.diag(S)))
    for x in all_bitstrings(5)[[0, 3, 9, 31]]:
        ref = x @ (S / sc ** 2) @ x - (mu / sc) @ x + 2.0 * (x.sum() - 2) ** 2
        assert float(q.energy(x)) == pytest.approx(ref, abs=1e-9)
    out = solve_all(q, p=2, seed=1)
    assert out["exhaustive"]["gap"] == 0.0 and out["simulated_annealing"]["gap"] == pytest.approx(0.0, abs=1e-12)
    assert out["qaoa"]["gap"] == pytest.approx(0.0, abs=1e-12) and out["qaoa"]["p_optimal"] > 1 / 2 ** 5
    sel = select_strategies({f"s{i}": R[:, i] for i in range(5)}, budget=2)
    assert all(len(v["selected"]) >= 1 for v in sel["methods"].values())


def test_hawkes_mle_recovers_simulated_parameters():
    from btc15m.quantum.hawkes import fit_mle, intensities_at, simulate

    mu = np.array([0.2, 0.2, 0.5, 0.5, 0.4, 0.4])
    al = np.zeros((6, 6))
    al[0, 0], al[1, 1], al[0, 5], al[2, 2] = 0.4, 0.4, 0.2, 0.3
    t, y = simulate(mu, al, 1.0, 3000, seed=1)
    f = fit_mle(t, y, 3000, betas=(0.3, 1.0, 3.0))
    assert f["beta"] == 1.0 and f["spectral_radius"] < 1
    assert np.allclose(f["mu"], mu, atol=0.1) and np.allclose(f["alpha"], al, atol=0.1)
    assert f["loglik"] > f["loglik_poisson"]  # self-excitation is real here
    lam = intensities_at(np.array([1.0, t[100] + 1e-9]), t, y, f)
    assert lam.shape == (2, 6) and np.all(lam >= f["mu"] - 1e-12)
    # a Poisson process: excitation estimates near zero
    tp, yp = simulate(mu, np.zeros((6, 6)), 1.0, 2000, seed=2)
    ap = fit_mle(tp, yp, 2000, betas=(1.0,))["alpha"]
    assert ap.mean() < 0.03 and ap.max() < 0.2


def test_hawkes_signal_study_runs_on_recorded_format():
    from btc15m.data_pipeline import SyntheticConfig, generate_synthetic
    from btc15m.quantum.hawkes import signal_study
    from btc15m.state_engine import preset_config

    ev = list(generate_synthetic(SyntheticConfig(days=0.3, seed=3), progress=False).iter_events())
    res = signal_study(ev, preset_config("kalshi_spot"), betas=(1.0, 10.0))
    assert "error" not in res, res.get("error")
    assert {"obi", "hawkes", "both", "constant", "hawkes_vs_obi"} <= set(res) and res["fit"]["n_events"] > 2000


def test_stack_weights_prefer_the_informative_member_and_calibration_helps():
    from btc15m.quantum.ensemble import choose_calibration, stack_weights, to_three

    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, 3, n)
    good = np.full((n, 3), 0.15)
    good[np.arange(n), y] = 0.7
    noise = rng.dirichlet(np.ones(3), n)
    w = stack_weights([good, noise], y)
    assert w[0] > 0.8 and abs(w.sum() - 1) < 1e-9
    # binary members become three-class with the neutral share
    p3 = to_three(np.array([[0.2, 0.8]]), np.array([0, 1]), 0.3)
    assert np.allclose(p3, [[0.14, 0.56, 0.3]])
    # an over-confident forecaster is better after calibration
    over = np.full((n, 3), 0.005)
    hit = rng.random(n) < 0.5
    lab = np.where(hit, y, (y + 1) % 3)
    over[np.arange(n), lab] = 0.99
    method, cal, scores = choose_calibration(over, y)
    assert method != "none" and scores[method] < scores["none"]


def test_paper_ledger_freeze_forward_outcome_and_tamper(tmp_path):
    import json

    from btc15m.quantum import paper
    from btc15m.quantum.features import NS_MIN

    out = str(tmp_path)
    paper.main(["freeze", "--synthetic", "signal", "--days", "6", "--out", out, "--models",
                "vqc,logistic_full", "--epochs", "1"])
    man, man_sha, models = paper.load_frozen(out)
    assert set(models) == {"vqc", "logistic_full"} and len(man_sha) == 64
    bars = synthetic_minutes(8, "signal", seed=11)
    keys = sorted(bars)
    # pretend "now" is 30 s after a boundary, with candles up to that boundary only
    b = keys[-1] - keys[-1] % (15 * NS_MIN) - 60 * NS_MIN
    past = {k: v for k, v in bars.items() if k < b}
    r1 = paper.step(out, past, b + 30_000_000_000)
    assert r1 == {"predictions": 2, "outcomes": 0}
    assert paper.step(out, past, b + 40_000_000_000) == {"predictions": 0, "outcomes": 0}  # idempotent
    # 16 minutes later the window has closed: outcomes are appended
    later = {k: v for k, v in bars.items() if k < b + 16 * NS_MIN}
    r2 = paper.step(out, later, b + 16 * NS_MIN + 30_000_000_000)
    assert r2 == {"predictions": 2, "outcomes": 2}  # the next window's predictions, the first window's outcomes
    path = tmp_path / "paper_ledger.jsonl"
    ok, n, _ = paper.verify(str(path))
    assert ok and n == 6
    recs = [json.loads(x) for x in open(path)]
    pred = recs[0]
    for k in ("model_sha256", "manifest_sha256", "features_hash", "probs", "expected_return_bps", "threshold_bps",
              "price_at_decision", "side", "window_start", "train_data_fingerprint"):
        assert k in pred
    assert pred["mode"] == "paper" and recs[4]["ref"] in {recs[0]["id"], recs[1]["id"]}
    s = paper.summary(out)
    assert s["ok"] and sum(v["resolved"] for v in s["models"].values()) == 2
    # editing any earlier record breaks the chain, and the ledger refuses to append
    lines = open(path).read().splitlines()
    lines[0] = lines[0].replace('"mode":"paper"', '"mode":"PAPER"').replace('"mode": "paper"', '"mode": "PAPER"')
    open(path, "w").write("\n".join(lines) + "\n")
    assert not paper.verify(str(path))[0]
    with pytest.raises(RuntimeError):
        paper.Ledger(str(path))


def test_dashboard_api_and_final_report_without_artifacts(tmp_path):
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from btc15m.quantum import dashboard, final_report

    srv = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        s = json.load(urllib.request.urlopen(base + "/api/quantum"))
        assert s["report"] is None and s["ledger"]["records"] == 0 and s["recent"] == []
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "EXPERIMENTAL" in page and "PAPER ONLY" in page
    finally:
        srv.shutdown()
    md = final_report.build(str(tmp_path))
    assert "Missing artifacts" in md and "has not been run" in md


def test_qaoa_benchmark_small():
    from btc15m.quantum.qaoa import benchmark

    r = benchmark((4,), instances=1, p=1)
    q = r["sizes"]["4"]
    assert q["exhaustive"]["gap"] == 0 and 0 <= q["qaoa"]["approx_ratio"] <= 1 + 1e-9
