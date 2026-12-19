"""Phase 8: sensitivity of the quantum models (research only, no orders).

One setting changes at a time; everything else stays at the defaults of
experiment.py. Each setting is a single fixed model (no candidate grid), so
the numbers show how the setting moves the result, not the best result.

Sweeps:

  depth      VQC layers 1, 2, 4, 6 (with data re-uploading)
  shots      VQC and QNN inference with 64, 256, 1024 shots or exact
  noise      global depolarizing at inference: 0, 1 %, 5 %, 10 %, 20 %
  bandwidth  ZZ-kernel scale 0.05 to 2, with kernel-concentration diagnostics
             (off-diagonal mean and variance of the Gram matrix: values near
             zero variance mean the kernel cannot tell points apart)
  qubits     VQC with 2, 4, 6 qubits (= number of PCA inputs)

Training is exact (statevector); shots and noise act at inference, which
isolates their effect on the same trained parameters (training is
deterministic for a given seed).

    python -m btc15m.quantum.sensitivity --days 120 --out artifacts_quantum
    python -m btc15m.quantum.sensitivity --synthetic signal --days 20 --sweeps depth,shots
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

from .circuits import CircuitConfig
from .evaluation import EvalConfig, ModelSpec, SVMCal, _Q, _Tuned, evaluate, public
from .experiment import _json, load_bars
from .features import build, fingerprint
from .quantum_kernel import KernelConfig, QuantumGram
from .vqc import QNNClassifier, TrainConfig, VQCClassifier

SWEEPS = ("depth", "shots", "noise", "bandwidth", "qubits")


def _spec(name, target, make) -> ModelSpec:
    return ModelSpec(name, "quantum", target, "pca", lambda: _Tuned([make]), lambda m: m.describe())


def _vqc(a, layers=2, shots=0, noise=0.0, nq=None, reupload=True):
    c = CircuitConfig(n_qubits=nq or a.qubits, layers=layers, entangle=a.entangle, reupload=reupload)
    tc = TrainConfig(lr=a.lr, epochs=a.epochs, batch=a.batch, seed=a.seed, shots=shots, noise=noise)
    return lambda: _Q(VQCClassifier(c, tc), [0, 1])


def _qnn(a, shots=0, noise=0.0):
    c = CircuitConfig(n_qubits=a.qubits, layers=a.layers, entangle=a.entangle, reupload=True)
    tc = TrainConfig(lr=a.lr, epochs=a.epochs, batch=a.batch, seed=a.seed, shots=shots, noise=noise)
    return lambda: _Q(QNNClassifier(c, tc), [0, 1, 2])


def plan(a, sweep: str) -> List[tuple]:
    """(setting label, n_qubits, spec) for one sweep."""
    nq = a.qubits
    if sweep == "depth":
        return [(f"layers={L}", nq, _spec(f"vqc_L{L}", "y_up", _vqc(a, layers=L))) for L in (1, 2, 4, 6)]
    if sweep == "shots":
        out = []
        for sh in (64, 256, 1024, 0):
            lab = "exact" if sh == 0 else f"{sh} shots"
            out.append((f"vqc {lab}", nq, _spec(f"vqc_s{sh}", "y_up", _vqc(a, layers=a.layers, shots=sh))))
            out.append((f"qnn {lab}", nq, _spec(f"qnn_s{sh}", "y", _qnn(a, shots=sh))))
        return out
    if sweep == "noise":
        out = []
        for nz in (0.0, 0.01, 0.05, 0.1, 0.2):
            out.append((f"vqc noise={nz:g}", nq, _spec(f"vqc_n{nz:g}", "y_up", _vqc(a, layers=a.layers, noise=nz))))
            out.append((f"qnn noise={nz:g}", nq, _spec(f"qnn_n{nz:g}", "y", _qnn(a, noise=nz))))
        return out
    if sweep == "bandwidth":
        return [(f"zz scale={sc:g}", nq,
                 _spec(f"qsvm_zz_b{sc:g}", "y", lambda sc=sc: SVMCal(1.0, gram=QuantumGram(KernelConfig("zz", nq, 2, sc)),
                                                                     seed=a.seed)))
                for sc in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)]
    if sweep == "qubits":
        return [(f"qubits={n}", n, _spec(f"vqc_q{n}", "y_up", _vqc(a, layers=a.layers, nq=n))) for n in (2, 4, 6)]
    raise ValueError(sweep)


def _kernel_diag(r: dict) -> dict:
    d = r.get("describe", {})
    d = d.get("chosen", d) if isinstance(d, dict) else {}
    return d.get("diagnostics", {}) if isinstance(d, dict) else {}


def run(a) -> dict:
    t0 = time.perf_counter()
    bars = load_bars(a)
    df = build(bars, cost_bps=a.cost_bps, min_edge_bps=a.min_edge_bps)
    if a.max_rows and len(df) > a.max_rows:
        df = df.iloc[-a.max_rows:].reset_index(drop=True)
    cfg = EvalConfig(folds=a.folds, cost_bps=a.cost_bps, seed=a.seed)
    print(f"dataset: {len(df):,} rows · fingerprint {fingerprint(df)}", flush=True)
    rep: Dict = {"data": {"rows": len(df), "fingerprint": fingerprint(df),
                          "source": f"synthetic:{a.synthetic}" if a.synthetic else "coinbase BTC-USD 1-minute candles"},
                 "config": vars(a), "sweeps": {}}
    for sweep in a.sweeps.split(","):
        print(f"sweep: {sweep}", flush=True)
        rows = []
        for label, nq, spec in plan(a, sweep):
            r = evaluate([spec], df, cfg, nq)[spec.name]
            t = r["trading"]
            row = {"setting": label, "log_loss": r["log_loss_pooled"], "accuracy": r["classification"]["accuracy"],
                   "brier": r["classification"]["brier"], "trades": t["trades"],
                   "net_bps_per_trade": t["mean_net_bps_per_trade"], "sharpe": t["sharpe"], "fit_s": r["fit_s"],
                   "pred_s": r["pred_s"], "describe": public({"x": r})["x"]["describe"]}
            if sweep == "bandwidth":
                row["kernel"] = _kernel_diag(r)
            rows.append(row)
        rep["sweeps"][sweep] = rows
    rep["runtime_s"] = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sensitivity.json"), "w") as f:
        json.dump(rep, f, indent=1, default=_json)
    md = markdown(rep)
    with open(os.path.join(a.out, "sensitivity.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"report: {a.out}/sensitivity.md ({rep['runtime_s']:.0f} s)")
    return rep


def markdown(rep: dict) -> str:
    out = ["# Sensitivity of the quantum models (experimental)", "",
           f"Data: {rep['data']['source']}, {rep['data']['rows']:,} rows, fingerprint `{rep['data']['fingerprint']}`. "
           "One setting changes at a time; walk-forward, same rows for every setting.", ""]
    for sweep, rows in rep["sweeps"].items():
        kern = sweep == "bandwidth"
        out += [f"## {sweep}", "", "| setting | log loss | accuracy | trades | net bps/trade | Sharpe | fit s |"
                + (" kernel off-diag mean | off-diag var |" if kern else ""),
                "|---|---|---|---|---|---|---|" + ("---|---|" if kern else "")]
        for r in rows:
            line = (f"| {r['setting']} | {r['log_loss']:.4f} | {r['accuracy']:.3f} | {r['trades']} | "
                    f"{r['net_bps_per_trade']:+.2f} | {r['sharpe']:+.2f} | {r['fit_s']:.1f} |")
            if kern:
                k = r.get("kernel", {})
                line += f" {k.get('offdiag_mean', float('nan')):.4f} | {k.get('offdiag_var', float('nan')):.2e} |"
            out.append(line)
        out.append("")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=120)
    ap.add_argument("--out", default="artifacts_quantum")
    ap.add_argument("--synthetic", choices=("signal", "random"), default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--sweeps", default=",".join(SWEEPS))
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--entangle", default="ring", choices=("ring", "linear", "full", "none"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--min-edge-bps", type=float, default=0.0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
