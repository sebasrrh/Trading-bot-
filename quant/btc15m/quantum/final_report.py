"""Phase 11: the final research report, built only from files the other
steps wrote (nothing is typed in by hand, so every number traces back to an
artifact with a fingerprint).

    python -m btc15m.quantum.final_report --out artifacts_quantum
    -> artifacts_quantum/FINAL_REPORT.md

Missing pieces are listed as missing, never filled in.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from typing import List, Optional

from .experiment import CLASS_TEXT, markdown_pairs


def _load(out: str, name: str) -> Optional[dict]:
    p = os.path.join(out, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def verdict(pairs: dict) -> List[str]:
    """Plain-language conclusion from the A/B/C/D classes (controls excluded)."""
    real = {k: v for k, v in pairs.items() if not k.startswith("qsvm_angle")}
    cls = [v["class"] for v in real.values()]
    n = len(cls)
    if not n:
        return ["No quantum-vs-classical comparison was run."]
    a, b, c, d = (cls.count(x) for x in "ABCD")
    lines = [f"{n} paired comparisons (the classically computable angle-kernel control excluded): "
             f"{a} A, {b} B, {c} C, {d} D."]
    if a == 0:
        lines.append("No comparison shows a reproducible predictive gain for a quantum model over its tuned classical "
                     "baseline at the Bonferroni-adjusted level. On this data and with these simulated circuits there "
                     "is no evidence of quantum advantage.")
    else:
        won = [k for k, v in real.items() if v["class"] == "A"]
        lines.append(f"Class A (quantum better) in: {', '.join(won)}. Before trusting it: repeat with other seeds and "
                     "periods, check the forward paper ledger, and check the angle-kernel control is not also A "
                     "(if it is, the gain comes from the feature map, which is classically computable).")
    if c:
        lines.append(f"In {c} comparison(s) the classical baseline is significantly better.")
    ctrl = pairs.get("qsvm_angle vs rbf_svm_pca")
    if ctrl:
        lines.append(f"Control (product-state kernel, classically computable): class {ctrl['class']}.")
    return lines


def build(out: str) -> str:
    rep = _load(out, "quantum_report.json")
    sens = _load(out, "sensitivity.json")
    man = _load(out, "frozen/manifest.json")
    qb = _load(out, "qaoa_benchmark.json")
    hk = _load(out, "hawkes_report.json")
    from .paper import summary

    led = summary(out)
    L = ["# Quantum computing and quantum machine learning for BTC 15-minute direction: final research report", "",
         f"Generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} from the files in `{out}`.",
         "Research only. All circuits run on an exact classical statevector simulator (no quantum hardware). "
         "No orders were placed; the production bot was not modified.", ""]
    missing = [n for n, v in (("quantum_report.json (experiment)", rep), ("sensitivity.json", sens),
                              ("frozen/manifest.json (paper freeze)", man), ("qaoa_benchmark.json", qb),
                              ("hawkes_report.json", hk)) if v is None]
    if missing:
        L += ["**Missing artifacts** (the matching sections are empty): " + "; ".join(missing), ""]

    L += ["## 1. Conclusion", ""]
    L += verdict(rep["pairs"]) if rep else ["The main experiment has not been run."]
    if rep and "ensemble_all vs ensemble_classical" in rep["pairs"]:
        e = rep["pairs"]["ensemble_all vs ensemble_classical"]
        L.append(f"Adding the quantum models to the classical ensemble: class {e['class']} "
                 f"({CLASS_TEXT[e['class']]}), log-loss change {e['logloss_diff_mean']:+.4f}.")
    L.append("")

    if rep:
        d = rep["data"]
        L += ["## 2. Data and protocol", "",
              f"- Source: {d['source']}; {d['rows']:,} rows of 15 minutes; dataset fingerprint `{d['fingerprint']}`; "
              f"report fingerprint `{rep['fingerprint']}`.",
              f"- Evaluation: chronological walk-forward ({rep['eval']['folds']} folds, embargo {rep['eval']['embargo']} row) "
              f"plus a final holdout of {rep['eval']['holdout_frac'] * 100:.0f} % scored once; cost "
              f"{rep['eval']['cost_bps']} bps per round trip; equal tuning budget for every model; "
              "CIs by circular block bootstrap, Bonferroni-adjusted.",
              f"- Runtime {rep['runtime_s']:.0f} s on {rep['env']['platform']} (Python {rep['env']['python']}).", "",
              "## 3. Quantum vs classical", "", markdown_pairs(rep), ""]
        L += ["## 4. All models (walk-forward)", "",
              "| model | family | log loss | accuracy | trades | net bps/trade | Sharpe |", "|---|---|---|---|---|---|---|"]
        for k, v in rep["walk_forward"].items():
            t = v["trading"]
            L.append(f"| {k} | {v['family']} | {v['log_loss_pooled']:.4f} | {v['classification']['accuracy']:.3f} | "
                     f"{t['trades']} | {t['mean_net_bps_per_trade']:+.2f} | {t['sharpe']:+.2f} |")
        L.append("")
        if rep.get("holdout"):
            L += ["Final holdout:", "", "| model | log loss | trades | net bps/trade |", "|---|---|---|---|"]
            for k, v in rep["holdout"].items():
                L.append(f"| {k} | {v['log_loss_pooled']:.4f} | {v['trading']['trades']} | "
                         f"{v['trading']['mean_net_bps_per_trade']:+.2f} |")
            L.append("")
        L += ["Barren-plateau check (gradient variance): " +
              ", ".join(f"{k} {v:.1e}" for k, v in rep["barren_plateau_grad_var"].items()), ""]

    L += ["## 5. Sensitivity", ""]
    if sens:
        for sw, rows in sens["sweeps"].items():
            best = min(rows, key=lambda r: r["log_loss"])
            worst = max(rows, key=lambda r: r["log_loss"])
            L.append(f"- {sw}: log loss from {best['log_loss']:.4f} ({best['setting']}) to {worst['log_loss']:.4f} "
                     f"({worst['setting']}).")
            if sw == "bandwidth":
                L.append("  Kernel concentration (off-diagonal variance): " + ", ".join(
                    f"{r['setting'].split('=')[-1]}: {r.get('kernel', {}).get('offdiag_var', float('nan')):.1e}" for r in rows))
    else:
        L.append("Not run.")
    L.append("")

    L += ["## 6. QAOA (Model D)", ""]
    sel = (rep or {}).get("qaoa_selection") or {}
    if sel:
        L += [f"Selection of {sel['budget']} of {len(sel['strategies'])} research models:", "",
              "| method | energy gap | approx. ratio | seconds | OOS net bps |", "|---|---|---|---|---|"]
        for m, v in sel["methods"].items():
            L.append(f"| {m} | {v['gap']:.4f} | {v['approx_ratio']:.3f} | {v['seconds']:.2f} | {v['oos_net_bps_total']:+.1f} |")
        L.append("")
    if qb:
        L += [f"Scaling benchmark (p = {qb['p']}, {qb['instances']} random instances per size):", "",
              "| qubits | QAOA optimal share | QAOA approx. ratio | P(optimal) | QAOA s | exhaustive s |", "|---|---|---|---|---|---|"]
        for n, v in qb["sizes"].items():
            q = v["qaoa"]
            L.append(f"| {n} | {q['optimal'] * 100:.0f} % | {q['approx_ratio']:.3f} | {q['p_optimal']:.3f} | "
                     f"{q['seconds']:.2f} | {v['exhaustive']['seconds']:.4f} |")
        L.append("")
    if not sel and not qb:
        L += ["Not run.", ""]

    L += ["## 7. Hawkes order-flow model (Model E)", ""]
    if hk and "fit" in hk and hk["fit"]:
        f_ = hk["fit"]
        L.append(f"MLE on {f_['n_events']:,} events: beta {f_['beta']}/s, spectral radius {f_['spectral_radius']:.3f} "
                 f"(< 1 = stationary), log-likelihood {f_['loglik']:.0f} vs Poisson {f_['loglik_poisson']:.0f}.")
        for k in ("hawkes_vs_obi", "both_vs_obi", "hawkes_vs_constant"):
            if k in hk:
                ci = hk[k]["ci95"]
                L.append(f"- {k}: log-loss gain {hk[k]['logloss_gain']:+.4f} (CI {ci[0]:+.4f}, {ci[1]:+.4f})")
        if "error" in hk:
            L.append(f"Signal study: {hk['error']}")
    else:
        L.append("Not run (needs order-book recordings from the live bot: `python -m btc15m.quantum.hawkes --live-dir live_v2`).")
    L.append("")

    L += ["## 8. Forward paper ledger", ""]
    if man:
        L.append(f"Frozen {man['frozen_at']} at commit `{str(man['code_commit'])[:10]}` on data `{man['data']['fingerprint']}`.")
    if led["records"]:
        L += [f"Ledger: {led['records']} records, hash chain {'verified' if led['ok'] else 'BROKEN: ' + led['error']}.", "",
              "| model | family | resolved | hit rate | trades | paper P&L bps |", "|---|---|---|---|---|---|"]
        for k, v in led["models"].items():
            hit = f"{100 * v['hits'] / v['resolved']:.1f} %" if v["resolved"] else "–"
            L.append(f"| {k} | {v['family']} | {v['resolved']} | {hit} | {v['trades']} | {v['pnl_bps']:+.1f} |")
        n_res = max((v["resolved"] for v in led["models"].values()), default=0)
        if n_res < 96 * 21:
            L.append("")
            L.append(f"Only {n_res} resolved windows ({n_res / 96:.1f} days); the protocol asks for 21 days "
                     f"({96 * 21} windows) before reading these numbers.")
    else:
        L.append("No forward records yet.")
    L += ["", "## 9. Limitations", "",
          "- Simulated, noise-free circuits (a global depolarizing sweep is the only noise model); real hardware adds "
          "gate and readout errors and shot limits.",
          "- Small circuits (4 qubits by default) on PCA-compressed inputs: this tests the method, not large-scale quantum models.",
          "- Candle features only (no order book, funding or liquidations in the main dataset).",
          "- One asset, one horizon; costs are a fixed round-trip estimate.",
          "- GRU/LSTM baselines were not run (no PyTorch for the target Python).", ""]
    return "\n".join(L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts_quantum")
    a = ap.parse_args(argv)
    md = build(a.out)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "FINAL_REPORT.md")
    with open(path, "w") as f:
        f.write(md)
    print(md)
    print(f"report: {path}")


if __name__ == "__main__":
    main()
