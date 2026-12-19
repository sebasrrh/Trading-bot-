"""Phase 4: probability ensemble with calibration.

    P_ens(y | x) = sum_m w_m P_m(y | x),  w_m >= 0, sum_m w_m = 1

Weights minimize the log loss of the members' validation predictions.
Validation rows come after each member's training rows, so these are
out-of-sample predictions in time. The test rows are never used. The
weights are a softmax of free parameters, optimized by L-BFGS with a small
pull towards equal weights (stabilizes the fit when members agree).

Calibration of the ensemble: none, Platt (multinomial logistic regression on
log-probabilities) or isotonic (one isotonic map per class, then
renormalized). The method is chosen by a two-fold chronological cross-fit
inside the validation rows, then refitted on all of them.

Binary members (VQC, MLP, logistic on P(up)) enter as three-class
probabilities: P(up) and P(down) scaled by 1 - n and P(neutral) = n, with n
the neutral share in the training rows.

Two ensembles are built on the same rows: all members (quantum and
classical) and classical members only. If the quantum members add
information, the first beats the second.

Not included: GRU / LSTM (PyTorch is unavailable for the target Python) and
the Hawkes signal (it needs order-book recordings, which the candle dataset
does not have; see hawkes.py for its own study).
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .evaluation import EvalConfig, score_split, summarize

CLASSES = np.array([0, 1, 2])


def to_three(p: np.ndarray, classes: np.ndarray, neutral_rate: float) -> np.ndarray:
    out = np.zeros((len(p), 3))
    if len(classes) == 2:  # binary P(down), P(up)
        out[:, 0] = p[:, 0] * (1 - neutral_rate)
        out[:, 1] = p[:, 1] * (1 - neutral_rate)
        out[:, 2] = neutral_rate
        return out
    for j, c in enumerate(classes):
        out[:, int(c)] = p[:, j]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def _ll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))))


def stack_weights(P: Sequence[np.ndarray], y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    from scipy.optimize import minimize

    P = np.stack(P)  # (M, n, 3)
    M = len(P)
    onehot = np.eye(3)[y]

    def f(v):
        w = np.exp(v - v.max())
        w /= w.sum()
        mix = np.einsum("m,mnk->nk", w, P)
        pk = np.clip(np.sum(mix * onehot, axis=1), 1e-9, 1.0)
        val = -np.mean(np.log(pk)) + l2 * np.sum((w - 1 / M) ** 2)
        g_w = -np.einsum("mnk,nk->m", P, onehot / pk[:, None]) / len(y) + 2 * l2 * (w - 1 / M)
        g_v = w * (g_w - np.dot(w, g_w))  # chain rule through the softmax
        return val, g_v

    r = minimize(f, np.zeros(M), jac=True, method="L-BFGS-B")
    w = np.exp(r.x - r.x.max())
    return w / w.sum()


def _fit_cal(method: str, p: np.ndarray, y: np.ndarray):
    if method == "none" or len(np.unique(y)) < 2:
        return lambda q: q
    if method == "platt":
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(max_iter=2000).fit(np.log(np.clip(p, 1e-9, 1)), y)

        def f(q):
            out = np.zeros((len(q), 3))
            out[:, m.classes_] = m.predict_proba(np.log(np.clip(q, 1e-9, 1)))
            return np.clip(out, 1e-6, 1) / np.clip(out, 1e-6, 1).sum(axis=1, keepdims=True)

        return f
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        maps = [IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p[:, k], (y == k).astype(float))
                for k in range(3)]

        def g(q):
            out = np.column_stack([maps[k].predict(q[:, k]) for k in range(3)])
            return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)

        return g
    raise ValueError(method)


def choose_calibration(p: np.ndarray, y: np.ndarray, methods=("none", "platt", "isotonic")):
    """Two-fold chronological cross-fit inside the validation rows."""
    h = len(y) // 2
    scores = {}
    for m in methods:
        s = 0.0
        for a, b in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
            s += _ll(_fit_cal(m, p[a], y[a])(p[b]), y[b])
        scores[m] = s / 2
    best = min(scores, key=scores.get)
    return best, _fit_cal(best, p, y), scores


def ensemble(results: Dict[str, dict], members: List[str], df: pd.DataFrame, cfg: EvalConfig,
             rv_cut: np.ndarray, name: str, family: str) -> dict:
    members = [m for m in members if m in results]
    if len(members) < 2:
        raise ValueError(f"{name}: fewer than two members available")
    y3 = df["y"].to_numpy(int)
    n_splits = len(results[members[0]]["_splits"])
    res = []
    for s in range(n_splits):
        t0 = time.perf_counter()
        raw = [results[m]["_splits"][s] for m in members]
        tr, va, te = raw[0]["tr"], raw[0]["va"], raw[0]["te"]
        nr = float(np.mean(y3[tr] == 2))
        Pv = [to_three(r["pv"], r["classes"], nr) for r in raw]
        Pt = [to_three(r["pt"], r["classes"], nr) for r in raw]
        w = stack_weights(Pv, y3[va])
        pv = np.einsum("m,mnk->nk", w, np.stack(Pv))
        pt = np.einsum("m,mnk->nk", w, np.stack(Pt))
        method, cal, cal_scores = choose_calibration(pv, y3[va])
        pv, pt = cal(pv), cal(pt)
        out = score_split(pv, pt, CLASSES, "y", df, tr, va, te, cfg)
        member_fit = sum(results[m]["folds"][s]["fit_s"] for m in members)
        member_pred = sum(results[m]["folds"][s]["pred_s"] for m in members)
        out.update(fit_s=member_fit + time.perf_counter() - t0, pred_s=member_pred,
                   describe={"members": members, "weights": dict(zip(members, np.round(w, 4).tolist())),
                             "calibration": method, "calibration_cv_logloss": cal_scores},
                   raw={"pv": pv, "pt": pt, "classes": CLASSES, "tr": tr, "va": va, "te": te})
        res.append(out)
    r = summarize(name, family, "y", "members", res, df, cfg, rv_cut)
    r["describe"]["weights_by_fold"] = [x["describe"]["weights"] for x in res]
    return r


def disagreement(results: Dict[str, dict], members: List[str]) -> Dict:
    """How often members disagree on the predicted direction of E[R]
    (same rows), and the mean pairwise correlation of their E[R]."""
    members = [m for m in members if m in results]
    E = np.stack([np.sign(results[m]["_er"]) for m in members])
    agree = np.mean(np.all(E == E[0], axis=0))
    C = np.corrcoef(np.stack([results[m]["_er"] for m in members]))
    iu = np.triu_indices(len(members), 1)
    return {"members": members, "share_all_agree_on_sign": float(agree),
            "mean_pairwise_corr_expected_return": float(np.nanmean(C[iu])) if len(members) > 1 else 1.0}
