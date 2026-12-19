"""Model D: QUBO selection of experimental strategies, solved by QAOA and by
classical methods.

Problem: choose a subset x in {0,1}^n of the research models (their simulated
per-row net returns) to run with equal weights:

    E(x) = lam_risk x' S x - mu' x + lam_budget (sum x - B)^2

with mu the mean net return and S the covariance, both scaled by the
average return sd so the energy is O(1). Using x_i^2 = x_i:
(sum x - B)^2 = sum_i (1 - 2B) x_i + 2 sum_{i<j} x_i x_j + B^2, which gives a
symmetric matrix Q with E(x) = x' Q x + const.

QAOA: with x_i = (1 - Z_i) / 2, H_C is diagonal in the computational basis
with entries E(x), so exp(-i gamma H_C) is an exact phase per basis state;
the mixer exp(-i beta sum X_i) is RX(2 beta) on every qubit.
  |gamma, beta> = prod_l exp(-i beta_l H_M) exp(-i gamma_l H_C) |+>^n
The angles minimize <H_C> (COBYLA, several random starts). The answer is
the lowest-energy bitstring among the most probable ones (as if measured).

Classical comparisons: exhaustive search (exact for n <= 20), simulated
annealing (single-bit Metropolis, geometric cooling) and greedy addition.
For a handful of strategies exhaustive search is exact and instant, so QAOA
can at best match it; the comparison measures how close it gets.

Scaling benchmark (random portfolio QUBOs from simulated strategy returns):

    python -m btc15m.quantum.qaoa --sizes 4,6,8,10 --instances 5 --out artifacts_quantum
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from . import simulator as sim


@dataclass
class QUBO:
    Q: np.ndarray
    const: float = 0.0

    @property
    def n(self) -> int:
        return len(self.Q)

    def energy(self, x: np.ndarray) -> np.ndarray:
        """Energies of bitstrings x, shape (..., n)."""
        x = np.asarray(x, float)
        return np.einsum("...i,ij,...j->...", x, self.Q, x) + self.const


def portfolio_qubo(returns: np.ndarray, budget: int, lam_risk: float = 1.0, lam_budget: float = 2.0) -> QUBO:
    """QUBO from a (T, n) matrix of per-period returns."""
    mu = returns.mean(axis=0)
    S = np.cov(returns, rowvar=False) if returns.shape[1] > 1 else np.array([[returns.var()]])
    scale = np.sqrt(np.mean(np.diag(S))) or 1.0
    mu_s, S_s = mu / scale, S / scale ** 2
    n = len(mu)
    Q = lam_risk * S_s.copy()
    Q[np.diag_indices(n)] += -mu_s + lam_budget * (1 - 2 * budget)
    off = ~np.eye(n, dtype=bool)
    Q[off] += lam_budget  # 2 sum_{i<j} x_i x_j split over (i,j) and (j,i)
    return QUBO(Q, lam_budget * budget ** 2)


def all_bitstrings(n: int) -> np.ndarray:
    """(2^n, n) bitstrings in the simulator's basis order (qubit 0 = most significant)."""
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int8)


def exhaustive(q: QUBO) -> Tuple[np.ndarray, float]:
    bs = all_bitstrings(q.n)
    e = q.energy(bs)
    i = int(np.argmin(e))
    return bs[i], float(e[i])


def greedy(q: QUBO) -> Tuple[np.ndarray, float]:
    x = np.zeros(q.n, dtype=np.int8)
    cur = float(q.energy(x))
    while True:
        best = None
        for i in np.where(x == 0)[0]:
            y = x.copy()
            y[i] = 1
            e = float(q.energy(y))
            if e < cur - 1e-12 and (best is None or e < best[0]):
                best = (e, y)
        if best is None:
            return x, cur
        cur, x = best


def simulated_annealing(q: QUBO, sweeps: int = 2000, t0: float = 2.0, t1: float = 1e-3, seed: int = 0) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, q.n).astype(np.int8)
    e = float(q.energy(x))
    best = (e, x.copy())
    for s in range(sweeps):
        t = t0 * (t1 / t0) ** (s / max(sweeps - 1, 1))
        for i in rng.permutation(q.n):
            y = x.copy()
            y[i] ^= 1
            ey = float(q.energy(y))
            if ey <= e or rng.random() < np.exp(-(ey - e) / t):
                x, e = y, ey
                if e < best[0]:
                    best = (e, x.copy())
    return best[1], best[0]


def qaoa_state(q: QUBO, gammas: np.ndarray, betas: np.ndarray, diag: np.ndarray) -> np.ndarray:
    n = q.n
    psi = np.full((1,) + (2,) * n, 2 ** (-n / 2), dtype=np.complex128)
    for g, b in zip(gammas, betas):
        psi = (np.exp(-1j * g * diag) * sim.flat(psi)[0]).reshape(psi.shape)
        for k in range(n):
            psi = sim.rot(psi, "rx", k, 2.0 * b)
    return sim.flat(psi)[0]


def qaoa(q: QUBO, p: int = 2, restarts: int = 8, seed: int = 0, top_k: int = 4) -> Dict:
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    bs = all_bitstrings(q.n)
    diag = q.energy(bs)
    span = float(diag.max() - diag.min()) or 1.0
    dn = (diag - diag.min()) / span  # normalized: gamma ranges are comparable across instances
    rng = np.random.default_rng(seed)

    def f(v):
        psi = qaoa_state(q, v[:p], v[p:], dn)
        return float(np.sum(np.abs(psi) ** 2 * dn))

    best = None
    n_eval = 0
    for _ in range(restarts):
        v0 = np.concatenate([rng.uniform(0, 2 * np.pi, p), rng.uniform(0, np.pi, p)])
        r = minimize(f, v0, method="COBYLA", options={"maxiter": 300, "rhobeg": 0.5})
        n_eval += r.nfev
        if best is None or r.fun < best.fun:
            best = r
    psi = qaoa_state(q, best.x[:p], best.x[p:], dn)
    pr = np.abs(psi) ** 2
    top = np.argsort(pr)[::-1][:top_k]
    i = top[np.argmin(diag[top])]
    i_opt = int(np.argmin(diag))
    return {"x": bs[i], "energy": float(diag[i]), "p_optimal": float(pr[i_opt]),
            "expected_energy": float(np.sum(pr * diag)), "gammas": best.x[:p].tolist(), "betas": best.x[p:].tolist(),
            "p": p, "evaluations": int(n_eval), "seconds": time.perf_counter() - t0}


def solve_all(q: QUBO, p: int = 2, seed: int = 0) -> Dict[str, dict]:
    """Every method on the same QUBO, with the energy gap to the optimum."""
    out = {}
    t = time.perf_counter()
    x, e = exhaustive(q)
    out["exhaustive"] = {"x": x, "energy": e, "seconds": time.perf_counter() - t}
    e_opt = e
    e_worst = float(q.energy(all_bitstrings(q.n)).max())
    t = time.perf_counter()
    x, e = simulated_annealing(q, seed=seed)
    out["simulated_annealing"] = {"x": x, "energy": e, "seconds": time.perf_counter() - t}
    t = time.perf_counter()
    x, e = greedy(q)
    out["greedy"] = {"x": x, "energy": e, "seconds": time.perf_counter() - t}
    out["qaoa"] = qaoa(q, p=p, seed=seed)
    for v in out.values():
        v["gap"] = float(v["energy"] - e_opt)
        # 1 = optimal, 0 = the worst bitstring
        v["approx_ratio"] = float((e_worst - v["energy"]) / (e_worst - e_opt)) if e_worst > e_opt else 1.0
        v["x"] = [int(b) for b in v["x"]]
    return out


def select_strategies(net: Dict[str, np.ndarray], budget: int = 2, p: int = 2, seed: int = 0) -> Dict:
    """Out-of-sample test of the selection: fit the QUBO on the first half of
    the strategies' per-row net returns, score each method's equal-weight
    pick on the second half."""
    names = list(net)
    R = np.stack([net[k] for k in names], axis=1)
    h = len(R) // 2
    q = portfolio_qubo(R[:h], budget)
    sols = solve_all(q, p=p, seed=seed)
    res = {"strategies": names, "budget": budget, "methods": {}}
    for m, v in sols.items():
        sel = [names[i] for i, b in enumerate(v["x"]) if b]
        pr = R[h:, [i for i, b in enumerate(v["x"]) if b]].mean(axis=1) if sel else np.zeros(len(R) - h)
        sd = pr.std()
        res["methods"][m] = {k: v[k] for k in v if k != "x"} | {
            "selected": sel, "oos_net_bps_total": float(pr.sum() * 1e4),
            "oos_sharpe": float(np.sqrt(365 * 96) * pr.mean() / sd) if sd > 0 else 0.0}
    return res


def benchmark(sizes=(4, 6, 8, 10), instances: int = 5, p: int = 2, seed: int = 0) -> Dict:
    """Mean gap, approximation ratio, P(optimal) and time per method and size."""
    rng = np.random.default_rng(seed)
    out: Dict = {"p": p, "instances": instances, "sizes": {}}
    for n in sizes:
        rows = {}
        for k in range(instances):
            R = rng.normal(rng.normal(0, 2e-4, n), 2e-3, (2000, n))
            sols = solve_all(portfolio_qubo(R, max(1, n // 3)), p=p, seed=seed + k)
            for m, v in sols.items():
                d = rows.setdefault(m, {"gap": [], "approx_ratio": [], "seconds": [], "optimal": [], "p_optimal": []})
                d["gap"].append(v["gap"])
                d["approx_ratio"].append(v["approx_ratio"])
                d["seconds"].append(v["seconds"])
                d["optimal"].append(v["gap"] <= 1e-9)
                if "p_optimal" in v:
                    d["p_optimal"].append(v["p_optimal"])
        out["sizes"][str(n)] = {m: {k: float(np.mean(v)) for k, v in d.items() if v} for m, d in rows.items()}
        q = out["sizes"][str(n)]["qaoa"]
        print(f"  n={n:2d}  qaoa: optimal {q['optimal'] * 100:5.1f} %  approx {q['approx_ratio']:.3f}  "
              f"P(opt) {q['p_optimal']:.3f}  {q['seconds']:.2f} s   exhaustive "
              f"{out['sizes'][str(n)]['exhaustive']['seconds'] * 1e3:.1f} ms", flush=True)
    return out


def main(argv=None) -> None:
    import argparse
    import json
    import os

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="4,6,8,10")
    ap.add_argument("--instances", type=int, default=5)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts_quantum")
    a = ap.parse_args(argv)
    res = benchmark(tuple(int(x) for x in a.sizes.split(",")), a.instances, a.p, a.seed)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "qaoa_benchmark.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"report: {a.out}/qaoa_benchmark.json")


if __name__ == "__main__":
    main()
