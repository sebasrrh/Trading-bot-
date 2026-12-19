"""'Secure only' bets: what the paper accounts may still bet once they are
+$150 above their reference (the Kalshi paper rules, see README).

No bet is certain. A KXBTC15M contract settles on the 60-second average of
the CF Benchmarks BRTI before the window closes, against the official
strike. A bet counts as secure here only when every independent check says
the outcome is already all but decided, and the price still pays for the
small remaining risk:

1. Clean state: no safe-mode reason (fresh feeds, no clock skew or data
   loss, Kalshi's official strike published, our strike close to it).
2. Late in the window: 30 s <= time left <= 300 s, so little time remains
   for the price to cross the strike.
3. Far from the strike in conservative volatility units:
       x = ln(S / K) - mu_basis            (moved onto Kalshi's index)
       var = m^2 * max(rv_300, rv_900, rv_3600, model rate) * tau_eff + sd_basis^2
       z = |x| / sqrt(var) >= 4
   The volatility is the largest recent estimate, doubled (m = 2), so a
   sudden volatility burst is already priced in. tau_eff is the variance
   horizon of the 60-second settlement average.
4. Every price agrees: Coinbase, the multi-exchange composite (at least two
   other venues live) and the index-adjusted price are all on the same
   side of the strike, each at least 8 bps away.
5. Every model agrees: the model and the formula both give that side at
   least 97 %.
6. The market agrees: Kalshi's own mid for that side is at least 80 cents
   (if the market disagrees that strongly, something is off).
7. Still worth it: the conservative probability, min(model, formula,
   Phi(z)), minus the full cost (price + slippage + fee) is at least
   1 cent per contract.

If any check fails, no bet. Sizing is a flat cap of 2 % of the bankroll per
window (Kelly is meaningless at probabilities near 1), and a loss on a
secure bet pauses that account for 12 hours: the checks were wrong for the
market of the moment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Dict, List, Optional

_N = NormalDist()


@dataclass
class SecureConfig:
    tau_min_s: float = 30.0
    tau_max_s: float = 300.0
    z_min: float = 4.0
    vol_mult: float = 2.0
    min_margin_bps: float = 8.0
    min_other_venues: int = 2
    min_model_p: float = 0.97
    min_market_p: float = 0.80
    min_edge: float = 0.01
    max_frac: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SecureCheck:
    ok: bool
    reason: str  # "secure" or the first failed check
    side: str = ""  # 'buy_yes' | 'buy_no'
    q: float = math.nan  # conservative probability of the chosen side
    z: float = math.nan
    margin_bps: float = math.nan
    failed: Optional[List[str]] = None

    def public(self) -> dict:
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in asdict(self).items()}


def _fin(*v: float) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def check(cfg: SecureConfig, snap: Dict[str, float], pv: Dict[str, float], p_model: float, p_formula: float,
          bid: float, ask: float, safe_reasons: List[str], basis_mu_bps: float = 0.0, basis_sd_bps: float = 0.0,
          comp: float = math.nan, comp_n: int = 0) -> SecureCheck:
    """Every check is evaluated (the dashboard lists all that failed); the
    first failure is the reason."""
    failed: List[str] = []
    S, K = snap.get("S", math.nan), snap.get("K", math.nan)
    tau = snap.get("tau_s", math.nan)
    if safe_reasons:
        failed.append("not_clean:" + safe_reasons[0])
    if not snap.get("k_official"):
        failed.append("no_official_strike")
    if not (_fin(tau) and cfg.tau_min_s <= tau <= cfg.tau_max_s):
        failed.append("too_early" if _fin(tau) and tau > cfg.tau_max_s else "tau_gate")
    if not (_fin(S, K) and S > 0 and K > 0):
        return SecureCheck(False, (failed or ["no_price"])[0], failed=failed or ["no_price"])
    mu = basis_mu_bps if _fin(basis_mu_bps) else 0.0
    sdb = basis_sd_bps if _fin(basis_sd_bps) else 0.0
    logm = snap.get("logm", math.nan)
    if not _fin(logm):
        logm = math.log(S / K)
    x = logm - mu * 1e-4  # settlement-average-aware, on Kalshi's index
    side = "buy_yes" if x > 0 else "buy_no"
    sgn = 1.0 if x > 0 else -1.0
    # conservative volatility: the largest recent estimate, multiplied
    rates = [snap.get(k, math.nan) for k in ("rv_300", "rv_900", "rv_3600")] + [pv.get("sigma_rate", math.nan)]
    rates = [r for r in rates if _fin(r) and r > 0]
    te = snap.get("tau_eff_s", math.nan)
    horizon = te if _fin(te) and te >= 0 else tau
    z = math.nan
    if not rates or not _fin(horizon):
        failed.append("no_volatility")
    else:
        var = (cfg.vol_mult ** 2) * max(rates) * max(horizon, 0.0) + (sdb * 1e-4) ** 2
        z = abs(x) / math.sqrt(var) if var > 0 else math.inf
        if z < cfg.z_min:
            failed.append("too_close_to_strike")
    # every price on the same side, each by the margin
    margins = [sgn * x * 1e4, sgn * math.log(S / K) * 1e4]
    if comp_n >= cfg.min_other_venues and _fin(comp) and comp > 0:
        margins.append(sgn * math.log(comp / K) * 1e4)
    else:
        failed.append("too_few_venues")
    margin = min(margins)
    if margin < cfg.min_margin_bps:
        failed.append("prices_disagree" if margin <= 0 else "margin_too_small")
    # every model on the same side
    pm = p_model if side == "buy_yes" else 1.0 - p_model
    pf = p_formula if side == "buy_yes" else 1.0 - p_formula
    if not (_fin(pm, pf) and min(pm, pf) >= cfg.min_model_p):
        failed.append("models_disagree")
    # the market on the same side
    if not _fin(bid, ask):
        failed.append("no_quote")
        pmk = math.nan
    else:
        mid = 0.5 * (bid + ask)
        pmk = mid if side == "buy_yes" else 1.0 - mid
        if pmk < cfg.min_market_p:
            failed.append("market_disagrees")
    q = min(v for v in (pm, pf, _N.cdf(z) if _fin(z) else math.nan) if _fin(v)) if _fin(pm, pf) else math.nan
    if failed:
        return SecureCheck(False, failed[0], side, q, z, margin, failed)
    return SecureCheck(True, "secure", side, q, z, margin, [])
