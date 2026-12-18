"""Coinbase vs the settlement index (paper bets on Kalshi only).

Kalshi settles on the CF Benchmarks BRTI, an index over several exchanges;
the bot reads Coinbase. Each window gives one free measurement of the gap:
our own strike (the 60-second Coinbase average before the open) against
Kalshi's (the same average of the BRTI). Both are 60-second averages, like
the settlement itself, so their log difference has the size of the error
the settlement price will have.

Two uses, both in the live paper layer only (features and models unchanged):

* guard: a window whose measured gap is too large means our feed is off
  (a stall, a reconnect, a stale price): no bets in it;
* adjust: the probability is moved by the typical gap (median of recent
  windows) and widened by its spread, so a price a few bps from the strike
  no longer looks like a sure thing.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, Optional, Tuple

_N = NormalDist()


class BasisTracker:
    def __init__(self, guard_bps: float = 20.0, keep: int = 96, min_n: int = 8,
                 prior_sd_bps: float = 8.0, floor_sd_bps: float = 2.0) -> None:
        self.guard_bps = guard_bps
        self.keep = keep
        self.min_n = min_n
        self.prior_sd_bps = prior_sd_bps
        self.floor_sd_bps = floor_sd_bps
        self.b: Dict[int, float] = {}  # window_id -> log(own / official) in bps
        # with the multi-exchange composite (composite.py): log(composite strike / official)
        self.r: Dict[int, float] = {}

    def config(self) -> dict:
        return {"guard_bps": self.guard_bps, "keep": self.keep, "min_n": self.min_n,
                "prior_sd_bps": self.prior_sd_bps, "floor_sd_bps": self.floor_sd_bps,
                "adjust": "median shift + robust sd"}

    def observe(self, wid: int, k_own: float, k_official: float) -> None:
        if wid in self.b or not (k_own > 0 and k_official > 0):
            return
        self.b[wid] = 1e4 * math.log(k_own / k_official)
        for w in sorted(self.b)[: max(0, len(self.b) - self.keep)]:
            del self.b[w]

    def observe_composite(self, wid: int, k_comp: float, k_official: float) -> None:
        if wid in self.r or not (k_comp > 0 and k_official > 0):
            return
        self.r[wid] = 1e4 * math.log(k_comp / k_official)
        for w in sorted(self.r)[: max(0, len(self.r) - self.keep)]:
            del self.r[w]

    def current(self, wid: int) -> float:
        return self.b.get(wid, math.nan)

    def blocked(self, wid: int) -> bool:
        b = self.b.get(wid)
        return b is not None and abs(b) > self.guard_bps

    def stats(self, which: str = "coinbase") -> Tuple[float, float, int]:
        """(median bps, robust sd bps, n) over recent windows within the guard.
        Before min_n windows: no shift and the prior sd. ``which``: the
        Coinbase gap, or the composite's residual gap."""
        d = self.b if which == "coinbase" else self.r
        v = sorted(x for x in d.values() if abs(x) <= self.guard_bps)
        n = len(v)
        if n < self.min_n:
            return 0.0, self.prior_sd_bps, n
        med = _median(v)
        mad = _median(sorted(abs(x - med) for x in v))
        return med, max(1.4826 * mad, self.floor_sd_bps), n

    def shift(self, coinbase_mid: float, comp: float, n_venues: int) -> Tuple[float, float, str]:
        """(expected Coinbase - index gap in bps, its sd in bps, source).
        With other venues live: today's Coinbase - composite gap plus the
        composite's typical residual; else the typical Coinbase gap."""
        if n_venues >= 1 and comp > 0 and coinbase_mid > 0:
            mu_r, sd_r, _ = self.stats("composite")
            return 1e4 * math.log(coinbase_mid / comp) + mu_r, sd_r, "composite"
        mu, sd, _ = self.stats()
        return mu, sd, "coinbase"

    def adjust(self, p: float, var_total: float, mu: Optional[float] = None, sd: Optional[float] = None) -> float:
        """P(YES) with Coinbase moved onto the index: the log-moneyness is
        shifted by -mu (bps) and the variance gets the gap's variance."""
        if not (0.0 < p < 1.0) or not (var_total > 0):
            return p
        if mu is None or sd is None:
            mu, sd, _ = self.stats()
        s = math.sqrt(var_total)
        sb = sd * 1e-4
        z = _N.inv_cdf(min(max(p, 1e-9), 1 - 1e-9))
        z2 = (z * s - mu * 1e-4) / math.sqrt(s * s + sb * sb)
        return _N.cdf(z2)

    def to_state(self) -> dict:
        return {"coinbase": {str(k): v for k, v in self.b.items()}, "composite": {str(k): v for k, v in self.r.items()}}

    def load_state(self, st: Optional[dict]) -> None:
        st = st or {}
        if "coinbase" not in st and "composite" not in st:  # older file: Coinbase gaps only
            st = {"coinbase": st}
        self.b = {int(k): float(v) for k, v in (st.get("coinbase") or {}).items()}
        self.r = {int(k): float(v) for k, v in (st.get("composite") or {}).items()}

    def status(self, wid: int) -> dict:
        mu, sd, n = self.stats()
        mr, sr, nr = self.stats("composite")
        return {"current_bps": self.current(wid), "median_bps": mu, "sd_bps": sd, "n": n,
                "guard_bps": self.guard_bps, "blocked": self.blocked(wid),
                "comp_current_bps": self.r.get(wid, math.nan), "comp_median_bps": mr, "comp_sd_bps": sr, "comp_n": nr}


def _median(v):
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
