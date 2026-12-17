"""Volatility forecast, analytic prior, residual model and calibration.

Model stack for p_t = P(S_T >= K | F_t):

1. **HAR-RV-CJ variance forecast** (Corsi 2009; Andersen-Bollerslev-Diebold 2007)
   on the 5 s grid, horizons 5m / 15m / 1h, continuous part from Bipower
   Variation and a separate jump term:

       ln RV_fwd = b0 + b1 ln C_5m + b2 ln C_15m + b3 ln C_1h + b4 ln(1 + J_15m/C_15m) + e
       sigma_hat^2 = exp(x'b + s_e^2 / 2)        (log-normal bias correction)

   Fitted on the training fold only; optionally blended with short-dated ATM IV.
2. **Analytic digital prior** ``quant_indicators.digital_up_prob`` with carry
   drift (funding), Gram-Charlier skew from realised skewness scaled to the
   horizon (gamma_tau = gamma_5s / sqrt(tau/5s)), optional 25-delta RR smile
   term, and settlement-noise variance (half-spread^2: the settlement print is a
   trade at bid or ask). Its logit is the LightGBM ``init_score``.
3. **LightGBM residual** in logit space on microstructure / flow / cross-venue
   / regime features, monotone non-decreasing in z, ln(S/K) and the prior logit.
4. **Out-of-fold calibration** on a purged, time-ordered calibration slice:
   isotonic, Platt, temperature, beta (Kull et al. 2017).

``FeatureBuilder.transform`` is the only place derived features are computed;
the live scorer calls the same object on a one-row column mapping.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import lightgbm as lgb
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression

from .core import SECONDS_PER_YEAR, FUNDING_INTERVAL_S, WINDOW_NS
from .quant_indicators import digital_up_prob, logit, norm_pdf, sigmoid, touch_prob

# snapshot keys that are bookkeeping / scale-dependent, never model inputs
META_COLS = {
    "ts", "window_id", "elapsed_s", "K", "S", "last_trade", "logm", "half_spread_log",
    "settle_book_age_s", "lead_book_age_s", "book_ok", "is_warmed_up", "n_rv",
    "rv_300", "rv_900", "rv_3600", "bpv_300", "bpv_900", "bpv_3600",
    "medrv_300", "medrv_900", "medrv_3600", "iv_atm", "rr25", "tau_s", "tau_eff_s", "k_official",
}
LABEL_COLS = {"K_settle", "S_T", "y", "fwd_rv", "fwd_dmid_spr", "label_ok", "regime", "direction"}
MONOTONE_UP = ("z", "logm_bps", "base_logit")
#: Slowly varying *levels* (liquidity, carry, vol level, impact level). With a
#: few hundred 15-minute labels they act as window identifiers and the trees
#: memorise windows; their information enters through the prior (HAR sigma,
#: carry drift, skew) and the scale-free composites (z_flow = lambda*Q/sigma sqrt(tau),
#: vol_decile, spread_regime) instead. Use feature_set='all' with a long history.
SLOW_TOKENS = (
    "amihud", "funding", "premium", "basis_bps", "oi_delta", "kyle_t", "kyle_lambda", "kyle_r2",
    "kyle_perm", "vpin_rank", "vpin_speed", "eff_spread", "log_rv", "log_medrv", "sigma_ann",
    "har_vs", "lam_long", "branching", "vol_pct", "rskew", "skew_tau", "jump_share",
)
EPS_RATE = 1e-12
#: snapshot features that change sign under the price reflection ln S -> -ln S
#: (direction-carrying); everything else (spreads, depth, intensities, VPIN,
#: impact levels, vol) is invariant.
ODD_TOKENS = (
    "obi_l1", "obi_l5", "obi_w10", "micro_disloc", "_ofi_", "_svi_", "snotional", "int_imb",
    "leadlag_", "basis_z", "rskew", "funding", "premium", "oi_delta",
    "bi_l5", "hk_mid_imb", "hk_press_imb",
)


def is_odd(col: str) -> bool:
    return any(t in col for t in ODD_TOKENS)


def usable_mask(df: pd.DataFrame, tau_min_s: float = 5.0) -> np.ndarray:
    m = (df["is_warmed_up"] > 0) & (df["tau_s"] >= tau_min_s)
    if "label_ok" in df:
        m &= df["label_ok"] > 0
    return m.to_numpy()


def _col(cols: Mapping[str, np.ndarray], k: str, n: int) -> np.ndarray:
    v = cols.get(k)
    if v is None:
        return np.full(n, np.nan)
    return np.asarray(v, dtype=np.float64)


# --------------------------------------------------------------------------
# HAR-RV-CJ
# --------------------------------------------------------------------------


class HARModel:
    """Log HAR-RV with Bipower continuous components and a jump term."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.beta: Optional[np.ndarray] = None
        self.s2 = 0.0
        self.fallback_rate = 1e-8
        self.n_fit = 0

    @staticmethod
    def design(cols: Mapping[str, np.ndarray], n: int) -> np.ndarray:
        c5 = np.maximum(_col(cols, "bpv_300", n), EPS_RATE)
        c15 = np.maximum(_col(cols, "bpv_900", n), EPS_RATE)
        c60 = np.maximum(_col(cols, "bpv_3600", n), EPS_RATE)
        rv15 = _col(cols, "rv_900", n)
        j = np.maximum(rv15 - c15, 0.0)
        return np.column_stack([np.ones(n), np.log(c5), np.log(c15), np.log(c60), np.log1p(j / c15)])

    def fit(self, df: pd.DataFrame) -> "HARModel":
        X = self.design(df, len(df))
        y = df["fwd_rv"].to_numpy(np.float64)
        ok = np.isfinite(X).all(1) & np.isfinite(y) & (y > 0)
        X, y = X[ok], np.log(y[ok])
        self.n_fit = int(ok.sum())
        if self.n_fit < 50:
            self.beta = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
            self.s2 = 0.0
        else:
            A = X.T @ X + self.ridge * np.eye(X.shape[1]) * len(y)
            A[0, 0] -= self.ridge * len(y)  # don't shrink the intercept
            self.beta = np.linalg.solve(A, X.T @ y)
            self.s2 = float(np.var(y - X @ self.beta))
        rv = df["rv_900"].to_numpy(np.float64)
        rv = rv[np.isfinite(rv) & (rv > 0)]
        self.fallback_rate = float(np.median(rv)) if len(rv) else 1e-8
        return self

    def predict_rate(self, cols: Mapping[str, np.ndarray], n: int) -> np.ndarray:
        X = self.design(cols, n)
        out = np.exp(X @ self.beta + 0.5 * self.s2)
        bad = ~np.isfinite(out)
        if bad.any():
            alt = _col(cols, "rv_900", n)
            alt = np.where(np.isfinite(alt) & (alt > 0), alt, self.fallback_rate)
            out = np.where(bad, alt, out)
        return np.maximum(out, EPS_RATE)


# --------------------------------------------------------------------------
# Stoikov micro-price
# --------------------------------------------------------------------------


class StoikovMicroprice:
    """First-order Stoikov (2018) micro-price adjustment G1(I, S).

    G1(I, S) = E[M_{t+h} - M_t | I_t, S_t] in units of the spread, estimated on
    an imbalance x spread grid, antisymmetrised (G1(I) = -G1(1-I)) and shrunk
    toward 0 by n/(n + n0). micro-price = mid + spread * G1.
    """

    def __init__(self, n_imb: int = 10, n0: float = 200.0, clip_spreads: float = 20.0) -> None:
        self.n_imb = n_imb
        self.n0 = n0
        self.clip = clip_spreads
        self.spread_edges = np.array([np.inf])
        self.G = np.zeros((n_imb, 1))

    def _bins(self, imb: np.ndarray, spread_bps: np.ndarray):
        i = np.clip((imb * self.n_imb).astype(np.int64), 0, self.n_imb - 1)
        s = np.searchsorted(self.spread_edges, spread_bps, side="right")
        s = np.clip(s, 0, len(self.spread_edges) - 1)
        return i, s

    def fit(self, df: pd.DataFrame) -> "StoikovMicroprice":
        imb = (df["spot_obi_l1"].to_numpy() + 1.0) / 2.0
        spr = df["spot_spread_bps"].to_numpy()
        y = df["fwd_dmid_spr"].to_numpy()
        ok = np.isfinite(imb) & np.isfinite(spr) & np.isfinite(y)
        imb, spr, y = imb[ok], spr[ok], np.clip(y[ok], -self.clip, self.clip)
        if len(y) < 500:
            return self
        q = np.unique(np.quantile(spr, [0.5, 0.9]))
        self.spread_edges = np.r_[q, np.inf]
        ns = len(self.spread_edges)
        i, s = self._bins(imb, spr)
        G = np.zeros((self.n_imb, ns))
        for si in range(ns):
            for ii in range(self.n_imb):
                m = (i == ii) & (s == si)
                c = int(m.sum())
                if c:
                    G[ii, si] = y[m].mean() * c / (c + self.n0)
        self.G = 0.5 * (G - G[::-1, :])
        return self

    def adjust(self, imb: np.ndarray, spread_bps: np.ndarray) -> np.ndarray:
        imb = np.asarray(imb, dtype=np.float64)
        spread_bps = np.asarray(spread_bps, dtype=np.float64)
        ok = np.isfinite(imb) & np.isfinite(spread_bps)
        out = np.full(imb.shape, np.nan)
        if ok.any():
            i, s = self._bins(imb[ok], spread_bps[ok])
            out[ok] = self.G[i, s]
        return out


# --------------------------------------------------------------------------
# Derived features (shared train/serve)
# --------------------------------------------------------------------------


@dataclass
class PriorConfig:
    iv_weight: float = 0.5  # blend weight on IV^2 when a fresh IV is present
    skew_shrink: float = 0.5
    rv_sample_s: float = 5.0
    carry_sign: float = 1.0  # drift = carry_sign * funding / 8h
    tau_floor_s: float = 1.0


class FeatureBuilder:
    def __init__(self, har: HARModel, stoikov: StoikovMicroprice, prior: PriorConfig, raw_features: List[str]) -> None:
        self.har = har
        self.stoikov = stoikov
        self.prior = prior
        self.raw_features = list(raw_features)
        self.spread_edges = np.array([np.inf])
        self.derived = [
            "z", "base_logit", "logm_bps", "log_tau", "tau_bucket", "sigma_ann_log", "har_vs_rv",
            "p_touch", "skew_tau", "z_flow_perp", "z_flow_spot", "stoikov_adj", "stoikov_z",
            "leadlag_z_1", "leadlag_z_5", "leadlag_z_30", "vol_decile", "spread_regime",
            "log_rv_300", "log_rv_3600", "log_medrv_900",
        ]

    def fit_regimes(self, df: pd.DataFrame) -> None:
        s = df["spot_spread_bps"].to_numpy()
        s = s[np.isfinite(s)]
        if len(s):
            self.spread_edges = np.r_[np.unique(np.quantile(s, [0.33, 0.66, 0.95])), np.inf]

    @property
    def feature_names(self) -> List[str]:
        return self.derived + [f for f in self.raw_features if f not in self.derived]

    def transform(self, cols: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        n = len(np.atleast_1d(cols["tau_s"]))
        P = self.prior
        tau_t = np.maximum(_col(cols, "tau_s", n), P.tau_floor_s)  # clock time to settlement
        # variance horizon: equals tau unless the contract settles on an
        # average (Kalshi 'avg60'), whose effective horizon the engine computes
        te = _col(cols, "tau_eff_s", n)
        tau = np.where(np.isfinite(te), np.maximum(te, 0.05), tau_t)
        rate = self.har.predict_rate(cols, n)
        rate_har = rate.copy()
        iv = _col(cols, "iv_atm", n)
        has_iv = np.isfinite(iv) & (iv > 0)
        rate = np.where(has_iv, P.iv_weight * iv * iv / SECONDS_PER_YEAR + (1 - P.iv_weight) * rate, rate)
        var_diff = rate * tau
        hs = np.nan_to_num(_col(cols, "half_spread_log", n), nan=0.0)
        noise = hs * hs
        var_total = var_diff + noise
        sd = np.sqrt(var_total)
        logm = _col(cols, "logm", n)
        fund = np.nan_to_num(_col(cols, "funding_bps", n), nan=0.0) * 1e-4
        mu_tau = P.carry_sign * fund / FUNDING_INTERVAL_S * tau
        rsk = np.nan_to_num(_col(cols, "rskew_3600", n), nan=0.0)
        skew_tau = np.clip(P.skew_shrink * rsk / np.sqrt(tau / P.rv_sample_s), -1.0, 1.0)
        # smile term phi(d1) * (dsigma/dz) / sigma  (sticky-z RR25 slope)
        rr = _col(cols, "rr25", n)
        sig_ann = np.sqrt(rate * SECONDS_PER_YEAR)
        d2 = (logm + mu_tau - 0.5 * var_diff) / sd
        smile = np.where(has_iv & np.isfinite(rr), norm_pdf(d2 + np.sqrt(var_diff)) * (rr / 1.349) / sig_ann, 0.0)
        p_base = digital_up_prob(logm, var_diff, mu_tau, skew_tau, smile, noise)
        out: Dict[str, np.ndarray] = {
            "p_base": p_base,
            "base_logit": logit(p_base),
            "z": logm / sd,
            "logm_bps": logm * 1e4,
            "log_tau": np.log(tau_t),
            "tau_bucket": np.digitize(tau_t, [60.0, 180.0, 420.0]).astype(np.float64),
            "sigma_ann_log": np.log(sig_ann),
            "sigma_rate": rate,
            "var_total": var_total,
            "har_vs_rv": np.log(rate_har / np.maximum(_col(cols, "rv_900", n), EPS_RATE)),
            "p_touch": touch_prob(logm, var_total),
            "skew_tau": skew_tau,
        }
        for v in ("perp", "spot"):
            lam = _col(cols, f"{v}_kyle_lambda_long", n)
            q = _col(cols, f"{v}_snotional_60", n)
            out[f"z_flow_{v}"] = lam * q * 1e-4 / sd
        imb = (_col(cols, "spot_obi_l1", n) + 1.0) / 2.0
        spr = _col(cols, "spot_spread_bps", n)
        adj = self.stoikov.adjust(imb, spr)
        out["stoikov_adj"] = adj
        out["stoikov_z"] = adj * spr * 1e-4 / sd
        for h in (1, 5, 30):
            out[f"leadlag_z_{h}"] = _col(cols, f"leadlag_{h}", n) * 1e-4 / sd
        vp = _col(cols, "vol_pct", n)
        out["vol_decile"] = np.where(np.isfinite(vp), np.clip(np.floor(vp * 10), 0, 9), np.nan)
        out["spread_regime"] = np.where(np.isfinite(spr), np.searchsorted(self.spread_edges, spr, side="right"), np.nan).astype(np.float64)
        for k in ("rv_300", "rv_3600", "medrv_900"):
            out[f"log_{k}"] = np.log(np.maximum(_col(cols, k, n), EPS_RATE))
        return out

    def matrix(self, cols: Mapping[str, np.ndarray], derived: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        d = derived if derived is not None else self.transform(cols)
        n = len(d["z"])
        mats = []
        for f in self.feature_names:
            mats.append(d[f] if f in d else _col(cols, f, n))
        X = np.column_stack(mats).astype(np.float64)
        X[~np.isfinite(X)] = np.nan
        return X


# --------------------------------------------------------------------------
# Calibrators
# --------------------------------------------------------------------------


def _fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Tiny unpenalised (ridge-stabilised) logistic regression; returns [w..., b]."""
    n, k = X.shape

    def f(w):
        m = X @ w[:-1] + w[-1]
        pr = sigmoid(m)
        g = np.r_[X.T @ (pr - y) / n + 2 * ridge * w[:-1], np.mean(pr - y)]
        return float(np.mean(np.logaddexp(0, m) - y * m) + ridge * w[:-1] @ w[:-1]), g

    x0 = np.r_[np.ones(k) / k, 0.0]
    return minimize(f, x0, jac=True, method="L-BFGS-B").x


class Calibrator:
    name = "identity"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return np.clip(p, 1e-6, 1 - 1e-6)


class PlattCalibrator(Calibrator):
    name = "platt"

    def fit(self, p, y):
        self.w = _fit_logistic(logit(p)[:, None], y)
        return self

    def transform(self, p):
        return np.clip(sigmoid(self.w[0] * logit(p) + self.w[1]), 1e-6, 1 - 1e-6)


class TemperatureCalibrator(Calibrator):
    """q = sigmoid(logit(p) / T): one parameter, preserves the 0.5 point."""

    name = "temperature"

    def fit(self, p, y):
        z = logit(p)

        def nll(lt: float) -> float:
            q = np.clip(sigmoid(z / math.exp(lt)), 1e-12, 1 - 1e-12)
            return -float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

        self.T = math.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
        return self

    def transform(self, p):
        return np.clip(sigmoid(logit(p) / self.T), 1e-6, 1 - 1e-6)


class BetaCalibrator(Calibrator):
    """Beta calibration: logit q = a ln p - b ln(1-p) + c, a,b >= 0."""

    name = "beta"

    def _feats(self, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, p, y):
        X = self._feats(p)
        w = _fit_logistic(X, y)
        if w[0] < 0 or w[1] < 0:  # Kull et al.: drop the offending term
            keep = 1 if w[0] < 0 else 0
            w1 = _fit_logistic(X[:, [keep]], y)
            w = np.zeros(3)
            w[keep], w[2] = max(w1[0], 0.0), w1[1]
        self.w = w
        return self

    def transform(self, p):
        X = self._feats(p)
        return np.clip(sigmoid(X @ self.w[:2] + self.w[2]), 1e-6, 1 - 1e-6)


class IsotonicCalibrator(Calibrator):
    name = "isotonic"

    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def transform(self, p):
        return np.clip(self.iso.predict(p), 1e-6, 1 - 1e-6)


CALIBRATORS = {c.name: c for c in (Calibrator, PlattCalibrator, TemperatureCalibrator, BetaCalibrator, IsotonicCalibrator)}


# --------------------------------------------------------------------------
# Regularised linear baseline with offset
# --------------------------------------------------------------------------


class LinearOffsetLogit:
    """L2 logistic regression with the prior logit as a fixed offset."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = l2

    def _std(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        Z = np.nan_to_num(Z, nan=0.0)
        return np.clip(Z, -5, 5)

    def fit(self, X: np.ndarray, y: np.ndarray, offset: np.ndarray) -> "LinearOffsetLogit":
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (e.g. perp inputs on a spot-only config)
            self.mu = np.nanmean(X, 0)
            sd = np.nanstd(X, 0)
        self.mu = np.nan_to_num(self.mu)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        Z = self._std(X)
        n, k = Z.shape
        lam = self.l2 / n

        def f(w):
            m = offset + Z @ w[:-1] + w[-1]
            pr = sigmoid(m)
            ll = np.mean(np.logaddexp(0, m) - y * m)
            g = np.r_[Z.T @ (pr - y) / n + 2 * lam * w[:-1], np.mean(pr - y)]
            return ll + lam * float(w[:-1] @ w[:-1]), g

        res = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.w = res.x
        return self

    def margin(self, X: np.ndarray, offset: np.ndarray) -> np.ndarray:
        return offset + self._std(X) @ self.w[:-1] + self.w[-1]


# --------------------------------------------------------------------------
# Full probability model
# --------------------------------------------------------------------------


@dataclass
class ModelConfig:
    lgb_params: dict = field(
        default_factory=lambda: dict(
            objective="binary",
            learning_rate=0.03,
            num_leaves=7,
            min_data_in_leaf=1000,
            feature_fraction=0.7,
            bagging_fraction=0.7,
            bagging_freq=1,
            lambda_l2=10.0,
            max_bin=63,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
            num_threads=4,
            seed=11,
        )
    )
    num_boost_round: int = 600
    early_stopping: int = 100
    calibration: str = "temperature"
    fit_frac: float = 0.65
    es_frac: float = 0.175
    purge_windows: int = 1
    #: synthetic strikes per training snapshot (conditional-CDF augmentation)
    strike_aug: int = 8
    aug_z_range: float = 2.5
    #: also strike-augment the early-stopping slice (more stable than one bit
    #: per window). Calibration always uses real strikes (+ mirror images).
    aug_es_cal: bool = True
    #: reflection-symmetry augmentation (see ProbabilityModel._mirror)
    mirror_aug: bool = True
    #: 'fast' drops slow, window-identifying levels (see SLOW_TOKENS)
    feature_set: str = "fast"
    linear_l2: float = 50.0
    prior: PriorConfig = field(default_factory=PriorConfig)


def time_split_windows(wids: np.ndarray, fracs: Sequence[float], purge: int) -> List[np.ndarray]:
    """Split the time-ordered unique windows into consecutive blocks (sizes by
    ``fracs``), dropping the first ``purge`` windows of every block after the
    first so no label/target horizon straddles two blocks. Returns row masks."""
    u = np.unique(wids)
    cuts = np.round(np.cumsum(fracs) / np.sum(fracs) * len(u)).astype(int)
    starts = np.r_[0, cuts[:-1]]
    masks = []
    for k, (a, b) in enumerate(zip(starts, cuts)):
        a2 = a + (purge if k > 0 else 0)
        masks.append(np.isin(wids, u[a2:b]))
    return masks


class ProbabilityModel:
    VERSION = 1

    def __init__(self, engine_cfg: dict, mcfg: Optional[ModelConfig] = None) -> None:
        self.engine_cfg = engine_cfg
        self.cfg = mcfg or ModelConfig()
        self.har = HARModel()
        self.stoikov = StoikovMicroprice()
        self.fb: Optional[FeatureBuilder] = None
        self.booster: Optional[lgb.Booster] = None
        self.best_iter = 0
        self.linear: Optional[LinearOffsetLogit] = None
        self.calibrators: Dict[str, Calibrator] = {}
        self.base_calibrator: Optional[Calibrator] = None
        self.info: dict = {}

    @staticmethod
    def raw_feature_list(df: pd.DataFrame) -> List[str]:
        return [
            c for c in df.columns
            if c not in META_COLS and c not in LABEL_COLS and df[c].dtype.kind in "fiub" and df[c].notna().any()
        ]

    def _mirror(self, d: pd.DataFrame) -> pd.DataFrame:
        """Reflection-symmetry augmentation: append the mirror image of every row.

        Under ln S -> -ln S every direction-carrying feature flips sign, ln(S/K)
        and ln(S_T/S) flip, and the outcome becomes 1{S_T <= K}. Training on both
        removes the one thing a few hundred windows cannot identify — the sample
        drift of the training period — while keeping every conditional
        (flow -> drift, imbalance -> next move) relationship. Genuine
        unconditional asymmetry (negative skew) stays in the prior through the
        realised-skew term, which is itself flipped consistently.
        """
        if not self.cfg.mirror_aug:
            return d
        e = d.copy()
        for c in e.columns:
            if is_odd(c) and e[c].dtype.kind == "f":
                e[c] = -e[c]
        e["logm"] = -e["logm"]
        e["K"] = e["S"] / np.exp(e["logm"])
        e["S_T"] = e["S"] * e["S"] / e["S_T"]
        e["y"] = (np.log(e["S_T"] / e["K"]) >= 0).astype(np.float64)
        return pd.concat([d, e], ignore_index=True)

    def _augment(self, d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Conditional-CDF strike augmentation.

        S_T is observed, so the outcome is known for *every* strike, not only the
        window open. Each training snapshot is replicated with strikes at random
        standardised moneyness z' ~ U(-a, a): K' = S_t exp(-z' sigma sqrt(tau)),
        y' = 1{S_T >= K'}. Raw microstructure features do not depend on K, so the
        model must explain outcomes across strikes with the same market state,
        which removes the "memorise the window" solution and turns one bit per
        window into a sample of the terminal distribution. Purging is unaffected
        (all copies keep their window id). Evaluation uses real strikes only.
        """
        d = self._mirror(d)
        k = self.cfg.strike_aug
        if k <= 0:
            return d
        sd = np.sqrt(self.fb.transform(d)["var_total"])
        parts = [d]
        lst = np.log(d["S_T"].to_numpy() / d["S"].to_numpy())
        for _ in range(k):
            e = d.copy()
            lm = rng.uniform(-self.cfg.aug_z_range, self.cfg.aug_z_range, len(d)) * sd
            e["logm"] = lm
            e["K"] = e["S"] / np.exp(lm)
            e["y"] = (lst + lm >= 0).astype(np.float64)
            parts.append(e)
        return pd.concat(parts, ignore_index=True)

    def fit(self, df: pd.DataFrame) -> "ProbabilityModel":
        df = df[usable_mask(df)].sort_values("ts").reset_index(drop=True)
        wid = df["window_id"].to_numpy()
        c = self.cfg
        m_fit, m_es, m_cal = time_split_windows(wid, [c.fit_frac, c.es_frac, 1 - c.fit_frac - c.es_frac], c.purge_windows)
        # fwd_rv looks 900 s ahead: HAR rows must end one window before ES starts
        d_fit = df[m_fit]
        har_rows = d_fit[d_fit["window_id"] < d_fit["window_id"].max()]
        self.har.fit(har_rows)
        self.stoikov.fit(d_fit)
        raw = self.raw_feature_list(d_fit)
        if c.feature_set == "fast":
            raw = [f for f in raw if not any(t in f for t in SLOW_TOKENS)]
        self.fb = FeatureBuilder(self.har, self.stoikov, c.prior, raw)
        if c.feature_set == "fast":
            self.fb.derived = [f for f in self.fb.derived if not any(t in f for t in SLOW_TOKENS)]
        self.fb.fit_regimes(d_fit)
        D = self.fb.transform(df)
        X = self.fb.matrix(df, D)
        y = df["y"].to_numpy(np.float64)
        base = D["base_logit"]
        names = self.fb.feature_names
        mono = [1 if f in MONOTONE_UP else 0 for f in names]
        params = dict(c.lgb_params, monotone_constraints=mono)
        rng = np.random.default_rng(c.lgb_params.get("seed", 0))
        a_fit = self._augment(df[m_fit], rng)
        Da = self.fb.transform(a_fit)
        dtr = lgb.Dataset(self.fb.matrix(a_fit, Da), a_fit["y"].to_numpy(np.float64), init_score=Da["base_logit"], feature_name=names, free_raw_data=False)
        if c.aug_es_cal:
            a_es = self._augment(df[m_es], rng)
            De = self.fb.transform(a_es)
            dva = lgb.Dataset(self.fb.matrix(a_es, De), a_es["y"].to_numpy(np.float64), init_score=De["base_logit"], reference=dtr)
        else:
            dva = lgb.Dataset(X[m_es], y[m_es], init_score=base[m_es], reference=dtr)
        params["min_data_in_leaf"] = int(params["min_data_in_leaf"] * (c.strike_aug + 1) * (2 if c.mirror_aug else 1) / 9)
        self.booster = lgb.train(
            params, dtr, num_boost_round=c.num_boost_round, valid_sets=[dva],
            callbacks=[lgb.early_stopping(c.early_stopping, verbose=False)],
        )
        self.best_iter = int(self.booster.best_iteration or self.booster.current_iteration())
        self.linear = LinearOffsetLogit(c.linear_l2).fit(self.fb.matrix(a_fit, Da), a_fit["y"].to_numpy(np.float64), Da["base_logit"])
        # calibrate on real strikes (+ their mirror images): calibration must
        # match the live z-distribution, which strike augmentation does not
        d_cal = self._mirror(df[m_cal])
        Dc = self.fb.transform(d_cal)
        yc = d_cal["y"].to_numpy(np.float64)
        p_cal_raw = sigmoid(Dc["base_logit"] + self.booster.predict(self.fb.matrix(d_cal, Dc), raw_score=True, num_iteration=self.best_iter))
        for name, cls in CALIBRATORS.items():
            self.calibrators[name] = cls().fit(p_cal_raw, yc)
        self.base_calibrator = CALIBRATORS[c.calibration]().fit(Dc["p_base"], yc)
        self.info = {
            "n_fit": int(m_fit.sum()), "n_es": int(m_es.sum()), "n_cal": int(m_cal.sum()),
            "windows": int(len(np.unique(wid))), "best_iter": self.best_iter, "n_fit_aug": int(len(a_fit)),
            "features": names,
            "har_beta": self.har.beta.tolist(), "har_s2": self.har.s2,
        }
        return self

    def predict(self, cols: Mapping[str, np.ndarray], all_calibrators: bool = False) -> Dict[str, np.ndarray]:
        assert self.fb is not None and self.booster is not None
        D = self.fb.transform(cols)
        X = self.fb.matrix(cols, D)
        base = D["base_logit"]
        resid = self.booster.predict(X, raw_score=True, num_iteration=self.best_iter)
        p_raw = sigmoid(base + resid)
        out = {
            "p_base": D["p_base"],
            "p_base_cal": self.base_calibrator.transform(D["p_base"]),
            "p_raw": p_raw,
            "p_cal": self.calibrators[self.cfg.calibration].transform(p_raw),
            "p_linear": sigmoid(self.linear.margin(X, base)),
            "z": D["z"],
            "sigma_ann": np.exp(D["sigma_ann_log"]),
            "var_total": D["var_total"],
        }
        if all_calibrators:
            for k, cal in self.calibrators.items():
                out[f"p_cal_{k}"] = cal.transform(p_raw)
        return out

    def feature_importance(self, top: int = 25) -> pd.DataFrame:
        imp = self.booster.feature_importance("gain", iteration=self.best_iter)
        df = pd.DataFrame({"feature": self.fb.feature_names, "gain": imp})
        df["gain_share"] = df["gain"] / max(df["gain"].sum(), 1e-12)
        return df.sort_values("gain", ascending=False).head(top).reset_index(drop=True)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"version": self.VERSION, "model": self}, f)

    @staticmethod
    def load(path: str) -> "ProbabilityModel":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        assert blob["version"] == ProbabilityModel.VERSION
        return blob["model"]
