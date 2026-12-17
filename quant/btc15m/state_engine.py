"""Bounded market state: the ONE implementation of every model feature.

``MarketState`` is fed normalised events (``core``) in arrival order and can be
asked for a feature snapshot at any time t. It is used unchanged by:

* research replay of synthetic tapes          (data_pipeline.replay)
* research replay of recorded live raw files  (data_pipeline.load_recorded_events)
* the live engine                             (live_scorer)

so training and serving features are the same code path by construction. The
``SnapshotScheduler`` defines *when* snapshots are taken (fixed grid aligned to
epoch multiples, strict-backward: a snapshot at t sees events with ts < t), and
is also shared by replay and live.

Memory is bounded: books are pruned, every rolling window is a fixed ring or
bucket array, and per-window settlement state keeps only the last few windows.
"""

from __future__ import annotations

import bisect
import heapq
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .core import (
    BBO,
    NS_PER_S,
    PERP,
    SPOT,
    WINDOW_NS,
    BookDelta,
    BookSnapshot,
    Control,
    ImpliedVol,
    MarkFunding,
    OfficialStrike,
    OpenInterest,
    Trade,
    window_end_ns,
    window_id,
    window_start_ns,
)
from .quant_indicators import (
    NAN,
    VPIN,
    Amihud,
    CountBinner,
    EWMeanVar,
    EWVolumeWeighted,
    GridSampler,
    KyleLambda,
    LeeReady,
    MultiScaleIntensity,
    NumpyRing,
    RealizedVariance,
    TimeBuckets,
    decay,
    depth_imbalance,
    ofi_increment,
    top_imbalance,
    weighted_microprice,
)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class VenueConfig:
    name: str
    #: where top-of-book comes from: 'book' (local L2) or 'bbo' (bookTicker)
    tob_source: str
    #: 'spot' / 'futures' Binance diff-depth sync rules (U/u/pu ids), 'stream'
    #: (the WebSocket itself sends a full snapshot, then ordered updates with no
    #: ids: Coinbase level2_batch, Bitstamp order_book), or None (no L2)
    depth_mode: Optional[str]
    vpin_bucket_volume: float
    book_levels: int = 10
    max_book_levels: int = 2000


@dataclass
class EngineConfig:
    venues: Dict[str, VenueConfig]
    settlement_venue: str = SPOT
    lead_venue: str = PERP
    rv_sample_s: float = 5.0
    rv_windows_s: Tuple[float, ...] = (300.0, 900.0, 3600.0)
    flow_windows_s: Tuple[float, ...] = (10.0, 60.0, 300.0)
    ofi_windows_s: Tuple[float, ...] = (5.0, 30.0, 120.0)
    intensity_taus_s: Tuple[float, ...] = (2.0, 30.0, 300.0)
    kyle_bars_s: Tuple[float, float] = (2.0, 30.0)
    kyle_half_life_bars: Tuple[float, float] = (300.0, 60.0)
    vpin_n_buckets: int = 50
    fano_bin_s: float = 10.0
    fano_n_bins: int = 180
    leadlag_horizons_s: Tuple[int, ...] = (1, 5, 30)
    basis_half_life_s: float = 1800.0
    depth_ew_half_life_s: float = 60.0
    strike_rule: str = "open"  # 'open' | 'prev_close' | 'round:<step>' | 'avg60' (Kalshi KXBTC15M)
    tie_up: bool = True  # outcome = 1{S_T >= K} (True) or 1{S_T > K}
    settlement_grace_s: float = 2.0
    warmup_min_rv_returns: int = 180  # 15 min of 5 s returns
    vol_hist_minutes: int = 1440
    stale_book_s: float = 5.0
    iv_max_age_s: float = 600.0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict) -> "EngineConfig":
        d = dict(d)
        d["venues"] = {k: VenueConfig(**v) for k, v in d["venues"].items()}
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = tuple(v)
        return EngineConfig(**d)


def preset_config(name: str = "synthetic") -> EngineConfig:
    """'synthetic' matches data_pipeline's generator; 'binance' is BTCUSDT
    spot (depth@100ms diffs) + USDS-M perp (bookTicker). Same structure, so
    feature definitions are identical; only scale constants differ."""
    if name == "synthetic":
        venues = {
            SPOT: VenueConfig(SPOT, "book", "spot", vpin_bucket_volume=5.0),
            PERP: VenueConfig(PERP, "bbo", None, vpin_bucket_volume=10.0),
        }
    elif name == "binance":
        venues = {
            SPOT: VenueConfig(SPOT, "book", "spot", vpin_bucket_volume=25.0),
            PERP: VenueConfig(PERP, "bbo", None, vpin_bucket_volume=150.0),
        }
    elif name in SPOT_ONLY_PRESETS:
        # one spot venue, no perp: cross-venue features (basis, lead-lag,
        # funding, OI) are NaN and the settlement venue is also the "lead".
        depth = "stream" if name in ("coinbase", "bitstamp") else "spot"
        vb = 2.0 if name in ("coinbase", "bitstamp") else 5.0
        # 'kalshi_spot': the Kalshi KXBTC15M contract — strike and settlement are
        # 60 one-second prices averaged over the minute before open / close
        rule = "avg60" if name == "kalshi_spot" else "open"
        return EngineConfig(venues={SPOT: VenueConfig(SPOT, "book", depth, vpin_bucket_volume=vb)}, lead_venue=SPOT, strike_rule=rule)
    elif name.endswith(".json"):
        # a live run's run_info.json: replay recorded data with the exact
        # engine config the live engine used (parity)
        import json

        with open(name) as f:
            return EngineConfig.from_dict(json.load(f)["engine_cfg"])
    else:
        raise ValueError(name)
    return EngineConfig(venues=venues)


#: presets with only a spot venue (public USD exchanges have no perp)
SPOT_ONLY_PRESETS = ("synthetic_spot", "kalshi_spot", "coinbase", "bitstamp")


# --------------------------------------------------------------------------
# Order book + Binance diff-depth synchroniser
# --------------------------------------------------------------------------


class L2Book:
    """Price-level book (dict per side) with cached best levels and pruning."""

    __slots__ = ("bids", "asks", "best_bid", "best_ask", "max_levels", "version", "_top_cache", "_top_ver")

    def __init__(self, max_levels: int = 2000) -> None:
        self.bids: Dict[float, float] = {}
        self.asks: Dict[float, float] = {}
        self.best_bid = NAN
        self.best_ask = NAN
        self.max_levels = max_levels
        self.version = 0
        self._top_cache = None
        self._top_ver = -1

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.best_bid = self.best_ask = NAN
        self.version += 1

    def load(self, bids, asks) -> None:
        self.bids = {p: q for p, q in bids if q > 0}
        self.asks = {p: q for p, q in asks if q > 0}
        self._recompute()
        self.version += 1

    def apply(self, bids, asks) -> None:
        rb = ra = False
        for p, q in bids:
            if q > 0:
                self.bids[p] = q
                if not (p <= self.best_bid):  # also handles NaN best
                    self.best_bid = p
            elif self.bids.pop(p, None) is not None and p == self.best_bid:
                rb = True
        for p, q in asks:
            if q > 0:
                self.asks[p] = q
                if not (p >= self.best_ask):
                    self.best_ask = p
            elif self.asks.pop(p, None) is not None and p == self.best_ask:
                ra = True
        if rb:
            self.best_bid = max(self.bids) if self.bids else NAN
        if ra:
            self.best_ask = min(self.asks) if self.asks else NAN
        self.version += 1
        if len(self.bids) > self.max_levels or len(self.asks) > self.max_levels:
            self._prune()

    def _recompute(self) -> None:
        self.best_bid = max(self.bids) if self.bids else NAN
        self.best_ask = min(self.asks) if self.asks else NAN

    def _prune(self) -> None:
        keep = self.max_levels // 2
        if len(self.bids) > self.max_levels:
            self.bids = {p: self.bids[p] for p in heapq.nlargest(keep, self.bids)}
        if len(self.asks) > self.max_levels:
            self.asks = {p: self.asks[p] for p in heapq.nsmallest(keep, self.asks)}
        self._recompute()

    @property
    def valid(self) -> bool:
        return bool(self.bids) and bool(self.asks) and self.best_bid < self.best_ask

    def top(self, n: int):
        if self._top_ver == self.version:
            return self._top_cache
        bp = heapq.nlargest(n, self.bids)
        ap = heapq.nsmallest(n, self.asks)
        res = (bp, [self.bids[p] for p in bp], ap, [self.asks[p] for p in ap])
        self._top_cache, self._top_ver = res, self.version
        return res


class DepthSynchronizer:
    """Binance diff-depth sequencing (spot: U/u; USDS-M futures: U/u/pu).

    States: WAIT_SNAPSHOT (buffer diffs, need REST snapshot) -> LIVE.
    Any gap invalidates the book and returns to WAIT_SNAPSHOT with
    ``needs_snapshot = True`` so the feed layer fetches a fresh snapshot.
    """

    def __init__(self, mode: str, buffer_max: int = 5000) -> None:
        assert mode in ("spot", "futures", "stream")
        self.mode = mode
        self.live = False
        self.needs_snapshot = True
        self.last_u = -1
        self.buffer: Deque[BookDelta] = deque(maxlen=buffer_max)
        self.gaps = 0
        self.resyncs = 0

    def reset(self) -> None:
        self.live = False
        self.needs_snapshot = True
        self.last_u = -1
        self.buffer.clear()

    def on_delta(self, d: BookDelta) -> Tuple[List[BookDelta], bool]:
        """Returns (deltas to apply now, gap_detected)."""
        if self.mode == "stream":
            # ordered by the socket; no ids to check. Before a snapshot there
            # is nothing to apply the update to, and the feed's next snapshot
            # (sent by the exchange on (re)subscribe) supersedes it anyway.
            return ([d], False) if self.live else ([], False)
        if not self.live:
            self.buffer.append(d)
            return [], False
        ok = (d.prev_final_id == self.last_u) if self.mode == "futures" else (d.first_id == self.last_u + 1)
        if d.final_id <= self.last_u:
            return [], False  # duplicate / stale
        if not ok:
            self.gaps += 1
            self.reset()
            self.buffer.append(d)
            return [], True
        self.last_u = d.final_id
        return [d], False

    def on_snapshot(self, last_update_id: int) -> Tuple[List[BookDelta], bool]:
        """Returns (buffered deltas to apply after loading the snapshot, ok)."""
        if self.mode == "stream":
            if not self.live:
                self.resyncs += 1
            self.live = True
            self.needs_snapshot = False
            return [], True
        L = last_update_id
        out: List[BookDelta] = []
        first = True
        for d in self.buffer:
            if self.mode == "futures":
                if d.final_id < L:
                    continue
                if first:
                    if not (d.first_id <= L <= d.final_id):
                        return self._fail()
                elif d.prev_final_id != self.last_u:
                    return self._fail()
            else:
                if d.final_id <= L:
                    continue
                if first:
                    if not (d.first_id <= L + 1 <= d.final_id):
                        return self._fail()
                elif d.first_id != self.last_u + 1:
                    return self._fail()
            out.append(d)
            self.last_u = d.final_id
            first = False
        if first:
            self.last_u = L
        self.buffer.clear()
        self.live = True
        self.needs_snapshot = False
        self.resyncs += 1
        return out, True

    def _fail(self) -> Tuple[List[BookDelta], bool]:
        # snapshot too old relative to buffered stream: keep buffering, refetch
        self.live = False
        self.needs_snapshot = True
        self.last_u = -1
        return [], False


# --------------------------------------------------------------------------
# Per-venue state
# --------------------------------------------------------------------------


HK_TYPES = ("c+", "c-", "l+", "l-", "s", "b")
HK_TAUS = (10.0, 60.0)


def _imb(a: float, b: float) -> float:
    t = a + b
    return (a - b) / t if t > 1e-9 else 0.0


def base_imbalance(bid_px, ask_px, level: int = 5) -> float:
    """Base Imbalance (Busetto & Formentin 2023; Raffaelli et al. 2026, eq. 1):
    ((P1bid - Plbid) - (Plask - P1ask)) / ((P1bid - Plbid) + (Plask - P1ask)).
    > 0 when the bid side is spread out (thin) relative to the ask side."""
    if len(bid_px) < level or len(ask_px) < level:
        return NAN
    db = bid_px[0] - bid_px[level - 1]
    da = ask_px[level - 1] - ask_px[0]
    return (db - da) / (db + da) if db + da > 0 else NAN


class VenueState:
    """Top-of-book, L2, trade flow and microstructure estimators for one venue."""

    # flow series indices in TimeBuckets
    _BN, _SN, _NB, _NS = 0, 1, 2, 3

    def __init__(self, vc: VenueConfig, ec: EngineConfig) -> None:
        self.cfg = vc
        self.name = vc.name
        self.book = L2Book(vc.max_book_levels)
        self.sync = DepthSynchronizer(vc.depth_mode) if vc.depth_mode in ("spot", "futures", "stream") else None
        self.book_ok = False
        self.bid = self.ask = self.bq = self.aq = NAN
        self.tob_ts = 0
        self.flow = TimeBuckets(1.0, max(ec.flow_windows_s), 4)
        self.flow_windows = ec.flow_windows_s
        self.ofi = TimeBuckets(1.0, max(ec.ofi_windows_s), 1)
        self.ofi_windows = ec.ofi_windows_s
        self.depth_ew = EWMeanVar()
        self.depth_last_ts: Optional[int] = None
        self.depth_hl = ec.depth_ew_half_life_s
        self.int_buy = MultiScaleIntensity(ec.intensity_taus_s)
        self.int_sell = MultiScaleIntensity(ec.intensity_taus_s)
        # LOB event intensities (Raffaelli et al. 2026, multivariate Hawkes on
        # LOB events): mid up / down, level-1 liquidity + / -, sell / buy
        # pressure; exponential kernels at 10 s and 60 s
        self.hk = {k: MultiScaleIntensity(HK_TAUS) for k in HK_TYPES}
        self.event_log: Optional[list] = None  # research hook (lob_hawkes.py)
        self.fano = CountBinner(ec.fano_bin_s, ec.fano_n_bins)
        self.kyle_s = KyleLambda(ec.kyle_bars_s[0], ec.kyle_half_life_bars[0])
        self.kyle_l = KyleLambda(ec.kyle_bars_s[1], ec.kyle_half_life_bars[1])
        self.vpin = VPIN(vc.vpin_bucket_volume, ec.vpin_n_buckets)
        self.amihud = Amihud(60.0, 15.0)
        self.eff_spread = EWVolumeWeighted(120.0)
        self.lr = LeeReady()
        self.lr_agree = EWVolumeWeighted(600.0)
        self.last_trade_px = NAN
        self.last_trade_ts = 0
        self.last_msg_ts = 0
        self.n_msgs = 0
        self.n_crossed = 0
        self.skew = EWMeanVar()  # recv - exchange time, ms

    # ---- top of book ----------------------------------------------------
    @property
    def tob_valid(self) -> bool:
        return self.bid > 0 and self.ask > self.bid and self.bq > 0 and self.aq > 0

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask) if self.tob_valid else NAN

    def _set_tob(self, ts: int, bid: float, bq: float, ask: float, aq: float) -> None:
        if not (bid > 0 and ask > bid):
            self.n_crossed += 1
            return
        if self.tob_valid:
            if bid == self.bid and ask == self.ask and bq == self.bq and aq == self.aq:
                return
            e = ofi_increment(bid, bq, ask, aq, self.bid, self.bq, self.ask, self.aq)
            self.ofi.add(ts, (e,))
            self._lob_events(ts, bid, bq, ask, aq)
        d = decay((ts - self.depth_last_ts) / 1e9, self.depth_hl) if self.depth_last_ts else 0.0
        self.depth_ew.update(0.5 * (bq + aq), d)
        self.depth_last_ts = ts
        self.bid, self.bq, self.ask, self.aq = bid, bq, ask, aq
        self.tob_ts = ts
        lm = math.log(0.5 * (bid + ask))
        self.kyle_s.on_mid(ts, lm)
        self.kyle_l.on_mid(ts, lm)

    def _lob_events(self, ts: int, bid: float, bq: float, ask: float, aq: float) -> None:
        """Classify a top-of-book change into the paper's LOB event types."""
        pm, nm = self.bid + self.ask, bid + ask
        if nm > pm:
            codes: Tuple[str, ...] = ("c+",)
        elif nm < pm:
            codes = ("c-",)
        else:
            c = []
            if bq > self.bq or aq > self.aq:
                c.append("l+")
            if bq < self.bq or aq < self.aq:
                c.append("l-")
            if aq > self.aq or bq < self.bq:
                c.append("s")
            if bq > self.bq or aq < self.aq:
                c.append("b")
            codes = tuple(c)
        for k in codes:
            self.hk[k].update(ts)
        if self.event_log is not None and codes:
            self.event_log.append((ts, codes, 0.5 * nm))

    def _tob_from_book(self, ts: int) -> None:
        if not self.book.valid:
            return
        bb, ba = self.book.best_bid, self.book.best_ask
        self._set_tob(ts, bb, self.book.bids[bb], ba, self.book.asks[ba])

    # ---- event handlers -------------------------------------------------
    def _touch(self, ts: int, exch_ts: int) -> None:
        self.last_msg_ts = ts
        self.n_msgs += 1
        if exch_ts > 0:
            self.skew.update((ts - exch_ts) / 1e6, 0.99)

    def on_trade(self, ev: Trade) -> None:
        self._touch(ev.ts, ev.exch_ts)
        ts, px, qty = ev.ts, ev.price, ev.qty
        mid = self.mid
        lr = self.lr.classify(px, mid)
        if ev.buyer_is_maker is None:
            sign = lr
        else:
            sign = -1 if ev.buyer_is_maker else 1
            self.lr_agree.update(ts, 1.0 if lr == sign else 0.0, qty)
        notional = px * qty
        c = float(ev.count)
        if sign > 0:
            self.flow.add(ts, (notional, 0.0, c, 0.0))
            self.int_buy.update(ts, c)
        else:
            self.flow.add(ts, (0.0, notional, 0.0, c))
            self.int_sell.update(ts, c)
        self.fano.on_event(ts, c)
        sn = sign * notional / 1e6
        self.kyle_s.on_trade(ts, sn)
        self.kyle_l.on_trade(ts, sn)
        self.vpin.on_trade(ts, qty, sign)
        self.amihud.on_trade(ts, px, notional)
        if math.isfinite(mid) and mid > 0:
            self.eff_spread.update(ts, 2.0 * abs(px - mid) / mid * 1e4, qty)
        self.last_trade_px = px
        self.last_trade_ts = ts

    def on_bbo(self, ev: BBO) -> None:
        self._touch(ev.ts, ev.exch_ts)
        if self.cfg.tob_source == "bbo":
            self._set_tob(ev.ts, ev.bid, ev.bid_qty, ev.ask, ev.ask_qty)

    def on_book_snapshot(self, ev: BookSnapshot) -> None:
        self._touch(ev.ts, ev.exch_ts)
        self.book.load(ev.bids, ev.asks)
        if ev.is_partial or self.sync is None:
            self.book_ok = self.book.valid
        else:
            pending, ok = self.sync.on_snapshot(ev.last_update_id)
            if ok:
                for d in pending:
                    self.book.apply(d.bids, d.asks)
            else:
                self.book.clear()
                if self.cfg.tob_source == "book":
                    self.bid = self.ask = self.bq = self.aq = NAN
            self.book_ok = ok and self.book.valid
        if self.book_ok and self.cfg.tob_source == "book":
            self._tob_from_book(ev.ts)

    def on_book_delta(self, ev: BookDelta) -> None:
        self._touch(ev.ts, ev.exch_ts)
        if self.sync is None:
            self.book.apply(ev.bids, ev.asks)
        else:
            todo, gap = self.sync.on_delta(ev)
            if gap:
                self.invalidate_book()
                return
            for d in todo:
                self.book.apply(d.bids, d.asks)
            if not self.sync.live:
                return
        self.book_ok = self.book.valid
        if self.book_ok and self.cfg.tob_source == "book":
            self._tob_from_book(ev.ts)

    def invalidate_book(self) -> None:
        self.book.clear()
        self.book_ok = False
        if self.sync is not None:
            self.sync.reset()
        if self.cfg.tob_source == "book":
            self.bid = self.ask = self.bq = self.aq = NAN

    @property
    def needs_snapshot(self) -> bool:
        return self.sync is not None and self.sync.needs_snapshot

    # ---- features -------------------------------------------------------
    def features(self, now: int, out: Dict[str, float]) -> None:
        p = self.name + "_"
        if self.tob_valid:
            bid, ask, bq, aq = self.bid, self.ask, self.bq, self.aq
            mid = 0.5 * (bid + ask)
            out[p + "spread_bps"] = (ask - bid) / mid * 1e4
            out[p + "obi_l1"] = top_imbalance(bq, aq)
            out[p + "micro_disloc_bps"] = (weighted_microprice(bid, bq, ask, aq) - mid) / mid * 1e4
        else:
            out[p + "spread_bps"] = out[p + "obi_l1"] = out[p + "micro_disloc_bps"] = NAN
        if self.book_ok and self.cfg.depth_mode is not None:
            bps, bqs, aps, aqs = self.book.top(self.cfg.book_levels)
            out[p + "obi_l5"] = depth_imbalance(bqs, aqs, 5)
            out[p + "obi_w10"] = depth_imbalance(bqs, aqs, 10, half_life_levels=2.0)
            out[p + "bi_l5"] = base_imbalance(bps, aps, 5)
        else:
            out[p + "obi_l5"] = out[p + "obi_w10"] = out[p + "bi_l5"] = NAN
        hv = {k: v.values(now) for k, v in self.hk.items()}
        for i, tau in enumerate(HK_TAUS):
            t = int(tau)
            out[f"{p}hk_mid_imb_{t}"] = _imb(hv["c+"][i], hv["c-"][i])
            out[f"{p}hk_press_imb_{t}"] = _imb(hv["b"][i], hv["s"][i])
        out[p + "hk_liq_imb_60"] = _imb(hv["l+"][1], hv["l-"][1])
        out[p + "hk_mid_rate_60"] = math.log1p(hv["c+"][1] + hv["c-"][1])
        dnorm = self.depth_ew.mean if self.depth_ew.n > 0 and self.depth_ew.mean > 0 else NAN
        for w in self.ofi_windows:
            out[f"{p}ofi_{int(w)}"] = float(self.ofi.window(now, w)[0]) / dnorm if dnorm == dnorm else NAN
        long_rate = NAN
        for w in self.flow_windows:
            bn, sn, nb, ns = self.flow.window(now, w)
            tot = bn + sn
            out[f"{p}svi_{int(w)}"] = (bn - sn) / tot if tot > 0 else 0.0
            if w == self.flow_windows[1]:
                out[f"{p}snotional_{int(w)}"] = (bn - sn) / 1e6
            if w == self.flow_windows[-1]:
                long_rate = tot / w
        bn0, sn0, _, _ = self.flow.window(now, self.flow_windows[0])
        short_rate = (bn0 + sn0) / self.flow_windows[0]
        out[p + "vol_ratio"] = short_rate / long_rate if long_rate > 0 else NAN
        ib = self.int_buy.values(now)
        isl = self.int_sell.values(now)
        tot = [a + b for a, b in zip(ib, isl)]
        out[p + "lam_short"] = math.log1p(tot[0])
        out[p + "lam_long"] = math.log1p(tot[-1])
        out[p + "burst"] = tot[0] / tot[-1] if tot[-1] > 1e-9 else NAN
        mid_i = len(tot) // 2
        out[p + "int_imb"] = (ib[mid_i] - isl[mid_i]) / tot[mid_i] if tot[mid_i] > 1e-9 else 0.0
        out[p + "branching"] = self.fano.branching()
        ls, ll = self.kyle_s.reg.slope(), self.kyle_l.reg.slope()
        enough = self.kyle_s.reg.n >= 30
        out[p + "kyle_lambda"] = ls if enough else NAN
        out[p + "kyle_lambda_long"] = ll if self.kyle_l.reg.n >= 20 else NAN
        out[p + "kyle_r2"] = self.kyle_s.reg.r2() if enough else NAN
        out[p + "kyle_t"] = self.kyle_s.reg.tstat() if enough else NAN
        if enough and self.kyle_l.reg.n >= 20 and abs(ls) > 1e-9:
            out[p + "kyle_perm"] = max(-5.0, min(5.0, ll / ls))
        else:
            out[p + "kyle_perm"] = NAN
        out[p + "vpin"] = self.vpin.vpin()
        out[p + "vpin_rank"] = self.vpin.rank()
        out[p + "vpin_speed"] = self.vpin.clock_speed()
        a = self.amihud.value()
        out[p + "amihud"] = math.log1p(a) if a == a else NAN
        out[p + "eff_spread_bps"] = self.eff_spread.value()


# --------------------------------------------------------------------------
# Settlement / strike tracking
# --------------------------------------------------------------------------


class StrikeTracker:
    """Tracks K and S_T per 15-minute window from settlement-venue trades.

    Exchange trade time decides which window a print belongs to; a window is
    finalised ``grace`` seconds (local clock) after its boundary so late prints
    with earlier exchange timestamps are still counted. The settlement mark is
    the last trade with exch_ts < T (the 15m candle close).
    """

    #: seconds averaged by the 'avg60' rule
    AVG_S = 60

    def __init__(self, rule: str, tie_up: bool, grace_s: float, keep: int = 8) -> None:
        self.rule = rule
        self.tie_up = tie_up
        self.grace_ns = int(grace_s * NS_PER_S)
        self.keep = keep
        # 'avg60': one price per epoch second m = last trade with exch_ts < m s
        # (previous-tick sampling, like the 1 Hz index prints Kalshi averages)
        self.samples: Dict[int, float] = {}
        self.last_px = NAN
        self.filled_to: Optional[int] = None  # highest second sampled
        # wid -> [open_exch_ts, open_px, close_exch_ts, close_px]
        self.w: Dict[int, List[float]] = {}
        self.closes: Dict[int, float] = {}
        self.finalized: Dict[int, bool] = {}
        # the exchange's published strike (Kalshi floor_strike): used as K when known
        self.official: Dict[int, float] = {}
        self.out: Deque[dict] = deque(maxlen=10000)

    def _fill_to(self, m_hi: int) -> None:
        if self.last_px != self.last_px:
            self.filled_to = m_hi
            return
        lo = m_hi - 2 * self.AVG_S if self.filled_to is None else max(self.filled_to, m_hi - 2400)
        for m in range(lo + 1, m_hi + 1):
            self.samples[m] = self.last_px
        self.filled_to = max(self.filled_to or m_hi, m_hi)
        if len(self.samples) > 2600:
            for k in sorted(self.samples)[: len(self.samples) - 2400]:
                del self.samples[k]

    def avg(self, end_s: int) -> Tuple[float, int]:
        """(mean of the samples for seconds end_s-59 .. end_s, how many exist)."""
        v = [self.samples[m] for m in range(end_s - self.AVG_S + 1, end_s + 1) if m in self.samples]
        return (sum(v) / len(v) if v else NAN), len(v)

    def on_trade(self, exch_ts: int, px: float) -> None:
        if self.rule == "avg60":
            m_hi = exch_ts // NS_PER_S  # seconds m with m*1e9 <= exch_ts are final
            if self.filled_to is None or m_hi > self.filled_to:
                self._fill_to(m_hi)
            self.last_px = px
        wid = window_id(exch_ts)
        if self.finalized.get(wid):
            return  # too late to count; recorded as is for audit
        rec = self.w.get(wid)
        if rec is None:
            self.w[wid] = [exch_ts, px, exch_ts, px]
            if len(self.w) > self.keep:
                for k in sorted(self.w)[: len(self.w) - self.keep]:
                    self.w.pop(k, None)
            return
        if exch_ts < rec[0]:
            rec[0], rec[1] = exch_ts, px
        if exch_ts >= rec[2]:
            rec[2], rec[3] = exch_ts, px

    def set_official(self, wid: int, k: float) -> None:
        self.official[wid] = k
        if len(self.official) > 4 * self.keep:
            for w in sorted(self.official)[: len(self.official) - 4 * self.keep]:
                del self.official[w]

    def strike(self, wid: int) -> float:
        k = self.official.get(wid)
        return k if k is not None else self.own_strike(wid)

    def own_strike(self, wid: int) -> float:
        """K from our own prices under the contract rule (ignores the official one)."""
        if self.rule == "avg60":
            a, n = self.avg(window_start_ns(wid) // NS_PER_S)
            return a if n == self.AVG_S else NAN
        if self.rule == "open" or self.rule.startswith("round"):
            rec = self.w.get(wid)
            if rec is None:
                return NAN
            k = rec[1]
            if self.rule.startswith("round"):
                step = float(self.rule.split(":")[1])
                k = round(k / step) * step
            return k
        if self.rule == "prev_close":
            c = self.closes.get(wid - 1)
            if c is None:
                rec = self.w.get(wid - 1)
                return rec[3] if rec is not None else NAN
            return c
        raise ValueError(self.rule)

    def on_time(self, now: int) -> None:
        if self.rule == "avg60" and self.filled_to is not None:
            # no trade for a while: the price as of each past second is still
            # the last trade (after a grace for late prints)
            m_hi = (now - self.grace_ns) // NS_PER_S
            if m_hi > self.filled_to:
                self._fill_to(m_hi)
        for wid in sorted(self.w):
            if self.finalized.get(wid):
                continue
            if window_end_ns(wid) + self.grace_ns > now:
                break
            rec = self.w[wid]
            k = self.strike(wid)
            if self.rule == "avg60":
                s_t, n = self.avg(window_end_ns(wid) // NS_PER_S)
                if n < self.AVG_S:
                    s_t = NAN
            else:
                s_t = rec[3]
            self.closes[wid] = s_t
            self.finalized[wid] = True
            y = int(s_t >= k) if self.tie_up else int(s_t > k)
            if k == k and s_t == s_t:
                self.out.append({"window_id": wid, "K_settle": k, "S_T": s_t, "y": y, "finalized_ts": now,
                                 "K_own": self.own_strike(wid), "k_official": int(wid in self.official)})
        for d in (self.closes, self.finalized):
            if len(d) > 4 * self.keep:
                for k in sorted(d)[: len(d) - 4 * self.keep]:
                    d.pop(k, None)

    def drain(self) -> List[dict]:
        res = list(self.out)
        self.out.clear()
        return res


# --------------------------------------------------------------------------
# Market state
# --------------------------------------------------------------------------


class MarketState:
    """All venues + cross-venue, volatility, carry and settlement state."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.venues: Dict[str, VenueState] = {k: VenueState(v, cfg) for k, v in cfg.venues.items()}
        self.settle = self.venues[cfg.settlement_venue]
        self.lead = self.venues[cfg.lead_venue]
        self.rv = RealizedVariance(cfg.rv_sample_s, cfg.rv_windows_s)
        self.rv_grid = GridSampler(cfg.rv_sample_s, max_fill=self.rv.r.cap)
        cap_ll = max(cfg.leadlag_horizons_s) + 2
        self.ll_grid = {k: GridSampler(1.0, max_fill=cap_ll) for k in self.venues}
        self.ll_ret = {k: NumpyRing(cap_ll) for k in self.venues}
        self.basis_ew = EWMeanVar()
        self.basis_dec = decay(1.0, cfg.basis_half_life_s)
        self.vol_hist: Deque[float] = deque(maxlen=cfg.vol_hist_minutes)
        self.vol_sorted: List[float] = []
        self._vol_minute: Optional[int] = None
        self.mark = self.index = self.funding = NAN
        self.mark_ts = 0
        self.oi_hist: Deque[Tuple[int, float]] = deque(maxlen=720)
        self.iv_atm = self.rr25 = NAN
        self.iv_ts = 0
        self.strikes = StrikeTracker(cfg.strike_rule, cfg.tie_up, cfg.settlement_grace_s)
        self.last_ts = 0
        self.n_events = 0
        self.n_nonmono = 0
        self.data_loss = 0
        self._dispatch = {
            Trade: self._on_trade,
            BBO: self._on_bbo,
            BookSnapshot: self._on_book_snapshot,
            BookDelta: self._on_book_delta,
            MarkFunding: self._on_mark,
            OpenInterest: self._on_oi,
            ImpliedVol: self._on_iv,
            OfficialStrike: self._on_official_strike,
            Control: self._on_control,
        }

    # ---- ingestion -----------------------------------------------------
    def on_event(self, ev) -> None:
        v = getattr(ev, "venue", None)
        if v is not None and v not in self.venues and not isinstance(ev, (ImpliedVol, OfficialStrike)):
            return  # e.g. perp events with a spot-only config (same live and replay)
        ts = ev.ts
        if ts < self.last_ts:
            self.n_nonmono += 1
        else:
            self.last_ts = ts
        self.n_events += 1
        self._dispatch[type(ev)](ev)

    def _after_venue(self, name: str, ts: int) -> None:
        v = self.venues[name]
        m = v.mid
        if not (m > 0):
            return
        lm = math.log(m)
        r, n_empty = self.ll_grid[name].update(ts, lm)
        if r is not None:
            ring = self.ll_ret[name]
            ring.push(r)
            ring.push_zeros(n_empty)
            if name == self.cfg.settlement_venue:
                b = self.basis_bps()
                if b == b:
                    self.basis_ew.update(b, self.basis_dec)
        if name == self.cfg.settlement_venue:
            r, n_empty = self.rv_grid.update(ts, lm)
            if r is not None:
                self.rv.push(r)
                self.rv.push_zeros(n_empty)
            minute = ts // (60 * NS_PER_S)
            if self._vol_minute is None:
                self._vol_minute = minute
            elif minute > self._vol_minute:
                self._vol_minute = minute
                rv15 = self.rv.stats(1)[0]
                if rv15 == rv15 and self.rv.n_total >= self.cfg.warmup_min_rv_returns:
                    if len(self.vol_hist) == self.vol_hist.maxlen:
                        old = self.vol_hist[0]
                        del self.vol_sorted[bisect.bisect_left(self.vol_sorted, old)]
                    self.vol_hist.append(rv15)
                    bisect.insort(self.vol_sorted, rv15)

    def _on_trade(self, ev: Trade) -> None:
        self.venues[ev.venue].on_trade(ev)
        if ev.venue == self.cfg.settlement_venue:
            self.strikes.on_trade(ev.exch_ts, ev.price)
        self._after_venue(ev.venue, ev.ts)

    def _on_bbo(self, ev: BBO) -> None:
        self.venues[ev.venue].on_bbo(ev)
        self._after_venue(ev.venue, ev.ts)

    def _on_book_snapshot(self, ev: BookSnapshot) -> None:
        self.venues[ev.venue].on_book_snapshot(ev)
        self._after_venue(ev.venue, ev.ts)

    def _on_book_delta(self, ev: BookDelta) -> None:
        self.venues[ev.venue].on_book_delta(ev)
        self._after_venue(ev.venue, ev.ts)

    def _on_mark(self, ev: MarkFunding) -> None:
        self.venues[ev.venue]._touch(ev.ts, ev.exch_ts)
        self.mark, self.index, self.funding, self.mark_ts = ev.mark, ev.index, ev.funding_rate, ev.ts

    def _on_oi(self, ev: OpenInterest) -> None:
        self.oi_hist.append((ev.ts, ev.oi))

    def _on_official_strike(self, ev: OfficialStrike) -> None:
        if ev.strike > 0 and ev.strike == ev.strike:
            self.strikes.set_official(ev.window_id, ev.strike)

    def _on_iv(self, ev: ImpliedVol) -> None:
        self.iv_atm, self.rr25, self.iv_ts = ev.atm_iv, ev.rr25, ev.ts

    def _on_control(self, ev: Control) -> None:
        if ev.kind in ("data_loss", "disconnect"):
            self.data_loss += 1
            v = self.venues.get(ev.venue)
            if v is not None:
                v.invalidate_book()

    # ---- helpers -------------------------------------------------------
    def basis_bps(self) -> float:
        if self.lead is self.settle:
            return NAN
        s, f = self.settle.mid, self.lead.mid
        if s > 0 and f > 0:
            return (f / s - 1.0) * 1e4
        return NAN

    def needs_snapshot(self) -> List[str]:
        return [k for k, v in self.venues.items() if v.needs_snapshot]

    def on_time(self, now: int) -> None:
        """Clock tick: finalise settled windows (does not affect features)."""
        self.strikes.on_time(now)

    # ---- snapshot ------------------------------------------------------
    def snapshot(self, now: int) -> Dict[str, float]:
        """Feature snapshot as of ``now`` (pure w.r.t. features)."""
        cfg = self.cfg
        out: Dict[str, float] = {}
        wid = window_id(now)
        out["ts"] = now
        out["window_id"] = wid
        out["tau_s"] = (window_end_ns(wid) - now) / NS_PER_S
        out["elapsed_s"] = (now - window_start_ns(wid)) / NS_PER_S
        K = self.strikes.strike(wid)
        S = self.settle.mid
        out["K"] = K
        out["k_official"] = 1.0 if wid in self.strikes.official else 0.0
        out["S"] = S
        out["last_trade"] = self.settle.last_trade_px
        out["logm"] = math.log(S / K) if S > 0 and K > 0 else NAN
        out["tau_eff_s"] = NAN
        if self.strikes.rule == "avg60":
            # settlement = mean of the 60 one-second prices before T. Expected
            # value: known samples + today's price for the rest; variance
            # horizon of that mean (Brownian): tau - A + A/3 before the last
            # minute; inside it, ((A-n)/A)^2 * (A-n)/3 for n known samples.
            A = StrikeTracker.AVG_S
            tau = out["tau_s"]
            nk = 0
            if tau > A:
                out["tau_eff_s"] = tau - A + A / 3.0
            else:
                pk, nk = self.strikes.avg(window_end_ns(wid) // NS_PER_S)
                r = A - nk
                out["tau_eff_s"] = (r / A) ** 2 * r / 3.0
                if nk and S > 0 and K > 0:
                    e = (nk * pk + r * S) / A
                    out["logm"] = math.log(e / K)
            out["settle_known_frac"] = 0.0 if tau > A else nk / A
        if self.settle.tob_valid:
            out["half_spread_log"] = 0.5 * math.log(self.settle.ask / self.settle.bid)
        else:
            out["half_spread_log"] = NAN

        for v in self.venues.values():
            v.features(now, out)

        # volatility block (settlement venue)
        for j, w in enumerate(cfg.rv_windows_s):
            rv, bpv, medrv, n = self.rv.stats(j)
            out[f"rv_{int(w)}"] = rv
            out[f"bpv_{int(w)}"] = bpv
            out[f"medrv_{int(w)}"] = medrv
        rv15, bpv15 = out["rv_900"], out["bpv_900"]
        out["jump_share_900"] = max(rv15 - bpv15, 0.0) / rv15 if rv15 > 0 else NAN
        out["rskew_3600"] = self.rv.realized_skew(len(cfg.rv_windows_s) - 1)
        out["n_rv"] = float(self.rv.n_total)
        if len(self.vol_sorted) >= 30 and rv15 == rv15:
            out["vol_pct"] = bisect.bisect_right(self.vol_sorted, rv15) / len(self.vol_sorted)
        else:
            out["vol_pct"] = NAN

        # cross-venue: basis, lead-lag, carry, OI
        b = self.basis_bps()
        out["basis_bps"] = b
        out["basis_z"] = self.basis_ew.zscore(b) if self.basis_ew.n > 60 and b == b else NAN
        rl, rs = self.ll_ret[cfg.lead_venue], self.ll_ret[cfg.settlement_venue]
        for h in cfg.leadlag_horizons_s:
            a, c = rl.last(h), rs.last(h)
            if len(a) == h and len(c) == h and self.lead is not self.settle:
                out[f"leadlag_{h}"] = float(a.sum() - c.sum()) * 1e4
            else:
                out[f"leadlag_{h}"] = NAN
        out["funding_bps"] = self.funding * 1e4 if self.funding == self.funding else NAN
        if self.mark > 0 and self.index > 0:
            out["premium_bps"] = (self.mark / self.index - 1.0) * 1e4
        else:
            out["premium_bps"] = NAN
        out["oi_delta_5m"] = self._oi_delta(now, 300)
        fresh_iv = self.iv_ts > 0 and (now - self.iv_ts) <= cfg.iv_max_age_s * NS_PER_S
        out["iv_atm"] = self.iv_atm if fresh_iv else NAN
        out["rr25"] = self.rr25 if fresh_iv else NAN

        # health / warm-up (meta, not model features)
        st_age = (now - self.settle.tob_ts) / 1e9 if self.settle.tob_ts else 1e9
        ld_age = (now - self.lead.tob_ts) / 1e9 if self.lead.tob_ts else 1e9
        out["settle_book_age_s"] = st_age
        out["lead_book_age_s"] = ld_age
        out["book_ok"] = float(self.settle.book_ok or self.settle.cfg.depth_mode is None)
        out["is_warmed_up"] = float(
            self.rv.n_total >= cfg.warmup_min_rv_returns
            and self.settle.tob_valid
            and self.lead.tob_valid
            and out["book_ok"] > 0
            and K == K
            and st_age < cfg.stale_book_s
            and ld_age < cfg.stale_book_s
        )
        return out

    def _oi_delta(self, now: int, lookback_s: int) -> float:
        if len(self.oi_hist) < 2:
            return NAN
        last_ts, last = self.oi_hist[-1]
        target = now - lookback_s * NS_PER_S
        ref = None
        for ts, v in self.oi_hist:
            if ts <= target:
                ref = v
            else:
                break
        if ref is None or ref <= 0 or last_ts > now:
            return NAN
        return (last / ref - 1.0) * 100.0

    def health(self, now: int) -> Dict[str, float]:
        h: Dict[str, float] = {}
        for k, v in self.venues.items():
            h[f"{k}_age_ms"] = (now - v.last_msg_ts) / 1e6 if v.last_msg_ts else float("inf")
            h[f"{k}_skew_ms"] = v.skew.mean if v.skew.n else NAN
            h[f"{k}_msgs"] = v.n_msgs
            h[f"{k}_book_ok"] = float(v.book_ok)
            if v.sync is not None:
                h[f"{k}_gaps"] = v.sync.gaps
                h[f"{k}_resyncs"] = v.sync.resyncs
        h["nonmono"] = self.n_nonmono
        h["data_loss"] = self.data_loss
        return h


class SnapshotScheduler:
    """Fixed snapshot grid at epoch multiples of ``cadence_s``.

    Call ``due(ts)`` *before* applying an event with arrival time ``ts``; it
    yields every grid time t <= ts not yet taken. Snapshots therefore contain
    exactly the events with arrival time < t (strict backward as-of semantics),
    in replay and in live alike.
    """

    def __init__(self, cadence_s: float) -> None:
        self.step = int(round(cadence_s * NS_PER_S))
        self.next: Optional[int] = None

    def due(self, ts: int) -> List[int]:
        if self.next is None:
            self.next = (ts // self.step + 1) * self.step
            return []
        out = []
        while self.next <= ts:
            out.append(self.next)
            self.next += self.step
        return out
