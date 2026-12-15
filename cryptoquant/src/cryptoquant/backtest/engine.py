"""Long-only spot trade simulator for bar data (docs/BACKTEST_PROTOCOL.md section 3).

Timing: a signal on the close of bar ``s`` is filled at the OPEN of bar ``s + 1``.
Nothing at or after bar ``s + 1`` influences whether the trade is taken.

Costs come from :mod:`cryptoquant.microstructure.costs`: half spread, impact and latency
move the fill price, the fee is charged on the fill notional, and each component is
applied once per fill. A resting take-profit limit pays the fee only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cryptoquant.config import CostConfig, ExitRulesConfig
from cryptoquant.microstructure.costs import (
    CostComponent,
    SideCost,
    modelled_side_cost,
    stressed,
)

DAY_MS = 86_400_000


# --------------------------------------------------------------------------- costs


@dataclass(frozen=True)
class FillCosts:
    """Per-fill costs for the three ways an order is filled in the simulator."""

    market_buy: SideCost
    market_sell: SideCost
    limit_sell: SideCost
    fee_multiplier: float = 1.0
    slippage_multiplier: float = 1.0

    @classmethod
    def from_config(
        cls, cfg: CostConfig, fee_multiplier: float = 1.0, slippage_multiplier: float = 1.0
    ) -> FillCosts:
        buy = stressed(modelled_side_cost("buy", cfg), fee_multiplier, slippage_multiplier)
        sell = stressed(modelled_side_cost("sell", cfg), fee_multiplier, slippage_multiplier)
        # A resting limit is filled at its own price: no spread crossed, no impact, no
        # latency slippage. Only the (maker) fee applies.
        limit = SideCost(
            "sell",
            (
                CostComponent("fee", cfg.maker_fee_bps * fee_multiplier, "assumed"),
                CostComponent("half_spread", 0.0, "modelled"),
                CostComponent("impact", 0.0, "modelled"),
                CostComponent("latency", 0.0, "assumed"),
            ),
        )
        return cls(buy, sell, limit, fee_multiplier, slippage_multiplier)

    @staticmethod
    def price_bps(cost: SideCost) -> float:
        """Everything except the fee: moves the fill price away from the reference."""
        return cost.total_bps - cost.component("fee").bps

    @staticmethod
    def fee_bps(cost: SideCost) -> float:
        return cost.component("fee").bps


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class MarketArrays:
    time_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray
    bb_mid: np.ndarray
    regime: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> MarketArrays:
        f = frame.reset_index(drop=True)
        t = f["open_time_ms"].to_numpy(dtype=np.int64)
        if len(t) > 1 and not (np.diff(t) > 0).all():
            raise ValueError("frame must be strictly increasing in open_time_ms")
        return cls(
            time_ms=t,
            open=f["open"].to_numpy(dtype=float),
            high=f["high"].to_numpy(dtype=float),
            low=f["low"].to_numpy(dtype=float),
            close=f["close"].to_numpy(dtype=float),
            atr=f["atr"].to_numpy(dtype=float),
            bb_mid=f["bb_mid"].to_numpy(dtype=float),
            regime=f["regime"].astype(str).to_numpy() if "regime" in f else np.full(len(f), ""),
        )

    def __len__(self) -> int:
        return len(self.time_ms)

    def index_range(self, start_ms: int, end_ms: int) -> tuple[int, int]:
        """Bar indices [i0, i1) whose open time lies in [start_ms, end_ms)."""
        i0 = int(np.searchsorted(self.time_ms, start_ms, side="left"))
        i1 = int(np.searchsorted(self.time_ms, end_ms, side="left"))
        return i0, i1


@dataclass(frozen=True)
class Sizing:
    """Risk-based sizing for portfolio results (protocol section 3)."""

    initial_equity: float
    risk_per_trade_pct: float
    max_exposure_pct: float
    qty_step: float
    min_notional: float


# --------------------------------------------------------------------------- output

TRADE_COLUMNS = (
    "signal_idx",
    "entry_idx",
    "exit_idx",
    "entry_time_ms",
    "exit_time_ms",
    "entry_ref",
    "entry_fill",
    "exit_ref",
    "exit_fill",
    "stop",
    "take_profit",
    "reason",
    "ambiguous",
    "bars_held",
    "gross_ret",
    "net_ret",
    "cost_bps",
    "regime",
    "qty",
    "notional",
    "pnl",
)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series  # marked at each bar close, indexed by bar open time ms
    start_ms: int
    end_ms: int
    initial_equity: float = 1.0
    skipped_min_notional: int = 0
    skipped_bad_atr: int = 0
    costs: FillCosts | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def daily_equity(self) -> pd.Series:
        """Equity at the last bar of each UTC day, indexed by day start ms."""
        if self.equity.empty:
            return self.equity
        day = (self.equity.index.to_numpy() // DAY_MS) * DAY_MS
        return self.equity.groupby(day).last()


def _floor_qty(notional: float, price: float, step: float) -> float:
    return math.floor(notional / price / step + 1e-9) * step


def _first(mask: np.ndarray) -> int:
    """Index of the first True, or -1."""
    if mask.size == 0:
        return -1
    k = int(np.argmax(mask))
    return k if mask[k] else -1


@dataclass(frozen=True)
class _Rates:
    """Per-fill cost rates as fractions: price moves (spread+impact+latency) and fees."""

    buy_px: float
    buy_fee: float
    sell_px: float
    sell_fee: float
    lim_px: float
    lim_fee: float

    @classmethod
    def of(cls, c: FillCosts) -> _Rates:
        p, f = FillCosts.price_bps, FillCosts.fee_bps
        return cls(
            p(c.market_buy) / 1e4,
            f(c.market_buy) / 1e4,
            p(c.market_sell) / 1e4,
            f(c.market_sell) / 1e4,
            p(c.limit_sell) / 1e4,
            f(c.limit_sell) / 1e4,
        )


@dataclass(frozen=True)
class _Exit:
    reason: str
    ref: float  # price before costs
    px: float  # price-moving cost rate of the exit fill
    fee: float
    idx: int  # bar of the exit
    mark_end: int  # first bar whose close is marked flat
    held: int  # bars during which the position was open
    next_free: int  # first bar whose close signal may open the next trade
    ambiguous: bool = False


def _find_exit(
    m: MarketArrays,
    e: int,
    i1: int,
    *,
    stop: float,
    tp: float,
    rules: ExitRulesConfig,
    r: _Rates,
) -> _Exit:
    """First exit of a position entered at the open of bar ``e`` (protocol section 3)."""
    last = min(e + rules.max_hold_bars - 1, i1 - 1)
    op = m.open[e : last + 1]
    stop_hit = m.low[e : last + 1] <= stop
    tp_hit = m.high[e : last + 1] > tp  # touching a resting limit is not a fill
    j_bar = _first(stop_hit | tp_hit)
    j_tgt = -1
    if rules.target == "bb_mid":
        j_tgt = _first(m.close[e : last + 1] >= m.bb_mid[e : last + 1])
    if j_bar >= 0 and (j_tgt < 0 or j_bar <= j_tgt):
        x = e + j_bar  # exits during bar x; a close signal on bar x may re-enter
        if op[j_bar] <= stop:
            return _Exit("stop_gap", op[j_bar], r.sell_px, r.sell_fee, x, x, x - e + 1, x)
        if op[j_bar] > tp:
            return _Exit("take_profit", tp, r.lim_px, r.lim_fee, x, x, x - e + 1, x)
        if stop_hit[j_bar]:  # stop assumed first when both are inside the bar
            amb = bool(tp_hit[j_bar])
            return _Exit("stop", stop, r.sell_px, r.sell_fee, x, x, x - e + 1, x, amb)
        return _Exit("take_profit", tp, r.lim_px, r.lim_fee, x, x, x - e + 1, x)
    x, reason = (e + j_tgt + 1, "target") if j_tgt >= 0 else (last + 1, "time")
    if x < i1:
        return _Exit(reason, m.open[x], r.sell_px, r.sell_fee, x, x, x - e, x)
    # The period ends first: sold at the last bar's close.
    return _Exit("period_end", m.close[i1 - 1], r.sell_px, r.sell_fee, i1 - 1, i1 - 1, i1 - e, x)


def _quantity(
    sizing: Sizing | None,
    cash: float,
    *,
    entry_ref: float,
    stop: float,
    entry_fill: float,
    buy_fee: float,
) -> float:
    if sizing is None:
        return 1.0
    stop_pct = (entry_ref - stop) / entry_ref
    by_risk = cash * sizing.risk_per_trade_pct / 100.0 / stop_pct
    by_exposure = cash * sizing.max_exposure_pct / 100.0 / (1 + buy_fee)
    return _floor_qty(min(by_risk, by_exposure), entry_fill, sizing.qty_step)


def simulate(
    m: MarketArrays,
    entries: np.ndarray,
    rules: ExitRulesConfig,
    costs: FillCosts,
    *,
    start_ms: int,
    end_ms: int,
    sizing: Sizing | None = None,
) -> BacktestResult:
    """Simulate a long-only strategy within [start_ms, end_ms).

    ``entries[s]`` True = signal on the close of bar ``s``. Signals are only taken while
    flat; a position is closed at the latest at the period's last bar close. Without
    ``sizing`` every trade is one unit and no portfolio curve is produced.
    """
    if len(entries) != len(m):
        raise ValueError("entries and market arrays differ in length")
    i0, i1 = m.index_range(start_ms, end_ms)
    r = _Rates.of(costs)
    rows: list[tuple[object, ...]] = []
    skipped_notional = 0
    skipped_atr = 0
    cash = sizing.initial_equity if sizing else 1.0
    spans: list[tuple[int, int, float, float, float]] = []
    next_free = i0
    for sig in np.flatnonzero(entries[i0:i1]) + i0:
        s = int(sig)
        if s < next_free:
            continue
        e = s + 1
        if e >= i1:
            break
        atr = m.atr[s]
        entry_ref = m.open[e]
        stop = entry_ref - rules.stop_atr * atr if np.isfinite(atr) and atr > 0 else -1.0
        if stop <= 0:
            skipped_atr += 1
            continue
        tp = entry_ref + rules.reward_risk * (entry_ref - stop) if rules.reward_risk else math.inf
        entry_fill = entry_ref * (1 + r.buy_px)
        qty = _quantity(
            sizing, cash, entry_ref=entry_ref, stop=stop, entry_fill=entry_fill, buy_fee=r.buy_fee
        )
        if sizing and qty * entry_fill < sizing.min_notional:
            skipped_notional += 1  # never sized up to the exchange minimum
            next_free = s + 1
            continue
        x = _find_exit(m, e, i1, stop=stop, tp=tp, rules=rules, r=r)
        next_free = x.next_free
        exit_fill = x.ref * (1 - x.px)
        gross = x.ref / entry_ref - 1.0
        net = exit_fill * (1 - x.fee) / (entry_fill * (1 + r.buy_fee)) - 1.0
        cost_in = qty * entry_fill * (1 + r.buy_fee)
        pnl = qty * exit_fill * (1 - x.fee) - cost_in
        spans.append((e, x.mark_end, qty, cash - cost_in, cash + pnl if sizing else cash))
        if sizing:
            cash += pnl
        rows.append(
            (
                s,
                e,
                x.idx,
                int(m.time_ms[e]),
                int(m.time_ms[x.idx]),
                entry_ref,
                entry_fill,
                x.ref,
                exit_fill,
                stop,
                tp if math.isfinite(tp) else np.nan,
                x.reason,
                x.ambiguous,
                x.held,
                gross,
                net,
                (gross - net) * 1e4,
                m.regime[s],
                qty,
                qty * entry_fill,
                pnl,
            )
        )
    initial = sizing.initial_equity if sizing else 1.0
    return BacktestResult(
        trades=pd.DataFrame(rows, columns=list(TRADE_COLUMNS)),
        equity=_equity_curve(m, (i0, i1), spans, initial=initial, sized=sizing is not None),
        start_ms=start_ms,
        end_ms=end_ms,
        initial_equity=initial,
        skipped_min_notional=skipped_notional,
        skipped_bad_atr=skipped_atr,
        costs=costs,
    )


def _equity_curve(
    m: MarketArrays,
    bounds: tuple[int, int],
    spans: Sequence[tuple[int, int, float, float, float]],
    *,
    initial: float,
    sized: bool,
) -> pd.Series:
    """Cash plus position marked at each bar close (no exit cost in the mark)."""
    i0, i1 = bounds
    eq = np.empty(i1 - i0, dtype=float)
    if not sized:
        eq[:] = np.nan  # trade-only run: no portfolio
        return pd.Series(eq, index=m.time_ms[i0:i1])
    level = initial
    cursor = i0
    for entry, mark_end, qty, cash_during, cash_after in spans:
        eq[cursor - i0 : entry - i0] = level
        eq[entry - i0 : mark_end - i0] = cash_during + qty * m.close[entry:mark_end]
        level = cash_after
        cursor = mark_end
    eq[cursor - i0 :] = level
    return pd.Series(eq, index=m.time_ms[i0:i1])


def simulate_state(
    m: MarketArrays,
    state: np.ndarray,
    costs: FillCosts,
    *,
    start_ms: int,
    end_ms: int,
    sizing: Sizing,
) -> BacktestResult:
    """Benchmarks defined by a state: long while ``state`` (known at bar close) is True.

    Enter at the next open after the state turns True, exit at the next open after it
    turns False, market orders both ways, all available equity, no stop.
    """
    i0, i1 = m.index_range(start_ms, end_ms)
    buy_px = FillCosts.price_bps(costs.market_buy) / 1e4
    buy_fee = FillCosts.fee_bps(costs.market_buy) / 1e4
    sell_px = FillCosts.price_bps(costs.market_sell) / 1e4
    sell_fee = FillCosts.fee_bps(costs.market_sell) / 1e4
    st = np.asarray(state[i0:i1], dtype=bool)
    cash = sizing.initial_equity
    rows: list[tuple[object, ...]] = []
    spans: list[tuple[int, int, float, float, float]] = []
    k = 0
    n = i1 - i0
    while k < n:
        if not st[k]:
            k += 1
            continue
        e = i0 + k + 1
        if e >= i1:
            break
        off = _first(~st[k + 1 :])
        if off < 0:
            x, reason = i1, "period_end"
        else:
            x, reason = i0 + k + 1 + off + 1, "state_off"
        entry_ref = m.open[e]
        entry_fill = entry_ref * (1 + buy_px)
        qty = _floor_qty(cash / (1 + buy_fee), entry_fill, sizing.qty_step)
        if qty * entry_fill < sizing.min_notional:
            k = x - i0
            continue
        if x < i1:
            exit_ref, exit_idx, mark_end, held = m.open[x], x, x, x - e
        else:
            reason, exit_ref, exit_idx, mark_end = "period_end", m.close[i1 - 1], i1 - 1, i1 - 1
            held = i1 - e
        exit_fill = exit_ref * (1 - sell_px)
        cost_in = qty * entry_fill * (1 + buy_fee)
        proceeds = qty * exit_fill * (1 - sell_fee)
        gross = exit_ref / entry_ref - 1
        net = exit_fill * (1 - sell_fee) / (entry_fill * (1 + buy_fee)) - 1
        spans.append((e, mark_end, qty, cash - cost_in, cash - cost_in + proceeds))
        rows.append(
            (
                e - 1,
                e,
                exit_idx,
                int(m.time_ms[e]),
                int(m.time_ms[exit_idx]),
                entry_ref,
                entry_fill,
                exit_ref,
                exit_fill,
                np.nan,
                np.nan,
                reason,
                False,
                held,
                gross,
                net,
                (gross - net) * 1e4,
                m.regime[e - 1],
                qty,
                qty * entry_fill,
                proceeds - cost_in,
            )
        )
        cash = cash - cost_in + proceeds
        k = x - i0  # the state was False at x-1: resume scanning from the exit bar
    trades = pd.DataFrame(rows, columns=list(TRADE_COLUMNS))
    equity = _equity_curve(m, (i0, i1), spans, initial=sizing.initial_equity, sized=True)
    return BacktestResult(
        trades=trades,
        equity=equity,
        start_ms=start_ms,
        end_ms=end_ms,
        initial_equity=sizing.initial_equity,
        costs=costs,
    )
