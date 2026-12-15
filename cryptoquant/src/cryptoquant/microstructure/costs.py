"""Execution cost accounting with provenance, built to prevent double counting.

Every cost is a list of named components in basis points of traded notional,
measured from the mid price at decision time. Each component carries a ``basis``:

* ``observed``  derived from an order book we actually received (spread, impact),
* ``modelled``  an assumed value used where no book exists (backtests over history),
* ``assumed``   a configured value that is not measured at all (fee tier, latency).

Rules that keep the total honest:

1. The spread is counted once, as ``half_spread`` per side. Never add a full spread
   on top of a book walk: the walk already starts at the touch.
2. ``impact`` is beyond the touch only, so it never contains the spread.
3. ``latency`` is adverse movement between decision and fill. It is not part of the
   book walk (which is instantaneous) and not part of the fee.
4. Fees apply to every fill exactly once, entry and exit separately.
5. The observed and modelled paths produce the SAME component names, so a backtest and
   a paper trade report comparable totals.

Historical order books do not exist (see docs/LIQUIDITY.md). Costs for historical
trades must use :func:`modelled_side_cost`; :func:`observed_side_cost` needs a live book.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from cryptoquant.config import CostConfig
from cryptoquant.microstructure.impact import FillEstimate

Basis = Literal["observed", "modelled", "assumed"]
COMPONENTS = ("fee", "half_spread", "impact", "latency")


@dataclass(frozen=True, slots=True)
class CostComponent:
    name: str
    bps: float
    basis: Basis

    def __post_init__(self) -> None:
        if self.name not in COMPONENTS:
            raise ValueError(f"unknown cost component {self.name!r}")
        if self.bps < 0:
            raise ValueError(f"negative cost component {self.name}={self.bps}")


@dataclass(frozen=True, slots=True)
class SideCost:
    """Cost of one fill (entry or exit)."""

    side: Literal["buy", "sell"]
    components: tuple[CostComponent, ...]

    def __post_init__(self) -> None:
        names = [c.name for c in self.components]
        if sorted(names) != sorted(COMPONENTS):
            raise ValueError(f"each component exactly once, got {names}")

    @property
    def total_bps(self) -> float:
        return sum(c.bps for c in self.components)

    def component(self, name: str) -> CostComponent:
        return next(c for c in self.components if c.name == name)

    @property
    def fully_observed_market_cost(self) -> bool:
        """True when spread and impact both come from a real book."""
        return all(self.component(n).basis == "observed" for n in ("half_spread", "impact"))

    def as_dict(self) -> dict[str, object]:
        return {
            "side": self.side,
            "total_bps": round(self.total_bps, 6),
            "components": {
                c.name: {"bps": round(c.bps, 6), "basis": c.basis} for c in self.components
            },
        }


@dataclass(frozen=True, slots=True)
class RoundTripCost:
    entry: SideCost
    exit: SideCost
    notes: tuple[str, ...] = field(default=())

    @property
    def total_bps(self) -> float:
        return self.entry.total_bps + self.exit.total_bps

    def as_dict(self) -> dict[str, object]:
        return {
            "total_bps": round(self.total_bps, 6),
            "entry": self.entry.as_dict(),
            "exit": self.exit.as_dict(),
            "notes": list(self.notes),
        }


def _fee(cfg: CostConfig) -> CostComponent:
    # Liquidity role decided by the simulator; a marketable order pays taker.
    return CostComponent("fee", cfg.taker_fee_bps, "assumed")


def _latency(cfg: CostConfig) -> CostComponent:
    return CostComponent("latency", cfg.latency_slippage_bps, "assumed")


def observed_side_cost(fill: FillEstimate, cfg: CostConfig) -> SideCost:
    """Cost of a marketable fill priced on an observed book."""
    if not fill.complete or fill.impact_bps is None:
        raise ValueError("incomplete fill: the observed book cannot price this order")
    return SideCost(
        fill.side,
        (
            _fee(cfg),
            CostComponent("half_spread", fill.half_spread_bps, "observed"),
            # Rounding noise can make impact -1e-15; it is never a rebate.
            CostComponent("impact", max(fill.impact_bps, 0.0), "observed"),
            _latency(cfg),
        ),
    )


def modelled_side_cost(side: Literal["buy", "sell"], cfg: CostConfig) -> SideCost:
    """Cost where no book was observed (historical backtests)."""
    return SideCost(
        side,
        (
            _fee(cfg),
            CostComponent("half_spread", cfg.modelled_half_spread_bps, "modelled"),
            CostComponent("impact", cfg.modelled_impact_bps, "modelled"),
            _latency(cfg),
        ),
    )


def observed_round_trip(
    entry: FillEstimate, exit_now: FillEstimate, cfg: CostConfig
) -> RoundTripCost:
    """Entry priced on the current book; exit priced on the current opposite side.

    The exit happens later, on a book we have not seen. Using today's bid side is an
    estimate and is labelled as such in ``notes``.
    """
    return RoundTripCost(
        observed_side_cost(entry, cfg),
        observed_side_cost(exit_now, cfg),
        notes=("exit priced on the current book: an estimate of a future book",),
    )


def modelled_round_trip(cfg: CostConfig) -> RoundTripCost:
    return RoundTripCost(
        modelled_side_cost("buy", cfg),
        modelled_side_cost("sell", cfg),
        notes=("no order book observed: spread and impact are modelled",),
    )


def stressed(cost: SideCost, fee_mult: float, slippage_mult: float) -> SideCost:
    """Sensitivity: fees x ``fee_mult``; spread, impact and latency x ``slippage_mult``."""
    return SideCost(
        cost.side,
        tuple(
            CostComponent(c.name, c.bps * (fee_mult if c.name == "fee" else slippage_mult), c.basis)
            for c in cost.components
        ),
    )
