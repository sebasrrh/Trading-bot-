"""Paper-test report from what the live engine recorded.

    python -m btc15m.paper_report --live-dir live_out

Reads ``settlements.jsonl`` and ``paper_fills.jsonl`` and prints:
how often our outcome (Coinbase 60 s averages) matched Kalshi's official one,
how far our strike was from Kalshi's, the windows where they disagreed, and
per strategy the bets, win rate, P&L, and P&L on agreeing vs disagreeing
windows. Read only; changes nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import List


def _load(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _fin(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live-dir", default="live_out")
    a = ap.parse_args(argv)
    rows = _load(os.path.join(a.live_dir, "settlements.jsonl"))
    fills = _load(os.path.join(a.live_dir, "paper_fills.jsonl"))
    # only the current paper account (after the last --reset-paper)
    last_reset = max((i for i, f in enumerate(fills) if f.get("kind") == "reset"), default=-1)
    last_ta = max((i for i, f in enumerate(fills) if f.get("kind") == "reset_ta"), default=-1)
    last_inv = max((i for i, f in enumerate(fills) if f.get("kind") == "reset_inverse"), default=-1)
    fills = [f for i, f in enumerate(fills) if i > last_reset and (f.get("strategy") != "ta" or i > last_ta)
             and (not str(f.get("strategy", "")).endswith("_inv") or i > last_inv)]
    if not rows:
        print(f"no settlements in {a.live_dir}/settlements.jsonl yet")
        return 1

    off = [r for r in rows if r.get("y_official") is not None and _fin(r.get("y"))]
    agree = [r for r in off if int(r["y"]) == int(r["y_official"])]
    print(f"windows settled           : {len(rows)}  (with Kalshi's official result: {len(off)})")
    if off:
        print(f"our outcome = Kalshi's    : {len(agree)}/{len(off)} ({len(agree) / len(off):.0%})")

    own = lambda r: r.get("K_own", r.get("K_settle"))  # noqa: E731 - our own strike (before using Kalshi's)
    dk = [(own(r) / r["kalshi_strike"] - 1) * 1e4 for r in rows
          if _fin(own(r)) and _fin(r.get("kalshi_strike")) and r["kalshi_strike"] > 0]
    n_off_k = sum(1 for r in rows if r.get("k_official"))
    if n_off_k:
        print(f"windows priced on Kalshi's strike: {n_off_k}/{len(rows)}")
    if dk:
        dk_s = sorted(dk)
        med = dk_s[len(dk_s) // 2]
        print(f"our own strike - Kalshi's : median {med:+.2f} bps, mean |diff| {sum(abs(x) for x in dk) / len(dk):.2f} bps, "
              f"max |diff| {max(abs(x) for x in dk):.2f} bps  (n={len(dk)})")

    bad = [r for r in off if int(r["y"]) != int(r["y_official"])]
    if bad:
        print("\nwindows where we disagreed with Kalshi:")
        print(f"  {'ticker':<26} {'our K':>11} {'Kalshi K':>11} {'our S_T':>11} {'S_T vs K':>9}  ours  Kalshi")
        for r in bad:
            k, kk, st = own(r), r.get("kalshi_strike"), r.get("S_T")
            kd = r.get("K_settle")
            dist = (st / kd - 1) * 1e4 if _fin(st) and _fin(kd) else float("nan")
            print(f"  {str(r.get('kalshi_ticker') or r.get('window_id')):<26} {k or float('nan'):>11,.2f} "
                  f"{kk or float('nan'):>11,.2f} {st or float('nan'):>11,.2f} {dist:>+8.1f}b  "
                  f"{'YES' if r['y'] else 'NO':>4}  {'YES' if r['y_official'] else 'NO':>6}")

    settles = [f for f in fills if f.get("kind") == "settle"]
    agree_w = {r["window_id"] for r in agree}
    bad_w = {r["window_id"] for r in bad}
    print()
    inv = [k for k in ("model_inv", "formula_inv", "ta_inv") if any(f.get("strategy") == k for f in fills)]
    for strat in ("model", "formula", "ta", *inv):
        if strat.endswith("_inv") and strat == inv[0]:
            print("inverse experiment: each *_inv account bets the opposite side of that strategy's bets")
        s = [f for f in settles if f.get("strategy") == strat and _fin(f.get("pnl"))]
        if not s:
            if strat != "ta" or any(f.get("strategy") == "ta" for f in fills):
                print(f"{strat:<8}: no settled bets")
            continue
        won = sum(f["pnl"] > 0 for f in s)
        staked = sum(f["contracts"] * f["cost"] for f in s)
        pnl = sum(f["pnl"] for f in s)
        yes = sum(f["side"] == "buy_yes" for f in s)
        p_a = sum(f["pnl"] for f in s if f["window_id"] in agree_w)
        p_b = sum(f["pnl"] for f in s if f["window_id"] in bad_w)
        n_b = sum(f["window_id"] in bad_w for f in s)
        print(f"{strat:<8}: {len(s)} bets ({yes} YES / {len(s) - yes} NO), won {won} ({won / len(s):.0%}), "
              f"staked ${staked:,.2f}, P&L ${pnl:+,.2f} ({pnl / staked:+.1%} of stake)")
        print(f"          P&L on windows we agreed with Kalshi ${p_a:+,.2f}; on the {n_b} we disagreed ${p_b:+,.2f}")
        sec_w = {f["window_id"] for f in fills if f.get("kind") == "fill" and f.get("strategy") == strat and f.get("secure")}
        sb = [f for f in s if f["window_id"] in sec_w]
        if sb:
            sp = sum(f["pnl"] for f in sb)
            print(f"          secure-only bets (after the +$150 level): {len(sb)}, won {sum(f['pnl'] > 0 for f in sb)}, "
                  f"lost {sum(f['pnl'] <= 0 for f in sb)}, P&L ${sp:+,.2f}")
        avg_price = sum(f["cost"] for f in s) / len(s)
        print(f"          average price paid {avg_price * 100:.1f}c per contract (fees and slippage included)")
        # by how long before the close the bet was placed (tau from the fill record)
        tau = {(f["strategy"], f["window_id"]): f.get("tau_s") for f in fills if f.get("kind") == "fill"}
        buckets = ((600, 900, "10-15 min"), (480, 600, "8-10 min"), (300, 480, "5-8 min"), (0, 300, "0-5 min"))
        print("          by time left at entry:")
        for lo, hi, name in buckets:
            b = [f for f in s if _fin(tau.get((strat, f["window_id"]))) and lo <= tau[(strat, f["window_id"])] < hi]
            if b:
                bs = sum(f["contracts"] * f["cost"] for f in b)
                bp = sum(f["pnl"] for f in b)
                print(f"            {name:<10}: {len(b):>3} bets, won {sum(f['pnl'] > 0 for f in b):>3}, "
                      f"P&L ${bp:+9,.2f} ({bp / bs:+6.1%} of stake)")
    print("\nfew bets per bucket are mostly luck: about 100+ bets per bucket are needed before trusting a difference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
