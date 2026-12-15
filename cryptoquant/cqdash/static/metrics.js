// Client-side metrics for a DATE-FILTERED view. Same definitions as
// cqdash/analytics.py (trade_metrics, equity drawdown); tests/test_cqdash.py runs this
// module under node and compares it with the Python results. With no date filter the
// UI shows the server's numbers directly.

const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => (a.length ? sum(a) / a.length : null);

export function tradeMetrics(trades) {
  const closed = trades.filter((t) => t.status === "closed").sort((a, b) => a.exit_time_ms - b.exit_time_ms);
  const open = trades.length - closed.length;
  const net = closed.map((t) => t.net_pnl);
  const rets = closed.map((t) => t.return_pct);
  const wins = net.filter((x) => x > 0);
  const losses = net.filter((x) => x < 0);
  const n = closed.length;
  let sw = 0, sl = 0, cw = 0, cl = 0, w = 0;
  const cum = [];
  net.forEach((x, i) => {
    if (x > 0) { cw += 1; cl = 0; w += 1; } else if (x < 0) { cl += 1; cw = 0; } else { cw = 0; cl = 0; }
    sw = Math.max(sw, cw); sl = Math.max(sl, cl);
    cum.push([closed[i].exit_time_ms, (w / (i + 1)) * 100]);
  });
  const avgWin = mean(wins), avgLoss = mean(losses);
  let pf = null, pfNote = null;
  if (!n) pfNote = "no closed trades";
  else if (!losses.length) pfNote = "undefined: no losing trades";
  else pf = sum(wins) / -sum(losses);
  return {
    trades: trades.length, open, closed: n, wins: wins.length, losses: losses.length,
    breakeven: n - wins.length - losses.length,
    win_rate_pct: n ? (wins.length / n) * 100 : null,
    gross_pnl: n ? sum(closed.map((t) => t.gross_pnl)) : null,
    net_pnl: n ? sum(net) : null,
    fees: n ? sum(closed.map((t) => t.fees)) : null,
    profit_factor: pf, profit_factor_note: pfNote,
    avg_return_pct: mean(rets), expectancy_quote: mean(net),
    avg_win: avgWin, avg_loss: avgLoss,
    avg_win_pct: mean(rets.filter((r) => r > 0)), avg_loss_pct: mean(rets.filter((r) => r < 0)),
    payoff_ratio: avgWin !== null && avgLoss ? avgWin / -avgLoss : null,
    largest_win: wins.length ? Math.max(...wins) : null,
    largest_loss: losses.length ? Math.min(...losses) : null,
    max_consecutive_wins: sw, max_consecutive_losses: sl,
    current_streak: cw ? { kind: "win", length: cw } : cl ? { kind: "loss", length: cl } : null,
    cumulative_win_rate: cum, returns_pct: rets,
  };
}

// Drawdown of a (possibly clipped) equity curve, relative to the running peak inside the
// view; `initial` seeds the peak only when the view starts at the window start.
export function drawdown(points, initial) {
  if (!points.length) return { max_drawdown_pct: null, current_drawdown_pct: null, drawdown: [] };
  let peak = initial ?? points[0][1];
  let worst = 0;
  const dd = points.map(([t, v]) => {
    peak = Math.max(peak, v);
    const d = (v / peak - 1) * 100;
    worst = Math.min(worst, d);
    return [t, d];
  });
  return { max_drawdown_pct: worst, current_drawdown_pct: dd[dd.length - 1][1], drawdown: dd };
}

export function clip(points, from, to) {
  return points.filter((p) => (from === null || p[0] >= from) && (to === null || p[0] <= to));
}
