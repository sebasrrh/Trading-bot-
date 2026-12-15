// CryptoQuant dashboard - page logic. Reads /api/v1/* (GET only) and renders.
// Every number shown comes from the bundle the server built from the ledger snapshot;
// when a figure cannot be supported by the data it is shown as N/A with the reason.

import {
  h, NA, fmtNum, fmtQuote, fmtPct, fmtPrice, fmtQty, fmtInt, fmtTime, fmtDur, fmtAge,
  signClass, status, pill, classPill, panel, empty, kpi, kv, banner, table, seg,
} from "./ui.js";
import { timeChart, barChart, histogram } from "./charts.js";
import { tradeMetrics, drawdown, clip } from "./metrics.js";

const DAY = 86_400_000;
const POLL_MS = 60_000;
const PAGES = {
  overview: "Overview", signals: "Live Signals", trades: "Trade History", trade: "Trade Detail",
  performance: "Performance", risk: "Risk", health: "System Health", data: "Data & Methods",
};
const LEDGER_NAMES = { paper: "Paper ledger", signal: "Signal ledger", buy_hold: "Buy & hold", no_trade: "No trade" };
const COLORS = { paper: "var(--s1)", signal: "var(--s2)", buy_hold: "var(--s3)", no_trade: "var(--s0)" };

const st = {
  sources: [], source: null, bundle: null, signature: null, error: null,
  scope: "forward", ledger: "paper", range: "all", from: null, to: null,
  tradeFilter: { direction: "all", status: "all", outcome: "all" },
  signalTab: "forward", priceSpan: "90",
};

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// ------------------------------------------------------------------ data access
async function getJSON(url) {
  const r = await fetch(url, { headers: { Accept: "application/json" }, cache: "no-store" });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  return body;
}

async function loadSources() {
  const res = await getJSON("/api/v1/sources");
  st.sources = res.sources;
  const saved = localStorage.getItem("cq.source");
  const ids = st.sources.map((s) => s.id);
  st.source = ids.includes(saved) ? saved : (res.default || ids[0]);
  const sel = $("source");
  sel.replaceChildren(...st.sources.map((s) => h("option", { value: s.id, disabled: !s.available }, `${s.label}${s.available ? "" : " (unavailable)"}`)));
  sel.value = st.source;
}

async function loadBundle() {
  $("content").classList.add("loading");
  try {
    st.bundle = await getJSON(`/api/v1/bundle?source=${encodeURIComponent(st.source)}`);
    st.signature = st.bundle.source ? st.bundle.source.signature : null;
    st.error = null;
    if (!st.bundle.forward || !st.bundle.forward.available) {
      if (st.scope === "forward" && st.bundle.historical && st.bundle.historical.available && !hasForwardTrades()) {
        // stay on forward scope: the page shows "no forward data yet" honestly
      }
    }
  } catch (e) {
    st.error = e.message;
  } finally {
    $("content").classList.remove("loading");
  }
  render();
}

async function poll() {
  if (!st.source) return;
  try {
    const m = await getJSON(`/api/v1/meta?source=${encodeURIComponent(st.source)}`);
    if (m.signature && m.signature !== st.signature) await loadBundle();
  } catch { /* keep the last render; the meta line shows its age */ }
}

function hasForwardTrades() {
  const l = st.bundle?.forward?.ledgers?.paper;
  return Boolean(l && l.trades && l.trades.length);
}

// ------------------------------------------------------------------ the current view
// One place decides which ledger/scope/date-range the pages show.
function view() {
  const b = st.bundle;
  const scope = st.scope;
  const sec = scope === "historical" ? b.historical : b.forward;
  const ledger = scope === "historical" ? "signal" : st.ledger;
  const initial = b.freeze ? b.freeze.initial_equity_quote : null;
  const v = {
    scope, ledger, initial, available: Boolean(sec && sec.available), sec,
    label: `${scope === "historical" ? "Historical reconstruction" : b.ledger_class === "test" ? "Test ledger" : "Forward"} · ${LEDGER_NAMES[ledger]}`,
    trades: [], equity: [], others: {}, metrics: null, eqm: null, start: sec ? sec.start_ms : null, end: sec ? sec.end_ms : null,
    filtered: st.range !== "all",
  };
  const L = sec && sec.ledgers ? sec.ledgers[ledger] : null;
  if (!L) return v;
  const [from, to] = rangeBounds(v);
  v.from = from; v.to = to;
  const inRange = (t) => {
    const ref = t.status === "closed" ? t.exit_time_ms : t.entry_time_ms;
    return (from === null || ref >= from) && (to === null || ref <= to);
  };
  v.trades = (L.trades || []).filter(inRange);
  v.equity = clip(L.equity || [], from, to);
  for (const k of Object.keys(sec.ledgers)) if (k !== ledger) v.others[k] = clip(sec.ledgers[k].equity || [], from, to);
  if (!v.filtered) {
    v.metrics = L.metrics;
    v.eqm = L.equity_metrics;
  } else {
    v.metrics = tradeMetrics(v.trades);
    const dd = drawdown(v.equity, from === null || from <= v.start ? initial : null);
    const first = v.equity.length ? v.equity[0][1] : null;
    const last = v.equity.length ? v.equity[v.equity.length - 1][1] : null;
    v.eqm = {
      available: v.equity.length > 0, initial: first, final: last,
      net_return_pct: first ? (last / first - 1) * 100 : null,
      max_drawdown_pct: dd.max_drawdown_pct, current_drawdown_pct: dd.current_drawdown_pct, drawdown: dd.drawdown,
      exposure_pct: null,
      daily_pnl: clip((L.equity_metrics || {}).daily_pnl || [], from, to),
      weekly_pnl: clip((L.equity_metrics || {}).weekly_pnl || [], from === null ? null : from - 7 * DAY, to),
    };
  }
  return v;
}

function rangeBounds(v) {
  if (st.range === "all") return [null, null];
  if (st.range === "custom") {
    const f = st.from ? Date.parse(`${st.from}T00:00:00Z`) : null;
    const t = st.to ? Date.parse(`${st.to}T23:59:59Z`) : null;
    return [Number.isFinite(f) ? f : null, Number.isFinite(t) ? t : null];
  }
  const end = v.end || st.bundle.generated_at_ms;
  return [end - Number(st.range) * DAY, null];
}

// ------------------------------------------------------------------ chrome
function route() {
  const parts = (location.hash || "#/overview").slice(2).split("/");
  const page = PAGES[parts[0]] ? parts[0] : "overview";
  return { page, arg: parts[1] ? decodeURIComponent(parts[1]) : null };
}

function renderChrome(r) {
  $("title").textContent = PAGES[r.page];
  for (const a of $("nav").querySelectorAll("a")) a.classList.toggle("active", a.dataset.page === r.page || (r.page === "trade" && a.dataset.page === "trades"));
  const b = st.bundle;
  const src = b && b.source;
  $("crumb").textContent = b && b.available ? viewLabelForCrumb(r) : "";
  $("meta").textContent = src ? `${src.kind === "git" ? `${String(src.commit || "").slice(0, 7)} · ` : ""}data ${fmtTime(src.commit_time_ms || src.loaded_at_ms)} · loaded ${fmtTime(b.generated_at_ms, { date: false })} UTC` : st.error ? "Load failed" : "";
  const fp = b && b.freeze ? b.freeze.fingerprint : null;
  $("side-foot").replaceChildren(
    h("div", { class: "row" }, h("span", {}, "Mode"), h("code", {}, "PAPER · read-only")),
    h("div", { class: "row" }, h("span", {}, "Live trading"), h("code", {}, "disabled")),
    h("div", { class: "row" }, h("span", {}, "Strategy"), h("code", {}, b && b.freeze ? `${b.freeze.strategy} v${b.freeze.strategy_version}` : NA)),
    h("div", { class: "row" }, h("span", {}, "Fingerprint"), h("code", { title: fp || "" }, fp ? fp.slice(0, 12) : NA)),
  );
  renderFilters(r);
}

function viewLabelForCrumb(r) {
  if (["health", "data"].includes(r.page)) return st.bundle.source.label;
  return view().label;
}

function renderFilters(r) {
  const f = $("filters");
  const b = st.bundle;
  if (!b || !b.available || ["health", "data"].includes(r.page)) { f.replaceChildren(); f.hidden = true; return; }
  f.hidden = false;
  const histOk = b.historical && b.historical.available;
  const set = (k, val) => { st[k] = val; render(); };
  const items = [
    h("div", { class: "fgroup" }, h("label", {}, "Scope"),
      seg([["forward", b.ledger_class === "test" ? "Test ledger" : "Forward", "Records written by the forward experiment"],
        ["historical", "Historical recon.", "Rebuilt from the stored warm-up candles - in-sample, not forward evidence"]],
      st.scope, (v) => set("scope", v), { disabled: histOk ? [] : ["historical"] })),
    h("div", { class: "fgroup" }, h("label", {}, "Ledger"),
      seg([["paper", "Paper", "Fills simulated against the observed order book"], ["signal", "Signal model", "Frozen rule on 15m opens with modelled costs"]],
        st.scope === "historical" ? "signal" : st.ledger, (v) => set("ledger", v), { disabled: st.scope === "historical" ? ["paper"] : [] })),
    h("div", { class: "fgroup" }, h("label", {}, "Range"),
      seg([["all", "All"], ["7", "7D"], ["30", "30D"], ["90", "90D"], ["custom", "Custom"]], st.range, (v) => set("range", v))),
  ];
  if (st.range === "custom") {
    const inp = (k) => h("input", { type: "date", class: "btn", value: st[k] || "", "aria-label": k === "from" ? "From date (UTC)" : "To date (UTC)",
      onchange: (e) => { st[k] = e.target.value || null; render(); } });
    items.push(h("div", { class: "fgroup" }, inp("from"), h("span", { class: "note", style: { margin: "0 6px" } }, "to"), inp("to"), h("span", { class: "note", style: { marginLeft: "6px" } }, "UTC")));
  }
  f.replaceChildren(...items);
}

function banners(r) {
  const b = st.bundle;
  const out = [];
  if (b.ledger_class === "test") out.push(banner("warning", "Test ledger.", "Records here come from infrastructure tests of the workflow. They are never forward evidence and never part of the experiment."));
  const state = b.health.state;
  if (state.label === "NOT STARTED" && b.ledger_class !== "test") out.push(banner("neutral", "Experiment not started.", `No production workflow run is recorded. Forward start: ${fmtTime(b.freeze?.forward_start_ms)} UTC. Forward figures stay N/A until records exist.`));
  if (["HALTED", "REFUSED", "MISCONFIGURED", "NO FREEZE"].includes(state.label)) out.push(banner("critical", `${state.label}.`, state.detail));
  if (["STALLED", "DEGRADED"].includes(state.label)) out.push(banner("warning", `${state.label}.`, state.detail));
  if (st.scope === "historical" && !["health", "data"].includes(r.page)) out.push(banner("info", "Historical reconstruction.", `The frozen rule replayed on stored warm-up candles (${fmtTime(b.historical.start_ms, { time: false })} to ${fmtTime(b.historical.end_ms, { time: false })}). In-sample and simulated: not forward evidence, never shown as live.`));
  if (b.compute_errors && Object.keys(b.compute_errors).length) out.push(banner("critical", "Computation error.", Object.entries(b.compute_errors).map(([k, v]) => `${k}: ${v}`).join(" · ")));
  return out;
}

// ------------------------------------------------------------------ shared pieces
function equitySeries(v, { pct = false } = {}) {
  const conv = (pts) => (pct && v.initial ? pts.map(([t, x]) => [t, (x / (v.filtered ? pts[0][1] : v.initial) - 1) * 100]) : pts);
  const series = [{ name: LEDGER_NAMES[v.ledger], color: COLORS[v.ledger], points: conv(v.equity) }];
  for (const k of ["paper", "signal", "buy_hold", "no_trade"]) {
    if (k === v.ledger || !v.others[k] || !v.others[k].length) continue;
    series.push({ name: LEDGER_NAMES[k], color: COLORS[k], points: conv(v.others[k]), width: k === "no_trade" ? 1.5 : 2, dash: k === "no_trade" ? "4 3" : null });
  }
  return series;
}

function equityChart(v, opts = {}) {
  if (!v.available) return noForward();
  if (!v.equity.length) return empty("No equity points in the selected range.");
  return timeChart({
    series: equitySeries(v, opts), height: opts.height || 240, label: "Equity curve",
    yFmt: opts.pct ? (x) => `${x.toFixed(1)}%` : (x) => x.toFixed(2),
    tipFmt: opts.pct ? (x) => fmtPct(x, { sign: true }) : (x) => `${fmtQuote(x)} USDT`,
    baseline: opts.pct ? { v: 0 } : v.initial && !v.filtered ? { v: v.initial, label: `Initial ${fmtQuote(v.initial)}` } : null,
    markers: tradeMarkers(v),
  });
}

function tradeMarkers() { return []; }

function noForward() {
  const b = st.bundle;
  return empty("No forward data yet.", b.ledger_class === "test" ? "The test ledger has no forward candles." :
    `The forward window starts ${fmtTime(b.freeze?.forward_start_ms)} UTC; nothing is shown until the experiment records data. Switch Scope to "Historical recon." for the in-sample replay.`);
}

function cumulativePnl(v) {
  const closed = v.trades.filter((t) => t.status === "closed").sort((a, b) => a.exit_time_ms - b.exit_time_ms);
  if (!closed.length) return empty("No closed trades.", "Cumulative realised P&L needs at least one closed trade.");
  let c = 0;
  const pts = [[v.from ?? v.start ?? closed[0].entry_time_ms, 0]];
  for (const t of closed) { c += t.net_pnl; pts.push([t.exit_time_ms, c]); }
  const endT = v.to ?? v.end;
  if (endT && endT > pts[pts.length - 1][0]) pts.push([endT, c]);
  return timeChart({
    series: [{ name: "Cumulative net P&L", color: COLORS[v.ledger], points: pts, step: true }], height: 200,
    label: "Cumulative realised net P&L", baseline: { v: 0 }, yFmt: (x) => x.toFixed(2), tipFmt: (x) => `${fmtQuote(x, { sign: true })} USDT`,
    dots: closed.map((t) => ({ t: t.exit_time_ms, v: pts.find((p) => p[0] === t.exit_time_ms)[1], color: t.net_pnl >= 0 ? "var(--pos)" : "var(--neg)", label: `${t.id}: ${fmtQuote(t.net_pnl, { sign: true })} USDT` })),
  });
}

function periodBars(v, period) {
  const bars = (v.eqm && v.eqm[period === "week" ? "weekly_pnl" : "daily_pnl"]) || [];
  if (!bars.length) return v.available ? empty("No complete periods in range.") : noForward();
  return barChart({ bars, period, height: 190, label: `${period === "week" ? "Weekly" : "Daily"} P&L (mark-to-market)`, yFmt: (x) => x.toFixed(2), tipFmt: (x) => `${fmtQuote(x, { sign: true })} USDT`, valueLabel: "Equity change" });
}

function longShortTable(v) {
  const m = v.metrics || {};
  const row = (dir, mm, note) => ({ dir, trades: mm ? mm.trades : null, closed: mm ? mm.closed : null, win: mm ? mm.win_rate_pct : null, net: mm ? mm.net_pnl : null, avg: mm ? mm.avg_return_pct : null, note });
  return table([
    { key: "dir", label: "Direction" },
    { key: "trades", label: "Trades", num: true, render: (r) => (r.trades === null ? NA : fmtInt(r.trades)) },
    { key: "closed", label: "Closed", num: true, render: (r) => (r.closed === null ? NA : fmtInt(r.closed)) },
    { key: "win", label: "Win rate", num: true, render: (r) => fmtPct(r.win, { d: 1 }) },
    { key: "net", label: "Net P&L", num: true, render: (r) => fmtQuote(r.net, { sign: true }), cls: (r) => signClass(r.net) },
    { key: "avg", label: "Avg return", num: true, render: (r) => fmtPct(r.avg, { sign: true }), cls: (r) => signClass(r.avg) },
    { key: "note", label: "Note", render: (r) => h("span", { class: "note" }, r.note || "") },
  ], [row("LONG", m, ""), row("SHORT", null, "long/flat protocol: no shorts")], { cls: "short" });
}

function statusFor(state) { return status(state.level, state.label, state.detail); }

// ------------------------------------------------------------------ pages
function pageOverview() {
  const b = st.bundle, v = view(), m = v.metrics || {}, e = v.eqm || {};
  const sigCount = v.scope === "historical" ? (b.historical.signals || []).length : b.signals.length;
  const changes = v.scope === "historical" ? (b.historical.signals || []).filter((s) => s.action === "enter" || s.action === "exit").length : b.signals.filter((s) => s.order_due).length;
  const k = [
    kpi("Signals", fmtInt(sigCount), { sub: `${fmtInt(changes)} state changes`, title: "4h decisions recorded (every bar close is one signal)" }),
    kpi("Simulated trades", isNum(m.trades) ? fmtInt(m.trades) : NA, { sub: isNum(m.trades) ? `${fmtInt(m.open)} open · ${fmtInt(m.closed)} closed` : "no forward data" }),
    kpi("Win rate", fmtPct(m.win_rate_pct, { d: 1 }), { sub: m.closed ? `${m.wins} of ${m.closed} closed` : "needs closed trades" }),
    kpi("Net P&L", fmtQuote(m.net_pnl, { sign: true }), { unit: "USDT", cls: signClass(m.net_pnl), sub: "realised, after fees" }),
    kpi("Gross P&L", fmtQuote(m.gross_pnl, { sign: true }), { unit: "USDT", cls: signClass(m.gross_pnl), sub: "realised, before fees" }),
    kpi("Profit factor", fmtNum(m.profit_factor, 2), { sub: m.profit_factor_note || "gross wins / gross losses" }),
    kpi("Max drawdown", fmtPct(e.max_drawdown_pct), { cls: signClass(e.max_drawdown_pct), sub: "mark-to-market equity" }),
    kpi("Avg return / trade", fmtPct(m.avg_return_pct, { sign: true }), { cls: signClass(m.avg_return_pct), sub: "net, closed trades" }),
    kpi("Equity", isNum(e.final) ? fmtQuote(e.final) : NA, { unit: "USDT", sub: isNum(e.net_return_pct) ? `${fmtPct(e.net_return_pct, { sign: true })} since start` : "" }),
    kpi("Unrealised", fmtQuote(m.unrealized_net_pnl, { sign: true }), { unit: "USDT", cls: signClass(m.unrealized_net_pnl), sub: m.open ? "open position, net of exit cost" : "no open position" }),
  ];
  return [
    h("div", { class: "kpis" }, k),
    h("div", { class: "grid g21" },
      panel("Equity curve", { sub: v.label, right: "USDT" }, equityChart(v, { height: 300 })),
      panel("Experiment status", {}, experimentStatus())),
    h("div", { class: "grid g2" },
      panel("Cumulative P&L", { sub: "realised, net of fees", right: "USDT" }, cumulativePnl(v)),
      panel("Daily performance", { sub: "change in marked equity per UTC day", right: "USDT" }, periodBars(v, "day"))),
    h("div", { class: "grid g2" },
      panel("LONG vs SHORT", { flush: true }, longShortTable(v)),
      panel("Recent activity", { flush: true, sub: "decisions, orders, runs, events" }, activityList())),
  ];
}

function experimentStatus() {
  const b = st.bundle, hl = b.health, off = b.official_report || {}, ev = off.evaluation || {};
  const cov = hl.coverage;
  return h("div", {},
    h("div", { style: { marginBottom: "10px" } }, statusFor(hl.state), h("div", { class: "note", style: { marginTop: "4px" } }, hl.state.detail)),
    kv([
      ["Ledger", classPill(b.ledger_class === "test" ? "test" : "forward")],
      ["Forward start", `${fmtTime(b.freeze?.forward_start_ms)} UTC`],
      ["Weeks observed", isNum(off.weeks_observed) ? `${fmtNum(off.weeks_observed, 2)} of 12` : NA],
      ["Official verdict", ev.verdict ? h("span", {}, h("b", {}, ev.verdict), h("span", { class: "note" }, ` · ${ev.reason || ""}`)) : off.status || NA],
      ["Independent trades", isNum(ev.independent_completed_trades) ? fmtInt(ev.independent_completed_trades) : NA],
      ["Last successful run", hl.last_success ? `${fmtTime(hl.last_success.finished_ms)} UTC` : NA],
      ["Slot coverage", cov ? `${cov.timely} timely of ${cov.expected} expected · ${cov.missed_count} missed` : NA],
      ["Live trading", h("span", {}, "disabled ", h("span", { class: "note" }, "(requires the owner's explicit approval)"))],
    ]),
  );
}

function activityList() {
  const b = st.bundle;
  const items = st.scope === "historical" ? [] : b.activity;
  if (!items.length) return h("div", { class: "panel-b" }, empty("No activity recorded.", st.scope === "historical" ? "Historical reconstruction has no operational activity." : "The ledger holds no decisions, orders or runs yet."));
  return h("div", { class: "tbl-wrap short" }, h("ul", { class: "activity" }, items.slice(0, 30).map((a) => h("li", {},
    h("span", { class: "t" }, fmtTime(a.at_ms)), h("span", { class: "k" }, a.kind), h("span", {}, a.text, a.record_class === "test" ? h("span", { style: { marginLeft: "6px" } }, pill("test", "test")) : null)))));
}

// ---- signals
function pageSignals() {
  const b = st.bundle;
  const fwd = b.signals, hist = (b.historical.signals || []), rej = b.rejected_orders;
  const tab = st.signalTab;
  const tabs = h("div", { class: "tabs", role: "tablist" }, [["forward", b.ledger_class === "test" ? "Test-ledger signals" : "Forward signals", fwd.length], ["historical", "Historical recon.", hist.length], ["rejected", "Rejected orders", rej.length]].map(([id, label, n]) =>
    h("button", { role: "tab", "aria-selected": String(tab === id), onclick: () => { st.signalTab = id; render(); } }, label, h("span", { class: "count" }, fmtInt(n)))));
  let body;
  if (tab === "rejected") body = rejectedTable(rej);
  else {
    const rows = (tab === "forward" ? fwd : hist).slice().reverse();
    body = rows.length ? signalTable(rows, tab) : h("div", { class: "panel-b" }, empty("No signals.", tab === "forward" ? "No 4h decision has been recorded by the forward experiment yet." : "Not enough warm-up bars."));
  }
  const last = fwd.length ? fwd[fwd.length - 1] : null;
  const lastH = hist.length ? hist[hist.length - 1] : null;
  const cur = last || lastH;
  return [
    h("div", { class: "kpis six" },
      kpi("Current state", cur ? cur.direction : NA, { sub: cur ? `${last ? (b.ledger_class === "test" ? "test ledger" : "forward") : "historical"} · ${fmtTime(cur.decision_at_ms)}` : "" }),
      kpi("Last action", cur ? cur.action : NA, { sub: "frozen rule output" }),
      kpi("EMA-50", cur ? fmtPrice(cur.ema_fast) : NA, { sub: "4h close, frozen EMA" }),
      kpi("EMA-200", cur ? fmtPrice(cur.ema_slow) : NA, { sub: "4h close, frozen EMA" }),
      kpi("EMA spread", cur ? fmtPct(cur.ema_spread_pct, { sign: true }) : NA, { cls: signClass(cur?.ema_spread_pct), sub: "EMA-50 / EMA-200 − 1" }),
      kpi("Processing delay", last ? fmtDur(last.record_delay_ms) : NA, { sub: last ? `window ${b.config.window_minutes} min · ${last.validity}` : "forward records only" })),
    panel("BTC/USDT 4h close with EMA-50 / EMA-200", { right: "USDT", sub: "the frozen rule is LONG while EMA-50 > EMA-200" }, priceChart()),
    panel("Signals", { flush: true, sub: "A signal is the 4h decision; a trade exists only when an order was filled" }, tabs, body,
      h("div", { class: "panel-b" }, h("p", { class: "note" }, "Confidence: N/A - the frozen rule is a binary EMA state and produces no confidence measure. Validity: a forward decision is timely when recorded within the execution window after the bar close; historical signals are reconstructed, not recorded."))),
  ];
}

function priceChart() {
  const b = st.bundle;
  let p = b.price;
  if (!p.length) return empty("No candles.");
  const span = st.priceSpan;
  if (span !== "all") p = p.slice(-Number(span) * 6);
  const fs = b.freeze?.forward_start_ms;
  const ctrl = h("div", { style: { display: "flex", justifyContent: "flex-end", marginBottom: "6px" } }, seg([["30", "30D"], ["90", "90D"], ["365", "1Y"], ["all", "All"]], span, (v) => { st.priceSpan = v; render(); }));
  const sigs = (st.bundle.signals || []).filter((s) => s.order_due);
  return h("div", {}, ctrl, timeChart({
    label: "Price and EMAs", height: 260,
    series: [
      { name: "Close", color: "var(--s0)", points: p.map((x) => [x.t, x.close]), width: 1.5 },
      { name: "EMA-50", color: "var(--s1)", points: p.filter((x) => isNum(x.ema_fast)).map((x) => [x.t, x.ema_fast]) },
      { name: "EMA-200", color: "var(--s2)", points: p.filter((x) => isNum(x.ema_slow)).map((x) => [x.t, x.ema_slow]) },
    ],
    yFmt: (x) => fmtInt(x), tipFmt: (x) => fmtPrice(x),
    markers: fs ? [{ t: fs, label: "Forward start" }] : [],
    dots: sigs.map((s) => ({ t: s.decision_at_ms, v: s.close, color: s.action === "enter" ? "var(--pos)" : "var(--neg)", shape: s.action === "enter" ? "up" : "down", label: `${s.action} at ${fmtTime(s.decision_at_ms)}` })),
  }));
}

function signalTable(rows, tab) {
  const cols = [
    { key: "decision_at_ms", label: "Bar close (UTC)", render: (r) => fmtTime(r.decision_at_ms), title: "4h bar close = decision time" },
    { key: "asset", label: "Asset" },
    { key: "timeframe", label: "TF" },
    { key: "direction", label: "State", render: (r) => h("span", { class: r.direction === "LONG" ? "up" : "" }, r.direction) },
    { key: "action", label: "Action", render: (r) => (r.action === "enter" || r.action === "exit" ? h("b", {}, r.action) : r.action) },
    { key: "close", label: "Close", num: true, render: (r) => fmtPrice(r.close) },
    { key: "ema_fast", label: "EMA-50", num: true, render: (r) => fmtPrice(r.ema_fast) },
    { key: "ema_slow", label: "EMA-200", num: true, render: (r) => fmtPrice(r.ema_slow) },
    { key: "ema_spread_pct", label: "Spread", num: true, render: (r) => fmtPct(r.ema_spread_pct, { sign: true }), cls: (r) => signClass(r.ema_spread_pct) },
    { key: "confidence", label: "Confidence", render: () => h("span", { class: "note", title: "binary rule: no confidence" }, NA) },
  ];
  if (tab === "forward") {
    cols.push(
      { key: "validity", label: "Validity", render: (r) => status(r.validity === "timely" ? "good" : "warning", r.validity) },
      { key: "record_delay_ms", label: "Delay", num: true, render: (r) => fmtDur(r.record_delay_ms), title: "recorded_at − bar close" },
      { key: "orders", label: "Order", render: (r) => (r.orders.length ? r.orders.map((o) => `${o.kind} ${o.status}`).join(", ") : r.order_due ? "due, none recorded" : "—"), sort: (r) => r.orders.length });
  } else {
    cols.push({ key: "validity", label: "Validity", render: () => h("span", { class: "note" }, "reconstructed") });
  }
  cols.push({ key: "record_class", label: "Class", render: (r) => classPill(r.record_class) });
  return table(cols, rows, { initialSort: ["decision_at_ms", -1], maxRows: 1000 });
}

function rejectedTable(rows) {
  if (!rows.length) return h("div", { class: "panel-b" }, empty("No rejected orders.", "Every paper order the experiment attempted was filled, or none was attempted."));
  return table([
    { key: "executed_at_ms", label: "Attempted (UTC)", render: (r) => fmtTime(r.executed_at_ms) },
    { key: "fill_id", label: "Order", num: true },
    { key: "kind", label: "Side", render: (r) => (r.kind === "entry" ? "BUY (entry)" : "SELL (exit)") },
    { key: "decision_at_ms", label: "Decision bar close", render: (r) => fmtTime(r.decision_at_ms) },
    { key: "delay_ms", label: "Delay", num: true, render: (r) => fmtDur(r.delay_ms) },
    { key: "reasons", label: "Reasons", render: (r) => (r.reasons || []).join("; ") || NA },
    { key: "record_class", label: "Class", render: (r) => classPill(r.record_class) },
  ], rows.slice().reverse(), { initialSort: ["executed_at_ms", -1] });
}

// ---- trades
function filteredTrades(v) {
  const f = st.tradeFilter;
  return v.trades.filter((t) => (f.direction === "all" || t.direction === f.direction)
    && (f.status === "all" || t.status === f.status)
    && (f.outcome === "all" || (t.status === "closed" && (f.outcome === "win" ? t.net_pnl > 0 : t.net_pnl <= 0))));
}

function pageTrades() {
  const v = view();
  const f = st.tradeFilter;
  const set = (k, val) => { f[k] = val; render(); };
  const rows = filteredTrades(v);
  const sub = h("div", { class: "subfilters" },
    h("div", { class: "fgroup" }, h("label", {}, "Asset"), seg([["BTC/USDT", "BTC/USDT"]], "BTC/USDT", () => {})),
    h("div", { class: "fgroup" }, h("label", {}, "Direction"), seg([["all", "All"], ["LONG", "Long"], ["SHORT", "Short", "Protocol is long/flat only"]], f.direction, (x) => set("direction", x), { disabled: ["SHORT"] })),
    h("div", { class: "fgroup" }, h("label", {}, "Status"), seg([["all", "All"], ["open", "Open"], ["closed", "Closed"]], f.status, (x) => set("status", x))),
    h("div", { class: "fgroup" }, h("label", {}, "Outcome"), seg([["all", "All"], ["win", "Profitable"], ["loss", "Unprofitable"]], f.outcome, (x) => set("outcome", x))),
    h("span", { class: "note", style: { marginLeft: "auto" } }, `${rows.length} of ${v.trades.length} trades`));
  let body;
  if (!v.available && !v.trades.length) body = h("div", { class: "panel-b" }, noForward());
  else if (!rows.length) body = h("div", { class: "panel-b" }, empty("No trades match.", v.trades.length ? "Adjust the filters." : "No trade has been opened in this ledger yet."));
  else body = tradeTable(rows);
  return [
    panel("Trades", { flush: true, sub: v.label, right: "USDT" }, sub, body),
    h("p", { class: "note" }, "Paper trades pair filled entry and exit orders from fills.jsonl. Signal-ledger trades are the frozen rule simulated on 15m opens (historical: 4h opens, equal by construction) with modelled costs. Open positions show no exit and no realised P&L; their mark is unrealised."),
  ];
}

function tradeTable(rows) {
  return table([
    { key: "id", label: "Trade", render: (r) => h("b", {}, r.id) },
    { key: "record_class", label: "Class", render: (r) => classPill(r.record_class) },
    { key: "asset", label: "Asset" },
    { key: "direction", label: "Dir." },
    { key: "entry_time_ms", label: "Entry (UTC)", render: (r) => fmtTime(r.entry_time_ms) },
    { key: "entry_price", label: "Entry px", num: true, render: (r) => fmtPrice(r.entry_price) },
    { key: "exit_time_ms", label: "Exit (UTC)", render: (r) => (r.status === "open" ? pill("open", "open") : fmtTime(r.exit_time_ms)) },
    { key: "exit_price", label: "Exit px", num: true, render: (r) => fmtPrice(r.exit_price) },
    { key: "qty", label: "Size BTC", num: true, render: (r) => fmtQty(r.qty) },
    { key: "notional", label: "Notional", num: true, render: (r) => fmtQuote(r.notional) },
    { key: "fees", label: "Fees", num: true, render: (r) => fmtQuote(r.fees) },
    { key: "gross_pnl", label: "Gross", num: true, render: (r) => fmtQuote(r.gross_pnl, { sign: true }), cls: (r) => signClass(r.gross_pnl) },
    { key: "net_pnl", label: "Net", num: true, render: (r) => fmtQuote(r.net_pnl, { sign: true }), cls: (r) => signClass(r.net_pnl) },
    { key: "return_pct", label: "Return", num: true, render: (r) => fmtPct(r.return_pct, { sign: true }), cls: (r) => signClass(r.return_pct) },
    { key: "holding_ms", label: "Held", num: true, render: (r) => fmtDur(r.holding_ms) },
    { key: "status", label: "Status" },
  ], rows, { initialSort: ["entry_time_ms", -1], onRow: (r) => { location.hash = `#/trade/${encodeURIComponent(r.id)}`; } });
}

function findTrade(id) {
  const b = st.bundle;
  for (const [scope, sec] of [["forward", b.forward], ["historical", b.historical]]) {
    for (const [ledger, L] of Object.entries((sec && sec.ledgers) || {})) {
      const t = (L.trades || []).find((x) => x.id === id);
      if (t) return { t, scope, ledger };
    }
  }
  return null;
}

function pageTrade(id) {
  const hit = findTrade(id);
  if (!hit) return [panel("Trade", {}, empty("Trade not found.", `No trade with id ${id} in this ledger snapshot.`)), h("a", { href: "#/trades" }, "← Back to trades")];
  const { t, scope, ledger } = hit;
  const fact = (l, val, cls) => h("div", { class: "fact" }, h("div", { class: "l" }, l), h("div", { class: `v ${cls || ""}` }, val));
  const facts = h("div", { class: "facts" },
    fact("Trade", t.id), fact("Class", classPill(t.record_class)), fact("Ledger", LEDGER_NAMES[ledger]), fact("Status", t.status),
    fact("Asset · TF", `${t.asset} · ${t.timeframe}`), fact("Direction", t.direction), fact("Size", `${fmtQty(t.qty)} BTC`), fact("Cost basis", `${fmtQuote(t.cost_basis)} USDT`),
    fact("Entry time", `${fmtTime(t.entry_time_ms)} UTC`), fact("Entry price", fmtPrice(t.entry_price)), fact("Exit time", t.status === "open" ? "open" : `${fmtTime(t.exit_time_ms)} UTC`), fact("Exit price", fmtPrice(t.exit_price)),
    fact("Fees", `${fmtQuote(t.fees)} USDT`), fact("Gross P&L", fmtQuote(t.gross_pnl, { sign: true }), signClass(t.gross_pnl)), fact("Net P&L", fmtQuote(t.net_pnl, { sign: true }), signClass(t.net_pnl)), fact("Return", fmtPct(t.return_pct, { sign: true }), signClass(t.return_pct)),
    fact("Holding", fmtDur(t.holding_ms)), fact("Exit reason", t.exit_reason || NA),
    fact("Mark price", t.status === "open" ? fmtPrice(t.mark_price) : "—"), fact("Unrealised", t.status === "open" ? fmtQuote(t.unrealized_net_pnl, { sign: true }) : "—", signClass(t.unrealized_net_pnl)));
  const fills = [];
  for (const [k, f] of [["Entry fill", t.entry_fill], ["Exit fill", t.exit_fill]]) {
    if (!f) continue;
    fills.push(panel(k, { sub: `order ${f.fill_id}` }, kv([
      ["Decision bar close", `${fmtTime(f.decision_at_ms)} UTC`], ["Executed (step start)", `${fmtTime(f.executed_at_ms)} UTC`], ["Delay", fmtDur(f.delay_ms)],
      ["Book mid", fmtPrice(f.book_mid)], ["Book avg price", fmtPrice(f.book_avg_price)], ["Half spread", `${fmtNum(f.half_spread_bps, 2)} bps`],
      ["Impact", `${fmtNum(f.impact_bps, 2)} bps`], ["Latency adj.", `${fmtNum(f.latency_bps, 2)} bps`], ["Fill price", fmtPrice(f.fill_price)],
      ["Quantity", fmtQty(f.qty)], ["Gross quote", fmtQuote(f.gross_quote)], ["Fee", fmtQuote(f.fee_quote)], ["Quote total", fmtQuote(f.quote_total)],
      f.forced_by ? ["Forced by", f.forced_by] : null,
    ])));
  }
  const method = ledger === "paper"
    ? "Paper trade: filled entry and exit orders from fills.jsonl. Prices were simulated against the order book observed at execution; only the book summary is stored, so the fill cannot be replayed."
    : scope === "historical"
      ? "Historical reconstruction: the frozen EMA rule on stored warm-up 4h candles, entering/exiting at the next 4h open with modelled costs (a trade opens at the reconstruction start if the state is already LONG there). In-sample and simulated: never a live or forward trade."
      : "Signal-ledger trade: the frozen rule simulated on forward 15m opens with modelled costs (the comparison ledger of the protocol).";
  return [
    h("div", {}, h("a", { href: "#/trades" }, "← Trade history")),
    panel(`Trade ${t.id}`, { flush: true, sub: method }, facts),
    panel("Price around the trade", { right: "USDT", sub: "4h closes; markers at entry and exit" }, tradeWindowChart(t)),
    fills.length ? h("div", { class: "grid g2" }, fills) : h("p", { class: "note" }, "Order-level fill details exist only for paper trades."),
  ];
}

function tradeWindowChart(t) {
  const p = st.bundle.price;
  const end = t.exit_time_ms ?? t.mark_time_ms ?? t.entry_time_ms;
  const pad = Math.max((end - t.entry_time_ms) * 0.6, 3 * DAY);
  const w = p.filter((x) => x.t >= t.entry_time_ms - pad && x.t <= end + pad);
  if (!w.length) return empty("No candles around this trade.");
  const dots = [{ t: t.entry_time_ms, v: t.entry_price, color: "var(--pos)", shape: "up", label: `Entry ${fmtPrice(t.entry_price)}` }];
  if (t.exit_time_ms) dots.push({ t: t.exit_time_ms, v: t.exit_price, color: "var(--neg)", shape: "down", label: `Exit ${fmtPrice(t.exit_price)}` });
  return timeChart({
    height: 230, label: "Trade window",
    series: [
      { name: "Close", color: "var(--s0)", points: w.map((x) => [x.t, x.close]), width: 1.5 },
      { name: "EMA-50", color: "var(--s1)", points: w.filter((x) => isNum(x.ema_fast)).map((x) => [x.t, x.ema_fast]) },
      { name: "EMA-200", color: "var(--s2)", points: w.filter((x) => isNum(x.ema_slow)).map((x) => [x.t, x.ema_slow]) },
    ],
    yFmt: (x) => fmtInt(x), tipFmt: (x) => fmtPrice(x), dots,
    markers: [{ t: t.entry_time_ms, label: "entry" }].concat(t.exit_time_ms ? [{ t: t.exit_time_ms, label: "exit" }] : []),
  });
}

// ---- performance
function pagePerformance() {
  const b = st.bundle, v = view(), m = v.metrics || {}, e = v.eqm || {};
  const cs = m.current_streak;
  const kp = h("div", { class: "kpis" },
    kpi("Net return", fmtPct(e.net_return_pct, { sign: true }), { cls: signClass(e.net_return_pct), sub: "marked equity, period" }),
    kpi("Profit factor", fmtNum(m.profit_factor, 2), { sub: m.profit_factor_note || "gross wins / gross losses" }),
    kpi("Expectancy", fmtQuote(m.expectancy_quote, { sign: true }), { unit: "USDT", cls: signClass(m.expectancy_quote), sub: "mean net P&L per closed trade" }),
    kpi("Win rate", fmtPct(m.win_rate_pct, { d: 1 }), { sub: m.closed ? `${m.wins}W · ${m.losses}L · ${m.breakeven}BE` : "needs closed trades" }),
    kpi("Payoff ratio", fmtNum(m.payoff_ratio, 2), { sub: "avg win / |avg loss|" }),
    kpi("Avg win", fmtQuote(m.avg_win, { sign: true }), { unit: "USDT", cls: "up", sub: isNum(m.avg_win_pct) ? fmtPct(m.avg_win_pct, { sign: true }) : "no winning trades" }),
    kpi("Avg loss", fmtQuote(m.avg_loss, { sign: true }), { unit: "USDT", cls: "down", sub: isNum(m.avg_loss_pct) ? fmtPct(m.avg_loss_pct, { sign: true }) : "no losing trades" }),
    kpi("Max consec. wins", m.closed ? fmtInt(m.max_consecutive_wins) : NA),
    kpi("Max consec. losses", m.closed ? fmtInt(m.max_consecutive_losses) : NA),
    kpi("Current streak", cs ? `${cs.length} ${cs.kind}${cs.length > 1 ? (cs.kind === "loss" ? "es" : "s") : ""}` : NA, { sub: cs ? "" : m.closed ? "last trade breakeven" : "needs closed trades" }));
  const wr = m.cumulative_win_rate || [];
  return [
    kp,
    h("div", { class: "grid g2" },
      panel("Equity curve", { sub: v.label, right: "USDT" }, equityChart(v, { height: 230 })),
      panel("Cumulative return", { sub: "relative to the start of the view", right: "%" }, equityChart(v, { pct: true, height: 230 }))),
    h("div", { class: "grid g2" },
      panel("Daily P&L", { right: "USDT", sub: "marked equity change per UTC day" }, periodBars(v, "day")),
      panel("Weekly P&L", { right: "USDT", sub: "ISO weeks (Mon 00:00 UTC)" }, periodBars(v, "week"))),
    h("div", { class: "grid g2" },
      panel("Win rate over time", { right: "%", sub: "cumulative, by closed trade" }, wr.length >= 2 ? timeChart({ series: [{ name: "Win rate", color: COLORS[v.ledger], points: wr, step: true }], height: 190, label: "Cumulative win rate", yFmt: (x) => `${x.toFixed(0)}%`, tipFmt: (x) => fmtPct(x, { d: 1 }), minY0: true }) : empty(wr.length ? `One closed trade: win rate ${fmtPct(wr[0][1], { d: 0 })}.` : "No closed trades.", "A path over time needs at least two closed trades.")),
      panel("Ledger comparison", { flush: true, sub: "same window, all ledgers" }, comparisonTable(v))),
    h("div", { class: "grid g2" },
      panel("LONG vs SHORT", { flush: true }, longShortTable(v)),
      panel("By asset and timeframe", { flush: true }, table([
        { key: "k", label: "Asset · timeframe" }, { key: "trades", label: "Trades", num: true }, { key: "net", label: "Net P&L", num: true, render: (r) => fmtQuote(r.net, { sign: true }), cls: (r) => signClass(r.net) }, { key: "note", label: "Note", render: (r) => h("span", { class: "note" }, r.note) },
      ], [{ k: "BTC/USDT · 4h", trades: m.trades ?? 0, net: m.net_pnl, note: "The protocol trades a single asset on a single decision timeframe; no breakdown exists." }], { cls: "short" }))),
    b.official_report && b.official_report.results && Object.keys(b.official_report.results).length && st.scope === "forward"
      ? panel("Official frozen report", { flush: true, sub: "forward/report.py build() on this snapshot - the protocol's own figures" }, officialTable(b.official_report)) : null,
  ];
}

function comparisonTable(v) {
  const sec = v.sec;
  if (!v.available) return h("div", { class: "panel-b" }, noForward());
  const rows = Object.keys(sec.ledgers).map((k) => {
    const L = sec.ledgers[k];
    const pts = clip(L.equity || [], v.from ?? null, v.to ?? null);
    const first = pts.length ? pts[0][1] : null, last = pts.length ? pts[pts.length - 1][1] : null;
    const base = v.filtered ? first : v.initial;
    const dd = drawdown(pts, v.filtered ? null : v.initial);
    const mm = L.trades ? (v.filtered ? tradeMetrics(L.trades.filter((t) => (v.from === null || (t.exit_time_ms ?? t.entry_time_ms) >= v.from))) : L.metrics) : null;
    return { k, name: LEDGER_NAMES[k], final: last, ret: base && last ? (last / base - 1) * 100 : null, dd: dd.max_drawdown_pct, trades: mm ? mm.trades : null, win: mm ? mm.win_rate_pct : null, pf: mm ? mm.profit_factor : null };
  });
  return table([
    { key: "name", label: "Ledger", render: (r) => h("span", {}, h("span", { class: "sw", style: { display: "inline-block", width: "10px", height: "2px", background: COLORS[r.k], marginRight: "7px", verticalAlign: "middle" } }), r.name) },
    { key: "final", label: "Equity", num: true, render: (r) => fmtQuote(r.final) },
    { key: "ret", label: "Return", num: true, render: (r) => fmtPct(r.ret, { sign: true }), cls: (r) => signClass(r.ret) },
    { key: "dd", label: "Max DD", num: true, render: (r) => fmtPct(r.dd), cls: (r) => signClass(r.dd) },
    { key: "trades", label: "Trades", num: true, render: (r) => (r.trades === null ? "—" : fmtInt(r.trades)) },
    { key: "win", label: "Win rate", num: true, render: (r) => (r.trades === null ? "—" : fmtPct(r.win, { d: 1 })) },
    { key: "pf", label: "PF", num: true, render: (r) => (r.trades === null ? "—" : fmtNum(r.pf, 2)) },
  ], rows, { cls: "short" });
}

function officialTable(off) {
  const rows = Object.entries(off.results).map(([k, r]) => ({ k, ...(r.equity || {}), trades: (r.trades || {}).trades, completed: r.completed_trades, cost: (r.costs || {}).total_quote }));
  return table([
    { key: "k", label: "Ledger" },
    { key: "days", label: "Days", num: true, render: (r) => fmtNum(r.days, 2) },
    { key: "end_equity", label: "End equity", num: true, render: (r) => fmtQuote(r.end_equity) },
    { key: "net_return", label: "Net return", num: true, render: (r) => (isNum(r.net_return) ? fmtPct(r.net_return * 100, { sign: true }) : NA), cls: (r) => signClass(r.net_return) },
    { key: "max_drawdown", label: "Max DD", num: true, render: (r) => (isNum(r.max_drawdown) ? fmtPct(-Math.abs(r.max_drawdown) * 100) : NA) },
    { key: "sharpe", label: "Sharpe", num: true, render: (r) => fmtNum(r.sharpe, 2), title: "N/A until the frozen report has enough data" },
    { key: "exposure", label: "Exposure", num: true, render: (r) => (isNum(r.exposure) ? fmtPct(r.exposure * 100, { d: 1 }) : NA) },
    { key: "completed", label: "Completed trades", num: true, render: (r) => fmtInt(r.completed) },
    { key: "cost", label: "Costs", num: true, render: (r) => fmtQuote(r.cost) },
  ], rows, { cls: "short" });
}

// ---- risk
function pageRisk() {
  const b = st.bundle, v = view(), m = v.metrics || {}, e = v.eqm || {};
  const risk = (b.paper_state || {}).risk || {};
  const lim = (b.freeze || {}).risk || {};
  const k = h("div", { class: "kpis" },
    kpi("Max drawdown", fmtPct(e.max_drawdown_pct), { cls: signClass(e.max_drawdown_pct), sub: e.max_drawdown_trough_ms ? `trough ${fmtTime(e.max_drawdown_trough_ms, { time: false })}` : "peak-to-trough, marked" }),
    kpi("Current drawdown", fmtPct(e.current_drawdown_pct), { cls: signClass(e.current_drawdown_pct), sub: "vs running peak" }),
    kpi("Exposure", fmtPct(e.exposure_pct, { d: 1 }), { sub: v.filtered ? "full window only" : "time in market" }),
    kpi("Largest win", fmtQuote(m.largest_win, { sign: true }), { unit: "USDT", cls: "up" }),
    kpi("Largest loss", fmtQuote(m.largest_loss, { sign: true }), { unit: "USDT", cls: "down" }),
    kpi("Average loss", fmtQuote(m.avg_loss, { sign: true }), { unit: "USDT", cls: "down", sub: isNum(m.avg_loss_pct) ? fmtPct(m.avg_loss_pct, { sign: true }) : "" }),
    kpi("Max losing streak", m.closed ? fmtInt(m.max_consecutive_losses) : NA, { sub: `halt limit ${lim.max_consecutive_losses ?? NA}` }),
    kpi("Open positions", isNum(m.open) ? fmtInt(m.open) : NA, { sub: `limit ${lim.max_open_positions ?? NA}` }),
    kpi("Leverage", lim.leverage ? `${lim.leverage}×` : NA, { sub: "spot only, no borrowing" }),
    kpi("Risk/reward", NA, { sub: "no stop or target: R undefined" }));
  const dd = e.drawdown || [];
  return [
    k,
    h("div", { class: "grid g21" },
      panel("Drawdown", { sub: v.label, right: "%" }, dd.length ? timeChart({ series: [{ name: "Drawdown", color: "var(--neg)", points: dd }], area: { color: "var(--neg)" }, height: 230, label: "Drawdown", yFmt: (x) => `${x.toFixed(1)}%`, tipFmt: (x) => fmtPct(x), baseline: lim.max_drawdown_pct ? { v: -lim.max_drawdown_pct, label: `halt at −${lim.max_drawdown_pct}% (paper ledger)` } : null }) : v.available ? empty("No equity in range.") : noForward()),
      panel("Risk gate", { sub: "paper_state.json vs frozen limits" }, kv([
        ["State", risk.halted ? status("critical", "HALTED", risk.halt_reason) : status("good", "ARMED")],
        ["Peak equity", `${fmtQuote(risk.peak_equity)} USDT`],
        ["Drawdown halt", `${lim.max_drawdown_pct ?? NA}% from peak`],
        ["Daily loss limit", `${lim.max_daily_loss_pct ?? NA}% of day-start equity`],
        ["Day-start equity", `${fmtQuote(risk.day_start_equity)} USDT · ${fmtTime(risk.day_start_ms, { time: false })}`],
        ["Consecutive losses", `${risk.consecutive_losses ?? NA} of ${lim.max_consecutive_losses ?? NA}`],
        ["Cooldown", risk.cooldown_until_ms ? `until ${fmtTime(risk.cooldown_until_ms)} UTC` : `none (${lim.cooldown_minutes ?? NA} min after a loss limit)`],
        ["Max exposure", `${lim.max_exposure_pct ?? NA}% of equity`],
        ["Shorts / averaging / martingale", "disallowed"],
      ]))),
    h("div", { class: "grid g2" },
      panel("Return distribution", { sub: "net return per closed trade (substitutes for R multiples)", right: "%" }, (m.returns_pct || []).length ? histogram({ values: m.returns_pct, height: 180, label: "Return distribution", xFmt: (x) => `${x.toFixed(1)}%` }) : empty("No closed trades.", "The distribution needs closed trades.")),
      panel("Concentration", {}, h("div", {},
        barRow("BTC/USDT", 100, "100%"),
        h("p", { class: "note", style: { marginTop: "8px" } }, "Single-asset protocol: all exposure is BTC/USDT spot. While LONG, the whole equity is in one position (max exposure 100%, one open position, no leverage). Current position: ", h("b", {}, (b.paper_state?.qty || 0) > 0 ? `${fmtQty(b.paper_state.qty)} BTC` : "flat"), ".")))),
    panel("Metrics that cannot be calculated", { flush: true }, table([
      { key: "m", label: "Metric" }, { key: "r", label: "Why" },
    ], [
      { m: "Risk/reward, R multiples", r: "The frozen rule has no stop-loss and no target, so planned risk R is undefined." },
      { m: "Short exposure", r: "The protocol is long/flat; shorting is disallowed." },
      ...(b.freeze?.risk_checks_not_applicable || []).map((x) => ({ m: x.split(" (")[0], r: `Not applicable: ${(x.split(" (")[1] || "").replace(/\)$/, "")}` })),
      { m: "Exposure on a date-filtered view", r: "Exposure is computed over the full experiment window only." },
    ], { cls: "short" })),
  ];
}

function barRow(label, pct, text) {
  return h("div", { class: "bar-row" }, h("span", {}, label), h("span", { class: "track" }, h("span", { class: "fill", style: { width: `${pct}%`, display: "block" } })), h("span", { class: "right" }, text));
}

// ---- health
function pageHealth() {
  const b = st.bundle, hl = b.health;
  const cell = (label, st_, detail) => h("div", { class: "hcell" }, h("div", { class: "l" }, label), st_, detail ? h("div", { class: "d" }, detail) : null);
  const ls = hl.last_success, lf = hl.last_failure, md = hl.market_data, pr = hl.processing, cov = hl.coverage, fp = hl.fingerprint, sync = hl.ledger_sync;
  const now = b.generated_at_ms;
  const syncAge = sync.commit_age_ms;
  const lastPx = md.m15_last_close_ms || md.h4_last_close_ms;
  const fpLevel = fp.step_runs_mismatch || fp.last_preflight_ok === false ? "critical" : fp.dashboard_matches_freeze === false ? "warning" : fp.freeze ? "good" : "neutral";
  const grid = h("div", { class: "hgrid" },
    cell("Experiment state", statusFor(hl.state), hl.state.detail),
    cell("Last successful execution", ls ? status("good", fmtTime(ls.finished_ms)) : status("neutral", "NONE"), ls ? `run ${ls.run_id} (${ls.event}) · ${fmtAge(ls.finished_ms, now)} · delay ${fmtDur((ls.execution_delay_s ?? NaN) * 1000)}` : "No successful workflow run in this ledger."),
    cell("Last failed execution", lf ? status(lf.status === "refused" ? "critical" : "warning", `${fmtTime(lf.finished_ms)} · ${lf.status}`) : status("good", "NONE"), lf ? `run ${lf.run_id} (${lf.event})${lf.problems.length ? ` · ${lf.problems[0]}` : ""}` : "No failed run recorded."),
    cell("Heartbeat", status(hl.heartbeat.level, hl.heartbeat.label), hl.heartbeat.detail),
    cell("Ledger sync", status(sync.commit ? (syncAge > 6 * 3600_000 && hl.state.label === "RUNNING" ? "warning" : "good") : "neutral", sync.commit ? `${String(sync.commit).slice(0, 7)} · ${fmtAge(sync.commit_time_ms, now)}` : "DIRECTORY"), sync.note),
    cell("Latest market data", status(md.last_run_stale && (md.last_run_stale.h4 || md.last_run_stale.m15) ? "warning" : lastPx ? "good" : "neutral", lastPx ? `${fmtTime(lastPx)} UTC` : NA), `4h rows ${fmtInt(md.h4_rows)} (${fmtInt(md.h4_forward_rows)} forward) · 15m rows ${fmtInt(md.m15_rows)}${md.last_run_clock ? ` · clock offset ${md.last_run_clock.offset_ms} ms` : ""}`),
    cell("Processing delay", pr.last_decision_delay_ms === null || pr.last_decision_delay_ms === undefined ? status("neutral", NA) : status(pr.last_decision_delay_ms > pr.window_minutes * 60000 ? "warning" : "good", fmtDur(pr.last_decision_delay_ms)), `Last decision record vs bar close · window ${pr.window_minutes} min · ${pr.late_decisions} late`),
    cell("Missing slots", cov ? status(cov.missed_count ? "serious" : "good", `${cov.missed_count} missed`) : status("neutral", NA), cov ? `${cov.expected} expected since first run · ${cov.timely} timely · ${cov.late_only} late only · ${cov.failed_runs} failed runs` : "No workflow run recorded, so no slot is expected yet."),
    cell("Fingerprint verification", status(fpLevel, fpLevel === "good" ? "MATCH" : fpLevel === "critical" ? "MISMATCH" : fpLevel === "warning" ? "CHECK" : NA), h("span", {}, "freeze ", h("code", {}, (fp.freeze || NA).slice(0, 16)), ` · dashboard env ${fp.dashboard_matches_freeze === null ? NA : fp.dashboard_matches_freeze ? "matches" : "differs"} · ${fp.step_runs_checked} step runs, ${fp.step_runs_mismatch} mismatched`)));
  const integ = hl.integrity;
  return [
    grid,
    h("div", { class: "grid g21" },
      panel("Recent errors", { flush: true, sub: "sanitised: secrets, tokens and URLs are redacted", right: `${hl.error_count}` }, hl.errors.length ? table([
        { key: "at_ms", label: "Time (UTC)", render: (r) => fmtTime(r.at_ms) }, { key: "source", label: "Source" }, { key: "kind", label: "Kind" },
        { key: "detail", label: "Detail", render: (r) => h("span", { class: "small", style: { fontFamily: "var(--mono)", whiteSpace: "pre-wrap", wordBreak: "break-word" } }, r.detail) },
      ], hl.errors, { initialSort: ["at_ms", -1], cls: "short" }) : h("div", { class: "panel-b" }, empty("No errors recorded."))),
      panel("Ledger integrity", {}, kv([
        ["Source", `${sync.source} · ${sync.kind}:${sync.target}`],
        ["Expected class", integ.expected], ["Test marker", integ.test_marker ? "present" : "absent"],
        ["Structural check", integ.structural_problems.length ? h("span", { class: "err" }, integ.structural_problems.join("; ")) : status("good", "PASS")],
        ["Record issues", integ.record_issue_count ? status(integ.record_issues.some((i) => i.severity === "error") ? "critical" : "warning", `${integ.record_issue_count}`) : status("good", "0")],
        ["Commit subject", sync.commit_subject || NA],
      ]), table([
        { key: "file", label: "File" }, { key: "lines", label: "Rows", num: true }, { key: "valid", label: "Valid", num: true },
        { key: "invalid", label: "Invalid", num: true, cls: (r) => (r.invalid ? "err" : "") }, { key: "duplicates", label: "Dup.", num: true, cls: (r) => (r.duplicates ? "err" : "") },
      ], Object.entries(integ.counts || {}).map(([file, c]) => ({ file, ...c })), { cls: "short" }), integ.record_issues.length ? table([
        { key: "file", label: "File" }, { key: "line", label: "Line", num: true }, { key: "severity", label: "Sev." }, { key: "message", label: "Message" },
      ], integ.record_issues, { cls: "short" }) : null)),
    panel("Workflow runs", { flush: true, sub: `${hl.workflow_runs.total} recorded (${hl.workflow_runs.ok} ok)${hl.workflow_runs.other_mode_rows ? ` · ${hl.workflow_runs.other_mode_rows} rows of the other mode hidden` : ""}` }, hl.recent_workflow_runs.length ? table([
      { key: "slot_close_ms", label: "Slot close (UTC)", render: (r) => fmtTime(r.slot_close_ms) },
      { key: "run_id", label: "Run", render: (r) => `${r.run_id}${r.run_attempt > 1 ? ` #${r.run_attempt}` : ""}` },
      { key: "event", label: "Event" },
      { key: "status", label: "Status", render: (r) => status(r.status === "ok" ? "good" : r.status === "refused" ? "critical" : "warning", r.status) },
      { key: "execution_delay_s", label: "Exec. delay", num: true, render: (r) => fmtDur((r.execution_delay_s ?? NaN) * 1000) },
      { key: "schedule_lag_s", label: "Sched. lag", num: true, render: (r) => fmtDur((r.schedule_lag_s ?? NaN) * 1000) },
      { key: "late", label: "Late", render: (r) => (r.late ? "yes" : "no") },
      { key: "missed_slots_since_last_run", label: "Missed before", num: true },
      { key: "fingerprint_ok", label: "Fingerprint", render: (r) => (r.fingerprint_ok === undefined || r.fingerprint_ok === null ? NA : r.fingerprint_ok ? "ok" : "MISMATCH") },
    ], hl.recent_workflow_runs, { initialSort: ["slot_close_ms", -1], cls: "short" }) : h("div", { class: "panel-b" }, empty("No workflow runs.", "The scheduled workflow has not run against this ledger."))),
    panel("Strategy step runs", { flush: true, sub: "runs.jsonl (frozen forward step)" }, hl.recent_step_runs.length ? table([
      { key: "run_at_ms", label: "Run at (UTC)", render: (r) => fmtTime(r.run_at_ms) },
      { key: "status", label: "Status" }, { key: "safety_mode", label: "Safety" },
      { key: "decisions_appended", label: "Decisions +", num: true }, { key: "h4_appended", label: "4h +", num: true }, { key: "m15_appended", label: "15m +", num: true },
      { key: "stale", label: "Stale", render: (r) => (r.stale ? "yes" : "no") },
      { key: "ws_messages", label: "Book msgs", num: true, render: (r) => fmtInt(r.ws_messages) },
      { key: "liquidity_ok", label: "Liquidity", render: (r) => (r.liquidity_ok === null || r.liquidity_ok === undefined ? NA : r.liquidity_ok ? "ok" : "veto") },
      { key: "position_after", label: "Position" },
      { key: "equity_mark", label: "Equity", num: true, render: (r) => fmtQuote(r.equity_mark) },
    ], hl.recent_step_runs, { initialSort: ["run_at_ms", -1], cls: "short" }) : h("div", { class: "panel-b" }, empty("No step runs."))),
  ];
}

// ---- data & methods
const FIELD_MAP = [
  ["Signal timestamp", "decisions.jsonl decision_at_ms (4h bar close); recorded_at_ms is when the step wrote it"],
  ["EMA-50 / EMA-200", "decisions.jsonl ema_fast / ema_slow (frozen EMA on 4h closes)"],
  ["Signal state / action", "decisions.jsonl state_long / action"],
  ["Processing delay", "decisions.jsonl record_delay_ms (recorded_at − bar close)"],
  ["Paper trade entry / exit", "fills.jsonl rows with status=filled, paired entry→exit in fill_id order"],
  ["Entry / exit time", "fills.jsonl executed_at_ms (the start of the step that simulated the fill)"],
  ["Entry / exit price", "fills.jsonl fill_price (book average + latency adjustment)"],
  ["Position size", "fills.jsonl qty (BTC)"],
  ["Fees", "fills.jsonl fee_quote (entry + exit)"],
  ["Net P&L", "exit quote_total − entry quote_total"],
  ["Gross P&L", "net P&L + fees"],
  ["Return %", "net P&L / entry quote_total (cash paid incl. fee)"],
  ["Open-position mark", "frozen forward/report.py paper_result() open_mark row"],
  ["Signal-ledger trades", "frozen backtest simulate_state() on forward 15m opens"],
  ["Historical trades", "frozen ema_state + simulate_state() on stored warm-up 4h candles"],
  ["Equity curves", "BacktestResult.equity of the frozen simulations (marked at bar close)"],
  ["Workflow runs, coverage", "ops.jsonl type=workflow_run; ops/forward_ci.py slot_coverage()"],
  ["Market data", "candles_4h.csv / candles_15m.csv; runs.jsonl data.*"],
  ["Risk gate", "paper_state.json risk; limits from freeze.json experiment_config.risk"],
  ["Fingerprint", "freeze.json fingerprint; ops.jsonl preflight; runs.jsonl fingerprint"],
];
const DEFS = [
  ["Win rate", "Closed trades with net P&L > 0, divided by all closed trades. Open positions are excluded. Breakeven trades count as not winning."],
  ["Profit factor", "Sum of net P&L of winning trades divided by the absolute sum of losing trades. Undefined (N/A) with no losing trade or no closed trade."],
  ["Net / gross P&L", "Realised P&L of closed trades after / before fees."],
  ["Average return per trade", "Mean of net return % over closed trades."],
  ["Expectancy", "Mean net P&L per closed trade, in USDT."],
  ["Payoff ratio", "Average winning P&L divided by the absolute average losing P&L."],
  ["Max drawdown", "Largest fall of marked equity from its running peak (the initial equity counts as a peak), in %."],
  ["Current drawdown", "Latest marked equity versus the running peak."],
  ["Exposure", "Share of the experiment window with an open position."],
  ["Daily / weekly P&L", "Change in marked equity per UTC day / ISO week; a mark at 00:00 closes the previous day."],
  ["Consecutive wins / losses", "Longest run of closed trades with net P&L > 0 / < 0, in exit order."],
  ["Date-range filter", "Trades are kept by exit time (open trades by entry time). Equity is clipped to the range and drawdown is measured against the peak inside it. With no filter the server's figures are shown unchanged."],
];

function pageData() {
  const b = st.bundle, fz = b.freeze || {};
  return [
    h("div", { class: "grid g21" },
      panel("Data availability", { flush: true, sub: "every figure the data cannot support is N/A with its reason" }, table([
        { key: "item", label: "Figure" },
        { key: "available", label: "Status", render: (r) => status(r.available ? "good" : "neutral", r.available ? "AVAILABLE" : "N/A") },
        { key: "source", label: "Source", render: (r) => h("span", { class: "small" }, r.source) },
        { key: "reason", label: "Reason", render: (r) => h("span", { class: "note" }, r.reason || "") },
      ], b.availability, { cls: "free" })),
      panel("Record classes", {}, h("dl", { class: "defs" },
        h("dt", {}, classPill("forward"), " Forward"), h("dd", {}, "Written by the forward experiment on the production ledger after the forward start. The only records that count as evidence."),
        h("dt", {}, classPill("test"), " Test ledger"), h("dd", {}, "Same record types written by workflow infrastructure tests (TEST_LEDGER marker). Classified by the marker, never by the provenance field, because the frozen step writes provenance \"forward\" in both ledgers."),
        h("dt", {}, classPill("historical"), " Historical reconstruction"), h("dd", {}, `The frozen rule replayed on stored warm-up candles, starting at bar ${b.historical.seed_bars ?? NA} of the stored history, once the EMA-200 seed weighs < 0.1%. In-sample and simulated; timestamps are bar times, not records.`),
        h("dt", {}, pill("open", "open"), " Simulated open / closed"), h("dd", {}, "Open trades have no exit and no realised P&L; their unrealised value is marked at the latest bar."),
        h("dt", {}, "Signals without trades"), h("dd", {}, "Every 4h decision is a signal; a trade exists only when an entry order was filled. Hold and no-trade decisions never create trades.")))),
    panel("Field mapping", { flush: true }, table([{ key: 0, label: "Dashboard field" }, { key: 1, label: "Ledger source", render: (r) => h("span", { class: "small" }, r[1]) }], FIELD_MAP, { cls: "free" })),
    h("div", { class: "grid g2" },
      panel("Metric definitions", {}, h("dl", { class: "defs" }, DEFS.map(([k, d]) => [h("dt", {}, k), h("dd", {}, d)]))),
      panel("Freeze record", { sub: "freeze.json - read only" }, kv([
        ["Strategy", `${fz.strategy ?? NA} v${fz.strategy_version ?? NA}`],
        ["Frozen commit", h("code", {}, fz.git_commit || NA)],
        ["Fingerprint", h("code", { style: { wordBreak: "break-all" } }, fz.fingerprint || NA)],
        ["Dashboard environment", b.config.dashboard_fingerprint ? (b.config.dashboard_fingerprint === fz.fingerprint ? status("good", "MATCHES FREEZE") : status("warning", "DIFFERS")) : NA],
        ["Frozen at", `${fmtTime(fz.frozen_at_ms)} UTC`],
        ["Warm-up start", `${fmtTime(fz.warmup_start_ms)} UTC`],
        ["Forward start", `${fmtTime(fz.forward_start_ms)} UTC`],
        ["Initial equity", `${fmtQuote(fz.initial_equity_quote)} USDT (${fz.sizing?.initial_capital ?? NA} ${fz.sizing?.initial_capital_currency ?? ""} at ${fz.sizing?.mxn_per_quote ?? NA})`],
        ["Market", fz.market ? `${fz.market.symbol ?? ""} ${fz.market.exchange ?? ""}`.trim() || JSON.stringify(fz.market) : NA],
        ["Fees", fz.costs ? `taker ${fz.costs.taker_fee_bps ?? fz.costs.fee_bps ?? NA} bps` : NA],
        ["Source", `${b.source.label}`],
      ]))),
  ];
}

// ------------------------------------------------------------------ render
function render() {
  const r = route();
  const c = $("content");
  if (st.error && !st.bundle) { renderChrome(r); c.replaceChildren(banner("critical", "Could not load the ledger.", st.error)); return; }
  if (!st.bundle) return;
  renderChrome(r);
  const b = st.bundle;
  if (!b.available) { c.replaceChildren(banner("critical", "Source unavailable.", b.error || "The ledger source could not be read."), panel("Sources", { flush: true }, table([{ key: "label", label: "Source" }, { key: "available", label: "Available", render: (x) => (x.available ? "yes" : "no") }, { key: "error", label: "Error" }], st.sources))); return; }
  const pages = { overview: pageOverview, signals: pageSignals, trades: pageTrades, trade: () => pageTrade(r.arg), performance: pagePerformance, risk: pageRisk, health: pageHealth, data: pageData };
  let body;
  try { body = pages[r.page](); } catch (e) { body = [banner("critical", "Render error.", String(e && e.message))]; console.error(e); }
  if (st.error) body.unshift(banner("warning", "Refresh failed.", `${st.error} - showing the last loaded snapshot.`));
  c.replaceChildren(...banners(r), ...[body].flat().filter(Boolean));
}

function initTheme() {
  const t = localStorage.getItem("cq.theme") || "dark";
  document.documentElement.dataset.theme = t;
  $("theme").textContent = t === "dark" ? "Light" : "Dark";
  $("theme").addEventListener("click", () => {
    const n = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = n;
    localStorage.setItem("cq.theme", n);
    $("theme").textContent = n === "dark" ? "Light" : "Dark";
    render();
  });
}

async function main() {
  initTheme();
  const q = new URLSearchParams(location.search);
  if (q.get("scope") === "historical") st.scope = "historical";
  if (q.get("ledger") === "signal") st.ledger = "signal";
  window.addEventListener("hashchange", () => { render(); $("content").focus({ preventScroll: true }); window.scrollTo(0, 0); });
  $("source").addEventListener("change", (e) => { st.source = e.target.value; localStorage.setItem("cq.source", st.source); st.bundle = null; loadBundle(); });
  $("reload").addEventListener("click", () => loadBundle());
  try {
    await loadSources();
    if (q.get("source") && st.sources.some((s) => s.id === q.get("source"))) { st.source = q.get("source"); $("source").value = st.source; }
  } catch (e) { st.error = e.message; render(); return; }
  await loadBundle();
  setInterval(poll, POLL_MS);
}

main();
