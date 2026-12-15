# CryptoQuant dashboard (Phase 7)

The dashboard is a read-only view of the forward experiment. It reads the ledger and
computes figures with the frozen report functions. It never writes a ledger file, submits
an order, loads an exchange credential or changes the experiment.

## 1. Installation

You need nothing beyond the project's existing environment: Python 3.12+ with
`cryptoquant` installed as described in the README. The dashboard uses only the Python
standard library, the project itself and a browser. It adds no dependency to the strategy
environment.

The `dashboard` extra in `pyproject.toml` (Streamlit, Plotly) is not used. Installing it
would change nothing here.

## 2. Startup

```bash
cd cryptoquant
python -m cqdash                       # http://127.0.0.1:8765
```

| Option | Meaning |
|---|---|
| `--port 8765` | Listening port. |
| `--host 127.0.0.1` | Listening address. Loopback is the default. Another address prints a warning, because the ledger becomes visible to the network. |
| `--source id=git:REF[@production\|test\|snapshot]` | A ledger at a git ref. Repeatable. |
| `--source id=dir:PATH[@...]` | A ledger in a directory. Repeatable. |
| `--fetch-every SECONDS` | Run `git fetch` of the git sources this often. The minimum is 60 and the default is off. |
| `--allow-host NAME` | An extra accepted `Host` header, for example behind an SSH tunnel. |

The default sources are:

* `production`: `origin/forward-ledger`;
* `test`: `origin/forward-ledger-test`;
* `snapshot`: the committed freeze snapshot `cryptoquant/forward_ledger`.

## 3. Architecture

```
git ref / directory ──► sources.py ──► read-only temp copy ──► records.py (validate)
                                                         │
                      frozen src/cryptoquant (unchanged) ─┤
                      ops/forward_ci.py (read-only use)  ─┤
                                                         ▼
                               analytics.py + health.py ──► bundle.py ──► server.py (GET only)
                                                                              │
                                     static/ (index.html, app.js, ui.js, charts.js, metrics.js)
```

| Module | Role |
|---|---|
| `cqdash/sources.py` | Reads ledger sources. Git refs are read with `rev-parse`, `ls-tree`, `cat-file` and `log` only, so the worktree, the index and the refs are never touched. Directories are read only. Only record files are copied, into a fresh temporary directory set read-only. A snapshot is reused while its signature (commit SHA or content hash) is unchanged. |
| `cqdash/records.py` | Validates every JSONL row and CSV candle: types, enums, non-finite values, duplicates, order and truncated last lines. Nothing is repaired. Each bad row is reported with its file and line. |
| `cqdash/analytics.py` | Builds trades and computes metrics through the frozen functions: `forward/report.py` (`build`, `paper_result`, `_arrays`, `_sizing`, `_flat`), `backtest/engine.py` (`simulate_state`, `FillCosts`) and `forward/frozen.py` (`ema_state`, `state_on_15m`). |
| `cqdash/health.py` | Computes the experiment state, workflow runs, slot coverage (via `ops/forward_ci.py` `slot_coverage` and `ledger_problems`), fingerprints and sanitised errors. |
| `cqdash/bundle.py` | Assembles one JSON document per snapshot. Every record carries a `record_class`. |
| `cqdash/server.py` | Stdlib `ThreadingHTTPServer`. Details below. |
| `cqdash/static/` | Vanilla JS and hand-written SVG charts. There is no library and no external request. Data reaches the DOM only as text, never as HTML. |

`server.py` accepts GET and HEAD only; any other method gets 405. It also enforces:

* an allow-list of `Host` headers;
* an allow-list of static files;
* a strict Content-Security-Policy (`'self'` only);
* `no-store` on the API;
* a fixed set of source ids;
* error responses without tracebacks.

**Why the package lives outside `src/`.** The production preflight refuses to run when
`src/`, `config/` or `pyproject.toml` differ from the frozen commit. The dashboard is kept
in `cryptoquant/cqdash/` so it cannot change the fingerprint. The frozen placeholder
`src/cryptoquant/dashboard/` is left untouched.

API endpoints (all GET):

| Endpoint | Returns |
|---|---|
| `/api/v1/sources` | The configured sources, with their availability and signatures. |
| `/api/v1/meta?source=ID` | The current signature. The UI polls this every 60 s and reloads when it changes. |
| `/api/v1/bundle?source=ID` | The full dashboard document. |

## 4. Data sources and field mapping

The ledger schema is in `docs/FORWARD_OPERATIONS.md`. Each dashboard field comes from:

| Dashboard field | Ledger source |
|---|---|
| Signal time, state, action | `decisions.jsonl`: `decision_at_ms` (4h bar close), `state_long`, `action` |
| EMA-50 / EMA-200 | `decisions.jsonl`: `ema_fast`, `ema_slow` |
| Processing delay | `decisions.jsonl`: `record_delay_ms` (recorded time minus bar close) |
| Signal validity | timely if `record_delay_ms` ≤ the execution window (60 min), else expired |
| Paper trade | `fills.jsonl` rows with `status=filled`, paired entry→exit in `fill_id` order |
| Entry/exit time | `executed_at_ms`, the start of the step that simulated the fill |
| Entry/exit price, size | `fill_price`, `qty` |
| Fees | `fee_quote` of the entry plus the exit |
| Net P&L | exit `quote_total` − entry `quote_total` |
| Gross P&L | net P&L + fees |
| Return % | net P&L / entry `quote_total` |
| Open-position mark | the `open_mark` row of the frozen `paper_result` |
| Rejected orders | `fills.jsonl` rows with `status=rejected`, with their `reasons` |
| Signal-ledger trades | frozen `simulate_state` on forward 15m opens |
| Equity curves (paper, signal, buy-and-hold, no-trade) | the frozen simulations, as `report.build` computes them |
| Workflow runs, coverage, failures | `ops.jsonl` rows with `type=workflow_run` |
| Market data freshness | `candles_*.csv`; `runs.jsonl` `data.*` |
| Risk gate | `paper_state.json` `risk`; limits from `freeze.json` `experiment_config.risk` |
| Fingerprint | `freeze.json`; `ops.jsonl` `preflight`; `runs.jsonl` `fingerprint`; recomputed from the dashboard's own environment |
| Official verdict | frozen `forward/report.py` `build()` → `evaluation` |

The Data & Methods page shows this table and the availability list from the live bundle.

## 5. Record classes: historical vs forward vs test

| Class | Meaning |
|---|---|
| **Forward** | Written by the forward experiment on the production ledger. Only these records are evidence. |
| **Test ledger** | Written by workflow infrastructure tests. The class comes from the `TEST_LEDGER` marker, never from row `provenance`, because the frozen step writes `provenance=forward` on the test branch too. A production source carrying the marker is still shown as test data. |
| **Historical reconstruction** | The frozen rule replayed on the stored warm-up 4h candles. See below. |
| **Simulated open / closed** | An open trade has no exit time, exit price or realised P&L. Its value is shown as unrealised, at the latest mark. |
| **Signals without trades** | Every 4h decision is a signal. A trade exists only when an entry was filled. |

The historical reconstruction starts once the EMA-200 seed weighs less than 0.1%: 691
bars after the seed, which is bar 890 of the stored history. Entries and exits use the
next 4h open, which equals the first 15m open after the 4h close. This was verified on
120 of 120 Binance bars and on the ledger.

The historical reconstruction is in-sample and simulated. It is shown only under the
"Historical recon." scope, with a banner, and is never presented as live or forward.

## 6. Metric definitions

Trade metrics count closed trades only.

| Metric | Definition |
|---|---|
| Win rate | Closed trades with net P&L > 0, divided by closed trades. Breakeven trades do not count as wins. |
| Profit factor | Σ winning net P&L ÷ \|Σ losing net P&L\|. N/A when there is no losing trade or no closed trade. |
| Net / gross P&L | Realised P&L of closed trades, after / before fees. |
| Average return per trade | Mean net return % of closed trades. |
| Expectancy | Mean net P&L per closed trade, in USDT. |
| Avg win / avg loss, payoff | Means of winning / losing net P&L. Payoff = avg win ÷ \|avg loss\|. |
| Consecutive wins / losses | Longest run of closed trades with net P&L > 0 / < 0, in exit order. |
| Max drawdown | Largest fall of marked equity from its running peak. The initial equity counts as a peak. |
| Official report figures | The Performance page shows `forward/report.py` `build()` as is. Its drawdown, Sharpe and exposure come from `backtest/metrics.py` and use daily equity, so its drawdown can differ from the dashboard's intraday drawdown. The official verdict is always the frozen report's. |
| Current drawdown | Latest marked equity versus the running peak. |
| Exposure | Share of the window with an open position. It is computed on the full window only. |
| Daily / weekly P&L | Change in marked equity per UTC day / ISO week. A mark at 00:00 closes the previous day. |
| Date-range filter | Trades are kept by exit time (open trades by entry time). Equity is clipped to the range, and drawdown is measured against the peak inside the range. `static/metrics.js` uses the same definitions, and a test checks it against Python. With no filter, the server's numbers are shown unchanged. |

## 7. Limitations (shown as N/A, never as zero)

| Figure | Why it is N/A |
|---|---|
| SHORT trades | The protocol is long/flat only. |
| Signal confidence | The frozen rule is a binary EMA state and produces no confidence. |
| Risk/reward, R multiples | There is no stop or target, so R is undefined. The return distribution is shown instead. |
| By asset / by timeframe | The protocol has one asset (BTC/USDT) and one timeframe (4h). One row is shown, with that note. |
| Heartbeat state | It is not written to the ledger. It lives in the external monitor, whose URL is a secret the dashboard never reads. |
| Paper fills | They cannot be replayed from the book, because only book summaries are stored. |
| Data freshness | Git sources show the last fetched state of a ref, not the remote's latest. |

## 8. How new trades appear

Each workflow run commits its records to `forward-ledger`.

1. After `git fetch origin forward-ledger` (or with `--fetch-every`), the ref moves.
2. The source's signature changes, and `/api/v1/meta` reports the new signature.
3. The open page reloads within 60 s.

Nothing in the dashboard needs changing when records are added.

## 9. Troubleshooting sync

| Symptom | Fix |
|---|---|
| "Source unavailable … invalid ref" | The ref is not fetched in this clone. Run `git fetch origin forward-ledger:refs/remotes/origin/forward-ledger` (same for `forward-ledger-test`). |
| The data looks old | Check the System Health "Ledger sync" cell (commit and age). Fetch again or start with `--fetch-every 300`. |
| "Record issues" > 0 | Open System Health → Ledger integrity. Every bad row is listed with file and line. The dashboard never repairs it. Investigate with `ops/forward_ci.py`, then the ledger's own checks. |
| "frozen candle loader refused the data" | Duplicate or disordered candles. Forward figures are withheld rather than computed on bad data. |
| 403 "host not allowed" | You are reaching the dashboard through another hostname. Add `--allow-host NAME`. |

## 10. Read-only guarantees

* Sources are read with read-only git plumbing or plain reads. The dashboard works on a
  temporary read-only copy.
* The server accepts GET and HEAD only.
* No exchange client is constructed, no credential is loaded, and live trading is not
  reachable. The config is loaded with only `PAPER_TRADING=true` and
  `LIVE_TRADING_ENABLED=false`.
* Error text is sanitised: URLs, tokens and `key=value` secrets are redacted.

`tests/test_cqdash.py` checks:

* that ledger hashes and mtimes are unchanged after serving;
* that snapshots carry no write bits;
* that a git source leaves the worktree and HEAD unchanged;
* that POST, PUT, DELETE and PATCH get 405;
* the Host check;
* source validation;
* a static guard that no dashboard module writes outside its temporary copy.
