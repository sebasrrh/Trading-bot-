# Phase 6 - Operating the forward experiment on GitHub Actions

This document covers **operations only**: scheduling, persistence, monitoring, recovery
and launch. The experiment itself (strategy, costs, gates, metrics, evaluation rule) is
fixed by [FORWARD_PROTOCOL.md](FORWARD_PROTOCOL.md) and the freeze. Nothing here
changes it, and no file listed here is part of the experiment fingerprint.

## 1. Components

| Piece | Where | Role |
|---|---|---|
| Workflow | `.github/workflows/forward-step.yml` | Trigger, runner, Python, concurrency, alerts |
| Driver | `cryptoquant/ops/forward_ci.py` | Preflight, frozen step with bounded retries, ledger verification, ops record, commit, push |
| Dependency lock | `cryptoquant/ops/requirements-forward.lock` | Exact runtime library versions of the freeze environment (Python 3.13), installed `--no-deps` |
| Production ledger | branch **`forward-ledger`**, directory `cryptoquant/forward_ledger/` | The only authoritative forward record |
| Test ledger | branch **`forward-ledger-test`** (contains `forward_ledger/TEST_LEDGER`) | Infrastructure tests only. Never merged, never reported as forward evidence |

The `forward_ledger/` directory on the development branch is a snapshot from the day of
the freeze. After launch, only `forward-ledger` is authoritative.

## 2. Pinned identity of the experiment

| | Value |
|---|---|
| Frozen commit | `b5e4af58912319d3db6790ab47ac454f7a371561` |
| Fingerprint | `0d54faedab800c3aad506eb8edbc1107470e5be6f6736f677ec50f185fd85fe9` |
| Forward start (unchanged) | 2026-12-15 08:00 UTC |

Both values are pinned in the workflow. Every run checks them before the frozen step is
allowed to start:

1. `freeze.json` names the pinned commit and fingerprint.
2. `src/`, `config/` and `pyproject.toml` on the ledger branch are byte-identical to the
   frozen commit (`git diff`), with nothing uncommitted or untracked.
3. The installed package is this checkout, and the fingerprint it recomputes equals
   `freeze.json`.
4. The safety gate reports PAPER mode. `LIVE_TRADING_ENABLED` is false and no exchange
   credential is present.
5. The committed ledger parses.

If any check fails, the run is **refused**: the step does not run, the refusal is
recorded, and an alert is raised. `forward-step` then performs its own fingerprint
check, independently of the driver.

## 3. Schedule and switches

- The cron is `5 0,4,8,12,16,20 * * *`, all times UTC: 5 minutes after each 4h close.
- GitHub documents that scheduled runs can be delayed under load, and that queued jobs
  can be dropped at peak times.
- The frozen step still enforces the protocol's 60-minute execution window. A run that
  starts more than 60 minutes after its 4h close cannot fill a paper order for that
  decision: the step records `no_run_within_delay`. The driver flags the run `late`.

A production run needs **all three** of these conditions:

1. **The workflow file is on the default branch (`main`).** GitHub only runs scheduled
   and dispatched workflows from there. Until launch the file exists only on the
   development and ledger branches.
2. **The repository variable `FORWARD_EXPERIMENT_ENABLED` is exactly `true`.**
   Otherwise the job is skipped and uses no runner time.
3. **Every preflight check in section 2 passes.**

## 4. Persistence: how no record is lost or rewritten

Each run follows the same sequence:

1. Check out the ledger branch with full history on a fresh runner. This restores the
   previous state: candles, decisions, fills, runs, events and `paper_state.json`.
2. Run the frozen step, at most 3 attempts. An attempt that is killed or fails is
   followed by a ledger check; if a partial write made the ledger invalid, it is restored
   to the committed state before the next attempt. A fingerprint refusal (exit 3) is
   never retried.
3. **Verify** the working ledger against the committed one:
   - every JSONL/CSV file must be a byte-prefix extension of its committed version, so
     no committed record can be changed or removed;
   - `freeze.json` must be unchanged;
   - every line must parse, and lines must be newline-terminated;
   - decisions and fills must be unique and increasing;
   - candles must be strictly increasing.

   A failing ledger is discarded, the committed one restored, and the run recorded as
   `discarded_invalid`.
4. Append one `ops.jsonl` row describing the workflow run (section 6).
5. Commit only `forward_ledger/` and the generated reports, as `github-actions[bot]`, and
   push **without force**:
   - A transient push error is retried 4 times with backoff.
   - If the remote branch moved, the run stops without pushing: no force, no automatic
     merge of ledger files. The ledger is uploaded as a 7-day artifact for manual
     reconciliation.
6. Concurrency group `forward-production` with `cancel-in-progress: false` keeps a
   running job from being cancelled or overlapped. GitHub keeps at most one pending
   run; an older pending run is cancelled and replaced. Pushes made with the workflow
   token do not trigger other workflows.

The step is idempotent: re-running it for the same state appends no duplicate candles,
decisions or fills, as shown by tests and by the duplicate-execution rehearsal. A paper
fill recorded before an interruption but not yet applied to `paper_state.json` is
recovered on the next run, not repeated.

## 5. Failure handling

| Situation | What happens |
|---|---|
| Run fails (all attempts) | Nothing invalid is pushed. A `failed` ops row is pushed; the job fails and raises an alert. The next slot continues from the last good state. |
| Runner killed or job timed out (25 min) | Nothing from that run is pushed; the committed ledger is untouched. The working ledger is kept as an artifact. The next run recovers. |
| Missed or dropped schedule | No run means nothing is fabricated. The next run records `missed_slots_since_last_run` and raises an alert. Missed slots are listed in the ops report. The decisions for those bars are recorded late, with their real delay. No paper fill is backdated. |
| Missed candles (runner or exchange outage) | Each run re-fetches from 6 bars before the last stored bar to now, paginated, so any backlog is filled. Exchange-side gaps and revisions are recorded as events. |
| Binance unreachable | The attempt fails and is retried twice with 45 s waits. If all attempts fail, the run is recorded as `failed` and the next slot catches up. |
| WebSocket or book failure | The step records the observation error. An order needing it is rejected (`no_observation:`) or, for an exit, deferred. |
| GitHub unavailable | The schedule may not fire at all (missed slot), or the push may fail (artifact kept, alert raised). |
| Duplicate execution (re-run, manual dispatch) | Serialised by the concurrency group. The step is idempotent, and orders follow the 60-minute rule. |
| Fingerprint or code mismatch | Refused before the step, and again by the step. Recorded and alerted. The experiment cannot resume until the frozen code is restored. |

## 6. Records and monitoring

Each `ops.jsonl` row records:

- **Run identity:** run id, attempt, event, workflow sha.
- **Runner:** image, Python version.
- **Timing:**
  - when GitHub queued and started the run;
  - script start and end;
  - the 4h slot served and the schedule lag;
  - execution delay after the close;
  - the `late` flag;
  - `missed_slots_since_last_run`.
- **Preflight:** results, including the recomputed fingerprint and whether the frozen
  paths are identical.
- **Attempts:** each with exit code, duration and a summary: decisions appended, paper
  order and reasons, liquidity verdict, WebSocket counters, data flags.
- **Outcome:** rows appended per file, discards, final status.

**Alerts.** A failure, refusal, cancellation or missed slot comments on one open issue,
"Forward experiment alert", created if none is open. GitHub also emails the cron's
last editor about failed scheduled runs.

**Reports.** Every job writes a summary on the run page. The run for the Monday 00:00 UTC
slot also regenerates:

- `docs/FORWARD_REPORT.md`, from the frozen `forward-report`: decisions, performance against
  buy-and-hold and no-trade, execution accuracy, data quality and WebSocket reliability.
- `docs/FORWARD_OPS_REPORT.md`, from the driver: successful, late and missed executions,
  durations, schedule lag, fingerprint verification, signal counts, paper fills, rejected
  orders by reason, data coverage.

Both reports are committed to `forward-ledger`.

## 7. Pre-launch test results (2026-12-15, GitHub-hosted `ubuntu-24.04` runners)

The infrastructure was tested on `forward-ledger-test` with 13 workflow runs that
pushed, plus one cancelled run, image `20261129.29.1`, Python 3.13.18. The production
branch `forward-ledger` was not touched: it is still `40e69bb`.

| Test | Run | Outcome |
|---|---|---|
| Fresh runner, restore, step, save, push (`normal`) | 49469218072 | ok; ledger committed by `github-actions[bot]` |
| Duplicate execution (`duplicate`) | 49469676704 | ok; the second step in the same job added no candles |
| Interrupted step (`interrupt`, SIGKILL after 40 s) | 49470258876 | ok; ledger valid; the retry succeeded |
| Truncated write (`corrupt`) | 49470788729 | Discarded, committed ledger restored, alert raised |
| Rewrite of a committed record (`rewrite`) | 49471135633 | Discarded by the append-only rule, alert raised |
| Changed parameter (`fingerprint`) | 49471472440 | Refused by the preflight; the step also refused (exit 3) |
| Edited frozen source on the runner (`tamper`) | 49471624757 | Refused (code diff, untracked change and fingerprint); the step also refused |
| Network down for the first attempt (`netflaky`) | 49471762761 | ok on the second attempt |
| Network down for all attempts (`netfail`) | 49472328033 | `failed` recorded and pushed, alert raised |
| Recovery after the failure | 49472876316 | ok |
| Two runs queued together | 49473357420, 49473362740 | Serialised: the second started 3 s after the first ended; both ok |
| Job cancelled mid-step (runner loss) | 49474009638 | Nothing pushed, ledger artifact kept (85 KB, 7 days), alert raised |
| Recovery after the cancellation | 49474300186 | ok |

Across those runs:

- **Integrity:** all 29 ledger commits on the test branch were checked pairwise for
  append-only growth, with **0 violations**. The final ledger has no structural
  problems and no duplicate candles.
- **Binance:** REST was reachable from the runners, with clock offset about 1 ms and a
  round trip of about 110 ms.
- **Book observation:** every one of the 11 completed observations ran the full 90 s,
  with 14,942-35,467 WebSocket messages each, the book synced, no sequence gaps and no
  corruption. The liquidity gate passed 10 of 11 observations; 1 was a genuine
  `volatile_book` veto.
- **Timing:**
  - The frozen step took 97-103 s; the median was 100.7 s.
  - The whole job took about 2 min 10 s to 2 min 35 s; the duplicate test took 4 min 9 s.
  - Installing the pinned dependencies took about 31 s.
- **Billing:** the run-timing API reported `billable: 0 ms` for every run.
- **Not testable before launch:**
  - These runs happened more than 60 minutes after the 04:00 slot, so all were
    correctly flagged `late`.
  - No forward 4h bar had closed yet, so no decision or paper order was involved.
  - Duplicate protection for decisions and fills is covered by the offline tests
    (`tests/test_forward.py`).
  - Missed-slot counting is covered by `tests/test_forward_ci.py`, because it needs gaps
    of hours.

## 8. Cost

- **Runner time:** a measured job takes 2 min 10 s to 2 min 35 s. GitHub rounds each
  job up to whole minutes, so that is 3 billable-equivalent minutes. At 6 runs a day,
  about 183 a month, that is about **550 runner-minutes a month**, about 1,650 over
  12 weeks. Weekly report runs add a few seconds.
- **Price:** the repository is **public**, and GitHub states that standard GitHub-hosted
  runners are free in public repositories. The cost is therefore **$0**. For comparison
  only: a private repository would draw about $4 a month at the documented $0.006 per
  Linux minute, which is less than the GitHub Free included amount.
- **Usage limits:** each job has a 25-minute timeout. Skipped jobs use no minutes.
  Artifacts are uploaded only on failure, kept 7 days, and are a few hundred KB. The pip
  cache counts against the separate 10 GB cache allowance.
- **Public repository:** the ledger, reports and run logs are publicly visible. No
  secret is used or stored.

## 9. Launch (only after the owner's explicit approval)

1. **Protect the ledger branch.** In Settings > Rules > Rulesets, create a branch
   ruleset targeting `forward-ledger` with "Restrict deletions" and "Block force
   pushes". Do not require pull requests, because the workflow pushes directly.
2. **Allow write access.** In Settings > Actions > General, keep Actions enabled. Under
   "Workflow permissions", allow write access, or rely on the workflow's explicit
   `permissions:` block if your settings permit it.
3. **Enable the switch.** In Settings > Secrets and variables > Actions > Variables,
   create the repository variable `FORWARD_EXPERIMENT_ENABLED` = `true`.
4. **Put the workflow on `main`.** Add `.github/workflows/forward-step.yml` to `main`,
   byte-identical to the copy on `forward-ledger` (tested at commit `40e69bb`). For
   example, on GitHub open the file on branch `forward-ledger`, copy its raw content,
   then on `main` use Add file > Create new file with the same path. Make this commit yourself (or merge
   it yourself), so GitHub sends you the failure emails for scheduled runs.
5. **Optional: run it once now.** Actions > "Forward experiment (paper only)" > Run
   workflow, on `main`. Otherwise the first run is the next `:05` slot.
6. **Check the first run.** Open its summary and confirm all of these:
   - status `ok`;
   - fingerprint verified;
   - a new commit on `forward-ledger`.

**Effect of a late launch.** The forward start stays 2026-12-15 08:00 UTC. The first
production run records every 4h decision since then, with its true recording delay. No
paper order can be backdated: those decisions show as untimely in the coverage figures.

**Stop or pause.** Set `FORWARD_EXPERIMENT_ENABLED` to anything but `true` (takes effect
immediately), or disable the workflow in the Actions tab. Resuming continues the same
ledger.

**60-day inactivity rule.** GitHub disables scheduled workflows in public repositories
after 60 days without repository activity, and 12 weeks is longer than that. Check the
Actions tab around week 7. If the workflow was disabled, re-enable it, or make any
commit to `main`. A disabled workflow cannot alert, so this check is manual.

## 10. Testing the infrastructure

Push a change to `cryptoquant/ops/TEST_SCENARIO` on `forward-ledger-test`. The workflow
then runs in test mode, against that branch only. The scenarios are test-only fault
injections, ignored in production mode:

| Scenario | Fault injected | Expected outcome |
|---|---|---|
| `normal` | none | Status `ok`, ledger pushed |
| `duplicate` | the step runs twice in one job | No duplicate records |
| `interrupt` | the first attempt is SIGKILLed after 40 s | The retry succeeds and the ledger stays valid |
| `corrupt` | a truncated line is appended after the step | Detected, the run discarded, the committed ledger restored, alert raised |
| `rewrite` | an already committed record is edited after the step | Detected by the append-only rule, the run discarded, alert raised |
| `fingerprint` | a config override changes a parameter | Refused by the preflight and by the step |
| `tamper` | a frozen source file is edited on the runner | Refused |
| `netflaky` | no network on the first attempt | The retry succeeds |
| `netfail` | no network on every attempt | Status `failed`, alert raised, the next run recovers |
