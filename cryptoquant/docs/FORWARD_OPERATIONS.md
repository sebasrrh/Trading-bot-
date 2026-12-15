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
| Heartbeat (optional) | repository secret `FORWARD_HEARTBEAT_URL` | External dead-man's switch: each production run pings it; silence means no run |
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
- **Is the window achievable?** The step decides about 2.2 min after the job starts:
  checkout, Python and the pinned install take about 35 s, and the preflight runs before
  the step's decision. The 90 s book observation comes after the decision time. A run
  therefore stays inside the window if GitHub starts it no more than about 57 minutes
  after the cron time, which is 62 minutes after the close.
  - `:05` avoids the documented top-of-hour peak.
  - This repository has no scheduled-run history, so the real lag cannot be measured
    before launch. Every run records `schedule_lag_s`, and the ops report shows its
    median and maximum.
  - A **dropped** run, not a slow one, is the realistic risk: it costs that decision's
    order.
  - If the first two weeks show dropped or late runs, a backup cron slot (for example
    `35 0,4,8,12,16,20 * * *`) can be added as an operations-only change outside the
    fingerprint. The step is idempotent, so a second run in a slot adds no records. This
    needs the owner's approval.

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

**Alerts.** There are three channels:

1. **Issue alert.** A failure, refusal, cancellation or missed slot comments on one
   open issue, "Forward experiment alert", created if none is open.
2. **GitHub email.** GitHub emails failed scheduled runs to the user who created the
   workflow. If the workflow is later re-enabled, the emails go to whoever re-enabled it.
3. **Heartbeat.** Each production run pings `FORWARD_HEARTBEAT_URL`.
   - The success ping is sent only if the run step **succeeded**: the frozen step
     returned `ok` **and** the ledger commit was pushed.
   - Every other result pings `<url>/fail`: retries exhausted, refusal, discarded ledger,
     push failure, an earlier step failing, cancellation or timeout.
   - A missing secret raises a "Heartbeat not configured" warning; the job still
     passes. A non-https value raises an error annotation and sends no ping.
   - Test mode never pings; it only reports whether the secret is set.
   - The URL is never printed. Use, for example, a healthchecks.io check with a 4 h
   period and 1 h grace. This is the only channel that detects **absence**: the 60-day
   auto-disable, a dropped schedule, an Actions outage, or the switch being turned off.
   A disabled workflow cannot raise an issue or send a failure email.

**Reports.** Every job writes a summary on the run page. The run for the Monday 00:00 UTC
slot also regenerates the reports below. If that run is dropped or fails, the next
scheduled run catches up: a report is due whenever none succeeded in the last 7 days.
The first scheduled run after launch therefore also writes one.

- `docs/FORWARD_REPORT.md`, from the frozen `forward-report`: decisions, performance against
  buy-and-hold and no-trade, execution accuracy, data quality and WebSocket reliability.
- `docs/FORWARD_OPS_REPORT.md`, from the driver: successful, late and missed executions,
  durations, schedule lag, fingerprint verification, signal counts, paper fills, rejected
  orders by reason, data coverage.

Both reports are committed to `forward-ledger`.

## 7. Pre-launch test results (2026-12-15, GitHub-hosted `ubuntu-24.04` runners)

The infrastructure was tested on `forward-ledger-test` with 13 workflow runs that
pushed, plus one cancelled run, image `20261129.29.1`, Python 3.13.18. No workflow run
wrote to the production branch `forward-ledger`. Before the launch it was fast-forwarded,
without force, from the infrastructure commit `40e69bb` to the re-tested version. Its
ledger is still the freeze-day snapshot.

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

**Re-test after the infrastructure update (commits `1c77067`, `56be6aa`).** The
heartbeat, the weekly catch-up and Node 24 actions (`checkout@v5`, `setup-python@v6`,
`upload-artifact@v6`) were added and then re-tested on runners:

| Test | Run | Outcome |
|---|---|---|
| Forced weekly report (`report`) | 49476076959 | ok; `FORWARD_REPORT.md` and `FORWARD_OPS_REPORT.md` generated and committed |
| Truncated write (`corrupt`) | 49476437946 | Discarded, alert raised. `upload-artifact@v5` still targeted Node 20, so it was upgraded to v6 |
| Normal | 49476802981 | ok |
| Truncated write (`corrupt`), `upload-artifact@v6` | 49477785328 | Discarded, artifact kept (86 KB), alert raised, **no deprecation warning** |

The heartbeat step's shell logic was tested locally in three cases: `ok` pings the URL,
any other status pings `/fail`, and the step is skipped when no secret is set. In test
mode the step is skipped by design. The test alert issues #1-#3 were closed.

**Heartbeat verification (2026-12-15).**

- Offline tests run the workflow's exact step script with a fake `curl`. They cover the
  success, failure, missing-secret, non-https, test-mode and delivery-failure cases
  (`tests/test_forward_ci.py`).
- These tests found a bug: a failed push still sent a success ping. It is fixed by also
  requiring the step's outcome to be success.
- Test run 49590472318 confirmed that the secret is set and masked, and sent no ping.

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

1. **Protect the ledger branch (required; DONE, verified 2026-12-15, ruleset id 29556394).** In Settings > Rules > Rulesets, choose
   New ruleset > New branch ruleset:
   - Name: `forward-ledger`; Enforcement status: Active.
   - Target branches: Add target > Include by pattern > `forward-ledger`.
   - Rules: keep **Restrict deletions** and **Block force pushes** checked. Leave every
     other rule unchecked, especially "Require a pull request" and "Restrict updates",
     because the workflow pushes directly.
   - Leave the bypass list empty.
2. **Heartbeat (strongly recommended; secret DONE, check settings UNVERIFIED, see §11).** Create a check at a heartbeat service, for
   example healthchecks.io, with period 4 h and grace 1 h, and set it to notify you by
   email. Store its ping URL as the repository **secret** `FORWARD_HEARTBEAT_URL` in
   Settings > Secrets and variables > Actions > Secrets. It is a monitoring URL, not a
   trading credential.
3. **Allow write access.** In Settings > Actions > General, keep Actions enabled. Under
   "Workflow permissions", allow write access, or rely on the workflow's explicit
   `permissions:` block if your settings permit it.
4. **Enable the switch.** In Settings > Secrets and variables > Actions > Variables,
   create the repository variable `FORWARD_EXPERIMENT_ENABLED` = `true`.
5. **Put the workflow on `main`.** Add `.github/workflows/forward-step.yml` to `main`,
   byte-identical to the copy on `forward-ledger`, which is the tested version. For
   example, on GitHub open the file on branch `forward-ledger`, copy its raw content,
   then on `main` use Add file > Create new file with the same path. Make this commit yourself (or merge
   it yourself), so GitHub sends you the failure emails for scheduled runs.
6. **Check that the workflow is enabled.** In the Actions tab, open "Forward experiment
   (paper only)". If GitHub shows it as disabled, select Enable workflow.
7. **Optional: run it once now.** Actions > "Forward experiment (paper only)" > Run
   workflow, on `main`. Otherwise the first run is the next `:05` slot.
8. **Check the first run.** Open its summary and confirm all of these:
   - status `ok`;
   - fingerprint verified;
   - a new commit on `forward-ledger`;
   - a heartbeat ping received, if configured.

**Effect of the launch time.** The forward start stays 2026-12-15 08:00 UTC and is not
moved. The first forward bar closes at 12:00 UTC, and its order window ends at
13:00 UTC.

- **Launch before 12:00 UTC on 2026-12-15:** every forward decision can get a timely
  run.
- **Launch later:** the first production run records every 4h decision since the start,
  with its true recording delay. Only the **latest** decision can lead to a paper order,
  and only if it is within 60 minutes. No paper order is backdated. The earlier
  decisions count as untimely in the decision-coverage figure. They remain in the signal
  ledger, which is rebuilt from candles and is unaffected (protocol §4.1, §10).
  (Correction, 2026-12-15: an earlier version said the extension rule covers this. It
  does not. The §8 extension rule concerns too few trades at a review. The delayed start
  is handled by §4.2 item 2 and §10, and must be recorded as a deviation under §12; see
  §12 of this document.)

**Stop or pause.** Set `FORWARD_EXPERIMENT_ENABLED` to anything but `true` (takes effect
immediately), or disable the workflow in the Actions tab. Resuming continues the same
ledger.

**60-day inactivity rule.** GitHub disables scheduled workflows in public repositories
after 60 days without repository activity. Twelve weeks (84 days) is longer than that.
GitHub's documentation does not define "activity", and it is not documented that the
workflow's own bot commits to `forward-ledger` count. Treat them as **not** counting.
Procedure:

1. **Make a commit to `main` yourself** on about day 30 (2027-01-14) and day 60
   (2027-02-13), and every 30 days if the experiment is extended. Any small change will
   do, for example a line in a `main`-only notes file; never edit the workflow file.
   This resets the 60-day timer with margin.
2. **The heartbeat** alerts within about 5 h if the workflow is disabled anyway.
3. **Weekly check** (Monday): there are 42 runs in `ops.jsonl` for the week, the weekly
   reports were updated, and the alert issue was reviewed.
4. **If the workflow was disabled:** select Enable workflow in the Actions tab. Missed
   slots are then recorded as missed, never backfilled.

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
| `tmpleft` | a partial `paper_state.json.tmp` is left, as when a runner is killed inside an atomic write | Rejected as an unexpected file, run discarded, temp file removed |
| `pushfail` | every push fails while the remote stays readable | 4 tries, then `push failed`; exit 1, `/fail` heartbeat in production, artifact kept, next run recovers |
| `report` | forces the weekly reports | Both reports regenerated and committed |

## 11. Final pre-launch validation (2026-12-15, no production run)

### Commits inspected

| | Commit |
|---|---|
| Frozen strategy | `b5e4af58912319d3db6790ab47ac454f7a371561` (fingerprint `0d54faed…5fe9`) |
| `forward-ledger` before this validation | `3fb24eb` |
| `main` | `8f1565b`. It has no `forward-step.yml` and was not modified. |
| Validated infrastructure | the commit that adds this section. `forward-ledger` is fast-forwarded to it. |

### Test mode and production mode

| | Test mode | Production mode |
|---|---|---|
| Trigger | push changing `ops/TEST_SCENARIO` on `forward-ledger-test` | `schedule` or `workflow_dispatch`; needs the file on `main` and `FORWARD_EXPERIMENT_ENABLED == true` |
| Ledger branch | `forward-ledger-test`, which must contain the `TEST_LEDGER` marker | `forward-ledger`, which must not contain it |
| Concurrency group | `forward-test` | `forward-production` |
| Fault scenarios | honoured | ignored; the scenario is forced to `none` |
| Heartbeat | **never pings**; reports only whether the secret is set | success ping, or `/fail` |
| Alert issue title | `[TEST] Forward experiment alert` | `Forward experiment alert` |
| Evidence status | infrastructure only, never forward evidence | the only authoritative forward record |

### Results

**A. Branch protection: PASS.** Ruleset `forward-ledger`, id 29556394, read through the
REST API:

- enforcement `active`;
- target `branch`, include `refs/heads/forward-ledger`, no excludes;
- rules `deletion` (Restrict deletions) and `non_fast_forward` (Block force pushes);
- bypass list empty; `current_user_can_bypass: never`.

A fast-forward push to `forward-ledger` succeeded after the ruleset was created, so normal
ledger pushes are not blocked. By design, no deletion or force push was attempted to test
the rules.

**B. Workflow integrity: PASS** after the fixes listed under "Bugs found".

- **Step order:** the heartbeat step comes after the combined step, push, verify and
  persist step, and runs `if: always()`.
- **Success ping:** needs `steps.run.outcome == success` and `status == ok`. The driver
  exits 0 only when the step is ok and the commit was pushed.
- **`/fail` cases:** retries exhausted, refusal, discarded ledger, push failure, an
  earlier step failing, cancellation and timeout. All are covered by offline tests.
  Runner evidence: run 49474009638 showed that `always()` and `cancelled()` steps run
  after a mid-step cancellation.
- **Lost runner:** if the runner is lost outright, no step runs and no ping is sent. The
  heartbeat then alerts on silence.
- **Missing secret:** warning annotation plus summary line; the job does not fail.
- **Non-https secret:** error annotation and no ping.
- **Test mode:** never pings. Evidence: runs 49590472318, 49599986311 and 49600558996
  each logged "test mode sends no ping".
- **Secrets:**
  - The secret is in the environment of the heartbeat step only; an offline test
    enforces this.
  - The run step, the ledger, the artifacts and the summaries never receive it.
  - Logs show it as `***`.
  - A scan of the test-branch ledger, its reports and three runner logs found no
    heartbeat host or URL.
- **Concurrency:** production runs are serialised, with `cancel-in-progress: false`.
  Runner evidence: runs 49473357420 and 49473362740.
- **Concurrent writers:** without the concurrency group, two drivers run at once in the
  local rehearsal produced one push and one "remote branch moved; not forcing", with no
  corruption.

**C. Ledger integrity and recovery: PASS** after the fix listed under "Bugs found".

- **Atomic writes:** `paper_state.json` and `report.json` are written to a temp file and
  renamed. Record files are append-only and verified byte-prefix against the committed
  version. The remote ledger changes only through a single fast-forward commit push.
- **Duplicate slots:** a second step on the same state appended no candles, decisions or
  fills (rehearsal `duplicate`). Decisions and fills are checked for unique, increasing
  keys.
- **Stale or partial data:**
  - Truncated lines (`corrupt`), edited history (`rewrite`) and leftover temp files
    (`tmpleft`) are each discarded, and the committed ledger is restored.
  - Bars that close before the run are recorded with their true delay. An order outside
    the 60-minute window is rejected, never backdated.
- **Push failure** (`pushfail`, and `conflict` with a moved remote): nothing is forced;
  the run exits 1, the ledger is kept as an artifact, and an alert is raised. In
  production the heartbeat would send `/fail`. The next run starts from the last pushed
  state.
- **Cancellation:** nothing is pushed. The next run recovers (runner runs 49474009638
  and 49474300186).
- **Git history:**
  - 15 ledger commits in the isolated rehearsal: 0 append-only or structural violations.
  - 19 bot ledger commits on the GitHub test branch: 0 violations.
  - The final `verify` reports ok.
- **No silent loss:** every run that reaches the push appends an `ops.jsonl` row.
  - A run that cannot push raises an alert and keeps an artifact.
  - A dropped schedule shows up as `missed_slots_since_last_run` plus an alert, and as
    heartbeat silence.

**D. Automated tests: PASS.**

- **Offline suite:** 298 passed, plus 2 `network` tests passed against public Binance
  market data, which is read only.
- **Workflow and driver tests:** `tests/test_forward_ci.py`, 34 tests: append-only rules,
  unexpected files, git-backed rewrite and restore, slot coverage, weekly catch-up and
  14 heartbeat cases.
- **Isolated rehearsal:** a local bare repository, no GitHub push, 17 driver runs:

| Scenario | Exit | Outcome |
|---|---|---|
| normal | 0 | ok |
| duplicate | 0 | ok, nothing duplicated |
| interrupt | 0 | ok after retry |
| corrupt | 1 | discarded |
| rewrite | 1 | discarded |
| tmpleft | 1 | discarded, temp file removed |
| fingerprint | 3 | refused |
| tamper | 3 | refused |
| netflaky | 0 | ok |
| netfail | 1 | failed, recorded |
| recovery | 0 | ok |
| pushfail | 1 | not pushed: "push failed" |
| conflict | 1 | not pushed: "remote branch moved; not forcing" |
| production mode on the test branch | 3 | refused |
| concurrent pair | 0 / 1 | one ok, one not forced |
| recovery | 0 | ok |

- **GitHub runners, test mode:** `tmpleft` (49599986311) was discarded with an 89 KB
  artifact; `pushfail` (49600558996) was not pushed and kept an 89 KB artifact. Both
  raised alerts; the test issues are closed.

**E. Healthchecks.io: UNVERIFIED.**

- Confirmed: the secret exists, is non-empty and is https (runner evidence).
- Not confirmed: the check's period (4 h), grace (1 h) and email integration. They cannot
  be read from this environment: there is no Healthchecks API key, and the host is not
  allowed. No real ping was ever sent.
- The owner should confirm them in the Healthchecks dashboard.
- Suggested alternative: a **cron** schedule `5 0,4,8,12,16,20 * * *`, time zone UTC,
  grace 60 min. This matches the experiment's execution window exactly, avoiding the
  near-false alarm a 4 h period gives when one run is on time and the next is about
  57 min late (an interval of about 4 h 57 min, against a 5 h limit).

### Bugs found and fixed during validation (operations code only, fingerprint unchanged)

1. **The heartbeat could report success for a run whose push failed.** The step's
   `status=ok` output is written before the push result is known. Fixed: the ping also
   requires the step's outcome to be success.
2. **A leftover `*.tmp` from an interrupted atomic write would have been committed** to
   the authoritative ledger: the verifier ignored unknown files, and `git add
   forward_ledger/` included them. Fixed: only `.jsonl`, `.csv` and `.json` record files
   and the test marker are accepted. Any other file or subdirectory discards the run and
   restores the committed ledger.
3. **The missing-secret case was not visible.** Fixed: it now raises a warning
   annotation and adds a summary line.

### Remaining launch prerequisites (owner only)

See §9 steps 3-8. Steps 1-2 are done; the Healthchecks settings need confirmation.

**Timing note.** It is now past 12:00 UTC on 2026-12-15, so the order windows of the
first forward decisions have already closed. The start date stays 2026-12-15 08:00 UTC.
See §12 for the delayed-start analysis. (Corrected: the §8 extension rule does not cover
missed decisions.)

## 12. Independent protocol and production-readiness audit (2026-12-15 18:00 UTC, no production run)

Classifications: PASS, FAIL, WARNING, UNVERIFIED. Nothing was launched, enabled,
dispatched or pinged.

### 12.1 Delayed start

| Decision (4h close, UTC) | Order window ended | State, from the frozen rule on real data | Effect of no timely run |
|---|---|---|---|
| 2026-12-15 12:00 | 13:00 | FLAT, `no_trade` (EMA-50 47,837 < EMA-200 56,441, -15.2%) | none: the paper target equals the flat paper position, so no order is due |
| 2026-12-15 16:00 | 17:00 | FLAT, `no_trade` (-15.3%) | none, as above |
| 2026-12-15 20:00 | 21:00 | not yet closed | timely only if a production run starts by about 20:58 UTC |

The states come from the test ledger, which runs the frozen code on the same Binance
candles. An independent EMA recomputation matched them exactly. Production will record
identical values unless Binance revises a candle, and any revision is logged.

| Question | Finding | Class |
|---|---|---|
| Does the protocol permit late observations? | Yes. §4.2 item 2 says untimely decisions are not traded and are retried at the next decision. §10 says missed runs appear as reduced coverage and never corrupt the signal ledger. §6 records `recorded_at_ms` and `record_delay_ms` for every decision. | PASS |
| Can they be in the primary experiment? | Yes. The primary evaluation (§8) counts completed **signal-ledger** trades, rebuilt from stored candles from the forward start. They do not depend on when runs happened. The 12-week clock runs from `forward_start_ms` (`report.py`), so the delay does not shorten the window. | PASS |
| Look-ahead bias | None. Decisions use closed 4h bars only, and a recursive EMA at bar *i* depends only on bars up to *i*. A late recording cannot change the value: checked by independent recomputation. Paper fills use the live book at run time, never a past price. | PASS |
| Survivorship bias | None from the delay: one pre-registered strategy and asset, fixed before any forward data. The Phase 5 choice of the only surviving strategy is the reason this forward test exists. | PASS |
| Timing bias | Signal ledger: none. Paper ledger: a launch time chosen after watching the market could, in principle, choose which decision gets traded. Here both missed decisions are FLAT, about 15% from a crossover, so there is no practical exposure. Fix the launch time in writing without reference to price. | WARNING |
| Does the "extension rule" cover this? | **No.** The §8 extension is about too few trades at a review. The earlier operations note saying so was wrong and is corrected above. The correct provisions are §4.2 item 2 and §10. | FAIL (documentation error, corrected) |
| Is a formal delayed-start record needed? | Yes. §9 expects a run at every 4h close, and §12 of the protocol requires every deviation to be listed with its date and impact. Changing the start date would be a new experiment (§11), and is neither needed nor recommended. | WARNING, action required at launch |

**Recommendation.**

- Keep the protocol and the forward start unchanged.
- At launch, add one entry to `FORWARD_PROTOCOL.md` §12 (Deviations), using the protocol's
  own mechanism. A draft is below; complete it with the actual first-run time.
- Do not backfill, re-time or exclude any decision.
- Report decision coverage with and without the pre-launch decisions, as a descriptive
  note only.

> **DRAFT deviation entry - not applied; to be added at launch with the owner's approval.**
> *D1 (2026-12-15). Delayed operational start.*
> - The first production `forward-step` ran at `<first run UTC>`, not at 12:05 UTC.
> - Decisions for the 4h closes at `<12:00, 16:00, ...>` were recorded late, with their
>   true `record_delay_ms`. Each was FLAT (`no_trade`), equal to the flat paper position,
>   so no paper order was due or lost.
> - Impact: the signal ledger and the §8 evaluation are unaffected. Decision coverage is
>   reduced by `<n>` decisions.
> - The forward start, the frozen code and the configuration are unchanged.

### 12.2 Execution timing

| Item | Finding | Class |
|---|---|---|
| Cron and UTC | The cron is `5 0,4,8,12,16,20 * * *`, and GitHub evaluates cron in UTC. All ledger times are UTC epoch milliseconds; ruff DTZ forbids naive datetimes. | PASS |
| Decision timestamps | `decision_at_ms` is the 4h close; `recorded_at_ms` and `record_delay_ms` are written per decision. | PASS |
| Market data timestamps | Candles are keyed by Binance `open_time_ms`. Only bars closed for 3 s or more are fetched (`candle_close_grace_seconds`). The clock offset to Binance is recorded each run (about 1 ms). | PASS |
| Per-candle fetch time | Not stored per row. It can be derived from the commit that added the row and from the `runs.jsonl` row (`run_at_ms`, `appended`). | WARNING |
| Order timestamps | `executed_at_ms` is the **start** of the step, which is also what the 60-minute check uses. The book that prices the fill is read about 90-100 s later. So a fill can use a book up to about 2 min past the limit, and `executed_at_ms` understates the true time. The observation start and length are recorded, so the true time can be reconstructed. This is in frozen code and cannot be changed in this experiment. | WARNING |
| Maximum delay | 60 min, enforced in frozen code for entries and exits, except forced drawdown exits. | PASS |
| Stale data | A missing latest bar raises a `stale_data` event, and that decision is not made in that run. The previous decision is at least 4 h old, so its order is rejected: stale data cannot cause an untimely fill. | PASS |
| Missing slots | Each run appends one `ops.jsonl` row, and `missed_slots_since_last_run` is counted. A missed slot raises an alert, and the heartbeat alerts on silence. | PASS |
| Duplicates within a window | A second run in the same window finds target = position and places no order. | PASS |
| Is GitHub fit for purpose? | The frozen strategy decides **every 4 h**; 15m bars are used only for pricing the signal ledger and marking. A 60-minute window holds while GitHub's start lag stays under about 57 min. Drops and lag affect only the paper ledger and its coverage, never the primary signal-ledger evaluation. GitHub would **not** suit a genuine 15-minute decision cadence: 5-minute minimum interval, documented lag and dropped runs. | PASS for this protocol; WARNING if a 15m cadence is ever intended |
| Lag for this repository | Cannot be measured until scheduled runs exist; `schedule_lag_s` is recorded per run. | UNVERIFIED |

### 12.3 Security

| Item | Finding | Class |
|---|---|---|
| Token permissions | `contents: write`, `actions: read`, `issues: write`, the minimum needed. `contents: write` covers **every branch**, including `main` and, by fast-forward, `forward-ledger`. Branch choice is enforced by code, not by permissions. | WARNING |
| Default workflow-token setting, collaborators, environments | Not readable through this session's proxy. Test runs prove that the token can push. | UNVERIFIED |
| `workflow_dispatch` | Needs write access. A dispatch from any ref runs in production mode, checks out `forward-ledger` and runs its preflight. But the **workflow file** used is the dispatched ref's copy, so a write-access user could run a modified workflow. | WARNING (write-access holders only) |
| Forks and pull requests | No `pull_request` trigger, and fork workflows get no secrets. | PASS |
| Script injection | The only `${{ }}` inside a script is a boolean dispatch input. | PASS |
| Branch rules | `forward-ledger` is protected against deletion and force pushes (ruleset 29556394, active). `main` and `forward-ledger-test` have no rules. A fast-forward that changes earlier records (by a human or a modified workflow) is **not** blocked by the ruleset. It would be caught by a history audit, not by the per-run check, which compares only against the latest commit. | WARNING |
| Secrets across branches | `FORWARD_HEARTBEAT_URL` is a repository secret, so test runs on `forward-ledger-test` receive it (verified: "secret is set"). The workflow never pings in test mode. A write-access user could still edit the test-branch workflow to use it. | WARNING |
| Environment protection | Not used. | WARNING |
| Concurrency | All production runs share one group, whatever the ref. Test runs cannot reach `forward-ledger` (branch fixed by event; `TEST_LEDGER` marker checked both ways). Non-fast-forward pushes are rejected, and the driver never forces. | PASS |
| Supply chain | Actions are pinned by tag, not by SHA. Python packages are pinned by version with `--no-deps` but no hashes. Python is `3.13` (minor version only; 3.13.18 observed) and is not fingerprinted, but it is recorded per run. | WARNING |
| Credentials | No exchange credential exists or is read. Paper mode is checked twice. The checkout token lives in `.git`, which is not uploaded (artifacts contain only `forward_ledger/`). | PASS |

### 12.4 Ledger and data

| Item | Finding | Class |
|---|---|---|
| Decisions reproducible | Recomputed from stored candles with an independent EMA: exact match (difference 0.0, states equal). | PASS |
| Market data reconstructible | The last 12 4h and 34 15m stored candles equal Binance public REST klines (0 mismatches). Every candle field is stored, and Binance's public archive allows a full re-check. | PASS |
| Paper fills reproducible | No. Only summaries of the order book are stored (mid, book-walk price, spread, impact), not the book. Fills can be audited for consistency, not re-derived. This is a known limit, stated in protocol §4.2. | WARNING |
| Every input timestamped | Decisions, fills, runs and ops rows: yes. Candles: open time only; fetch time derivable (§12.2). | PASS with WARNING |
| Missing observations identifiable | Yes: `candle_gap` events, `stale_data` events, `record_delay_ms`, missed slots and heartbeat silence. | PASS |
| Duplicates detectable | Yes: the verifier enforces unique, increasing decision and fill keys and strictly increasing candles; the step is idempotent. | PASS |
| Historical immutability | Append-only rules hold per run, deletion and force pushes are blocked, and the production ledger is unchanged since the freeze commit `2025422`. A full-history audit (all commits by the bot, pairwise append-only) is not automated. | WARNING |
| Independent audit possible | Yes, for the signal ledger and decisions, from git and Binance data. For the paper ledger, as far as the stored summaries allow. | PASS |

### 12.5 Strategy integrity: PASS

- The frozen commit is still `b5e4af58912319d3db6790ab47ac454f7a371561`.
- The fingerprint `0d54faed…5fe9`, recomputed from a fresh clone of `forward-ledger`,
  matches `freeze.json` and the workflow pins.
- Since the frozen commit, only these changed: the workflow, `ops/`, `docs/`, `tests/`,
  `README.md` and ledger data. Nothing under `src/` or `config/`, and no change to
  `pyproject.toml`.
- The dependency lock is unchanged since it was tested (`40e69bb`).
- The production workflow pins the right commit and fingerprint and checks out
  `forward-ledger`.

### 12.6 Recommended changes (minimum; none applied without authorization)

1. **At launch: record deviation D1** in protocol §12 (draft above). Required for
   protocol compliance.
2. **Launch, if approved, by about 20:58 UTC on 2026-12-15**, so that the 20:00 decision
   is timely. Otherwise accept further untimely decisions; they go into D1.
3. **Recommended: automate a full-history ledger audit.** The weekly ops report would
   check that every `forward-ledger` commit since `2025422` that touches
   `forward_ledger/` was made by `github-actions[bot]` and is append-only against its
   parent. This is an operations-only change outside the fingerprint.
4. **Optional hardening:**
   - Move `FORWARD_HEARTBEAT_URL` into a GitHub Environment limited to `main` and use it
     only in the production job, so test branches cannot see it. This needs a workflow
     change and an owner setting, and must be tested first.
   - Add a ruleset on `main` blocking deletion and force pushes.
   - Pin actions by commit SHA, and pip packages by hash.

