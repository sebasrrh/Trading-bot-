"""CryptoQuant forward-validation dashboard (read-only).

A local monitoring and audit interface over the forward-experiment ledger. It never
writes to a ledger, never contacts an exchange, and never changes the frozen strategy:

* ``sources``   - materialise a ledger (a git ref or a directory) into a private,
  read-only snapshot outside the repository;
* ``records``   - parse and validate every ledger file, flag invalid and duplicate rows;
* ``analytics`` - trades, equity and metrics computed by the *frozen* forward-report
  functions (``simulate_state``, ``paper_result``, ``ema_state`` ...), plus plainly
  defined summary statistics;
* ``health``    - operational state from ``ops.jsonl`` / ``runs.jsonl`` / ``events.jsonl``
  using the same slot logic as ``ops/forward_ci.py``;
* ``bundle``    - one JSON document per snapshot, served by ``server``.

This package lives outside ``src/`` on purpose: the production preflight refuses to run
if anything under ``src/``, ``config/`` or ``pyproject.toml`` differs from the frozen
commit, so the dashboard can never alter the experiment.
"""

__version__ = "1.0.0"
