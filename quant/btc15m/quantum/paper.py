"""Phase 9: frozen models and a forward paper ledger (research only).

PAPER ONLY. Nothing here places, sizes or routes an order, and nothing
reads trading keys. The production bot, its strategies, risk limits and
ledgers are untouched: this writes only under its own folder.

1. freeze: train the selected models once on the history (the last 20 % of
   rows are the validation slice: candidate choice, Platt calibration and
   the trade threshold), then store each model with its preprocessing in
   <out>/frozen/<name>.pkl and a manifest with SHA-256 hashes. A frozen model
   is never refitted; a new freeze is a new manifest.

2. forward: at every 15-minute boundary, fetch the latest 1-minute candles,
   build the features of the newest boundary (only minutes that already
   closed), and append one prediction record per frozen model to
   <out>/paper_ledger.jsonl. When the window has closed, append an outcome
   record that points at its prediction. Records are never edited.

Ledger: one JSON object per line, append-only, hash-chained:
    hash_i = SHA-256(canonical JSON of record i without "hash"),
    record i carries prev_hash = hash_{i-1}.
Editing or deleting any earlier line breaks the chain (``verify``).
Record ids are deterministic (model, window), so re-running a cycle adds
nothing: appends are idempotent.

    python -m btc15m.quantum.paper freeze --days 60 --out artifacts_quantum
    python -m btc15m.quantum.paper forward --out artifacts_quantum          # runs until stopped
    python -m btc15m.quantum.paper forward --out artifacts_quantum --once
    python -m btc15m.quantum.paper verify --out artifacts_quantum
    python -m btc15m.quantum.paper summary --out artifacts_quantum
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import subprocess
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .evaluation import EvalConfig, _class_means, _val_logloss, expected_return, platt, trade_returns
from .experiment import load_bars, specs
from .features import FEATURES, NS_MIN, PCA, WIN, Standardizer, build, fingerprint

DEFAULT_MODELS = "vqc,qnn,qsvm_zz,logistic_full,lightgbm_full,xgboost_full"
GENESIS = "0" * 64
LABELS = {0: "DOWN", 1: "UP", 2: "NEUTRAL"}


# ---------------------------------------------------------------------------
# ledger
# ---------------------------------------------------------------------------


def _canon(rec: dict) -> bytes:
    return json.dumps(rec, sort_keys=True, separators=(",", ":"), default=float).encode()


def record_hash(rec: dict) -> str:
    return hashlib.sha256(_canon({k: v for k, v in rec.items() if k != "hash"})).hexdigest()


class Ledger:
    """Append-only, hash-chained JSONL file."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.records: List[dict] = []
        if os.path.exists(path):
            ok, n, err = verify(path)
            if not ok:
                raise RuntimeError(f"ledger {path} fails verification at record {n}: {err}; not appending")
            with open(path) as f:
                self.records = [json.loads(x) for x in f if x.strip()]
        self.ids = {r["id"] for r in self.records}

    @property
    def head(self) -> str:
        return self.records[-1]["hash"] if self.records else GENESIS

    def append(self, rec: dict) -> bool:
        """False (and nothing written) when the id is already in the ledger."""
        if rec["id"] in self.ids:
            return False
        rec = dict(rec, seq=len(self.records), prev_hash=self.head,
                   written_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        rec["hash"] = record_hash(rec)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        self.ids.add(rec["id"])
        return True


def verify(path: str):
    """(ok, records checked, error)."""
    prev = GENESIS
    n = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                return False, n, f"not JSON ({e})"
            if rec.get("seq") != n:
                return False, n, f"seq {rec.get('seq')} != {n}"
            if rec.get("prev_hash") != prev:
                return False, n, "prev_hash does not match the previous record"
            if record_hash(rec) != rec.get("hash"):
                return False, n, "hash does not match the content (edited?)"
            prev = rec["hash"]
            n += 1
    return True, n, ""


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              cwd=os.path.dirname(__file__)).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def freeze(a) -> dict:
    bars = load_bars(a)
    df = build(bars, cost_bps=a.cost_bps)
    cfg = EvalConfig(cost_bps=a.cost_bps, seed=a.seed)
    n = len(df)
    n_va = int(n * cfg.val_frac)
    tr, va = np.arange(0, n - n_va - cfg.embargo), np.arange(n - n_va, n)
    X = df[list(FEATURES)].to_numpy(float)
    R = df["R"].to_numpy(float)
    st = Standardizer().fit(X[tr])
    want = set(a.models.split(","))
    folder = os.path.join(a.out, "frozen")
    os.makedirs(folder, exist_ok=True)
    man = {"frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_commit": _git_commit(),
           "data": {"rows": n, "fingerprint": fingerprint(df), "first_ts": int(df["ts"].iloc[0]),
                    "last_ts": int(df["ts"].iloc[-1]), "train_rows": int(len(tr)), "validation_rows": int(len(va)),
                    "source": f"synthetic:{a.synthetic}" if a.synthetic else "coinbase BTC-USD 1-minute candles"},
           "cost_bps": a.cost_bps, "features": list(FEATURES), "models": {}}
    for spec in specs(a):
        if spec.name not in want:
            continue
        t0 = time.perf_counter()
        Xs = st.transform(X)
        pca = None
        if spec.inputs == "pca":
            pca = PCA(a.qubits).fit(Xs[tr])
            Xs = pca.transform(Xs)
        y = df[spec.target].to_numpy(int)
        m = spec.make().fit(Xs[tr], y[tr], Xs[va], y[va])
        classes = np.asarray(m.classes)
        pv = m.predict_proba(Xs[va])
        cal = None
        if spec.target == "y_up":
            cal = platt(pv[:, 1], y[va])
            pv = np.stack([1 - cal(pv[:, 1]), cal(pv[:, 1])], axis=1)
        mk = _class_means(R[tr], y[tr], classes, spec.target)
        er_v = expected_return(pv, mk)
        cost = a.cost_bps * 1e-4
        thr = max(cfg.thr_grid_bps, key=lambda t: trade_returns(er_v, R[va], cost, t * 1e-4).sum())
        net_v = trade_returns(er_v, R[va], cost, thr * 1e-4)
        bundle = {"name": spec.name, "family": spec.family, "target": spec.target, "inputs": spec.inputs,
                  "standardizer": st, "pca": pca, "model": m.model, "classes": classes, "platt": cal,
                  "class_mean_returns": mk, "thr_bps": float(thr), "cost_bps": a.cost_bps,
                  "features": list(FEATURES), "describe": spec.describe(m) if spec.describe else {}}
        path = os.path.join(folder, f"{spec.name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(bundle, f)
        man["models"][spec.name] = {
            "file": f"frozen/{spec.name}.pkl", "sha256": _sha_file(path), "family": spec.family, "target": spec.target,
            "inputs": spec.inputs, "thr_bps": float(thr), "val_logloss": float(_val_logloss(pv, y[va], classes)),
            "val_trades": int(np.sum(net_v != 0)), "val_net_bps_total": float(net_v.sum() * 1e4),
            "fit_s": time.perf_counter() - t0, "describe": bundle["describe"]}
        print(f"  frozen {spec.name:16s} thr {thr:g} bps  val logloss {man['models'][spec.name]['val_logloss']:.4f}"
              f"  ({man['models'][spec.name]['fit_s']:.1f} s)", flush=True)
    man_path = os.path.join(a.out, "frozen", "manifest.json")
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1, default=str)
    print(f"manifest: {man_path}  sha256 {_sha_file(man_path)[:16]}")
    return man


def load_frozen(out: str) -> tuple:
    man_path = os.path.join(out, "frozen", "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    models = {}
    for name, info in man["models"].items():
        path = os.path.join(out, info["file"])
        if _sha_file(path) != info["sha256"]:
            raise RuntimeError(f"{path}: SHA-256 differs from the manifest (model changed after the freeze)")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
    return man, _sha_file(man_path), models


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------


def _iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).isoformat(timespec="seconds")


def predict_row(b: dict, x: np.ndarray) -> dict:
    xs = b["standardizer"].transform(x[None, :])
    if b["pca"] is not None:
        xs = b["pca"].transform(xs)
    p = b["model"].predict_proba(xs)
    if b["platt"] is not None:
        pu = b["platt"](p[:, 1])
        p = np.stack([1 - pu, pu], axis=1)
    er = float(expected_return(p, b["class_mean_returns"])[0])
    cost, thr = b["cost_bps"] * 1e-4, b["thr_bps"] * 1e-4
    side = 1 if er - cost > thr else -1 if -er - cost > thr else 0
    if b["target"] == "y_up":
        probs = {"DOWN_or_flat": float(p[0, 0]), "UP": float(p[0, 1])}
    else:
        probs = {LABELS[int(c)]: float(p[0, j]) for j, c in enumerate(b["classes"])}
    return {"probs": probs, "expected_return_bps": er * 1e4, "side": {1: "long", -1: "short", 0: "flat"}[side],
            "side_num": side}


def step(out: str, bars: Dict[int, tuple], now_ns: int, frozen: Optional[tuple] = None) -> dict:
    """One cycle: predictions for the newest boundary, outcomes for closed
    windows. Returns how many records were appended."""
    man, man_sha, models = frozen or load_frozen(out)
    led = Ledger(os.path.join(out, "paper_ledger.jsonl"))
    df = build(bars, cost_bps=man["cost_bps"], include_open=True)
    added = {"predictions": 0, "outcomes": 0}
    boundary = now_ns - now_ns % (WIN * NS_MIN)
    row = df[df["ts"] == boundary]
    if len(row) and now_ns - boundary < 5 * NS_MIN:  # predict only near the start of the window
        r = row.iloc[0]
        x = r[list(FEATURES)].to_numpy(float)
        fhash = hashlib.sha256(x.tobytes()).hexdigest()[:16]
        for name, b in models.items():
            pr = predict_row(b, x)
            rec = {"record_type": "prediction", "id": hashlib.sha256(f"{name}|{boundary}".encode()).hexdigest()[:20],
                   "mode": "paper", "note": "simulated position, no order sent",
                   "window_start": _iso(boundary), "window_start_ns": int(boundary),
                   "window_end": _iso(boundary + WIN * NS_MIN), "decision_time": _iso(now_ns),
                   "model": name, "family": b["family"], "target": b["target"],
                   "model_sha256": man["models"][name]["sha256"], "manifest_sha256": man_sha,
                   "train_data_fingerprint": man["data"]["fingerprint"], "code_commit": man["code_commit"],
                   "features": {k: float(v) for k, v in zip(FEATURES, x)}, "features_hash": fhash,
                   "price_at_decision": float(r["P"]), "probs": pr["probs"],
                   "expected_return_bps": pr["expected_return_bps"], "threshold_bps": b["thr_bps"],
                   "cost_bps": b["cost_bps"], "side": pr["side"]}
            added["predictions"] += led.append(rec)
    closed = df[np.isfinite(df["R"].to_numpy(float))].set_index("ts")
    resolved = {r["ref"] for r in led.records if r["record_type"] == "outcome"}
    for p in [r for r in led.records if r["record_type"] == "prediction" and r["id"] not in resolved]:
        t = p["window_start_ns"]
        if t not in closed.index:
            continue
        R = float(closed.loc[t, "R"])
        side = {"long": 1, "short": -1, "flat": 0}[p["side"]]
        pnl = side * R - p["cost_bps"] * 1e-4 if side else 0.0
        rec = {"record_type": "outcome", "id": p["id"] + ":outcome", "ref": p["id"], "ref_hash": p["hash"],
               "mode": "paper", "model": p["model"], "window_start": p["window_start"], "window_start_ns": t,
               "price_at_close": float(p["price_at_decision"] * np.exp(R)), "return_bps": R * 1e4,
               "label": LABELS[int(1 if R > p["cost_bps"] * 1e-4 else 0 if R < -p["cost_bps"] * 1e-4 else 2)],
               "side": p["side"], "pnl_bps": pnl * 1e4}
        added["outcomes"] += led.append(rec)
    return added


def summary(out: str) -> dict:
    path = os.path.join(out, "paper_ledger.jsonl")
    if not os.path.exists(path):
        return {"ok": True, "records": 0, "models": {}}
    ok, n, err = verify(path)
    with open(path) as f:
        recs = [json.loads(x) for x in f if x.strip()]
    per: Dict[str, dict] = {}
    preds = {r["id"]: r for r in recs if r["record_type"] == "prediction"}
    for r in recs:
        if r["record_type"] == "prediction":
            per.setdefault(r["model"], {"predictions": 0, "resolved": 0, "trades": 0, "pnl_bps": 0.0, "wins": 0,
                                        "hits": 0, "family": r["family"], "curve": []})["predictions"] += 1
    for r in recs:
        if r["record_type"] != "outcome":
            continue
        s = per[r["model"]]
        s["resolved"] += 1
        p = preds.get(r["ref"], {})
        pr = p.get("probs", {})
        call = max(pr, key=pr.get) if pr else None
        s["hits"] += int(call == r["label"] or (call == "DOWN_or_flat" and r["label"] != "UP"))
        if r["side"] != "flat":
            s["trades"] += 1
            s["pnl_bps"] += r["pnl_bps"]
            s["wins"] += int(r["pnl_bps"] > 0)
        s["curve"].append([r["window_start_ns"], s["pnl_bps"]])
    return {"ok": ok, "records": n, "error": err, "models": per}


def _fetch_recent(minutes: int) -> Dict[int, tuple]:
    from ..ta_strategy import fetch_candles

    end = int(time.time() // 60 * 60) * 1_000_000_000
    return fetch_candles(end - minutes * NS_MIN, end, progress=False)


def forward(out: str, once: bool = False, fetch: Callable[[int], Dict[int, tuple]] = _fetch_recent,
            delay_s: float = 45.0) -> None:
    frozen = load_frozen(out)
    print(f"paper forward ledger: {len(frozen[2])} frozen models, manifest {frozen[1][:16]} · PAPER ONLY, no orders",
          flush=True)
    while True:
        try:
            bars = fetch(1440 + 240)
            res = step(out, bars, time.time_ns(), frozen)
            print(f"{_iso(time.time_ns())}  +{res['predictions']} predictions  +{res['outcomes']} outcomes", flush=True)
        except Exception as e:  # noqa: BLE001 - keep the loop alive; the next cycle retries
            print(f"{_iso(time.time_ns())}  cycle failed: {type(e).__name__}: {e}", flush=True)
        if once:
            return
        now = time.time()
        nxt = (now // (WIN * 60) + 1) * WIN * 60 + delay_s  # the boundary minute needs time to close at the source
        time.sleep(max(5.0, nxt - now))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--days", type=float, default=60)
    f.add_argument("--out", default="artifacts_quantum")
    f.add_argument("--synthetic", choices=("signal", "random"), default=None)
    f.add_argument("--refresh", action="store_true")
    f.add_argument("--models", default=DEFAULT_MODELS)
    f.add_argument("--qubits", type=int, default=4)
    f.add_argument("--layers", type=int, default=2)
    f.add_argument("--entangle", default="ring")
    f.add_argument("--epochs", type=int, default=10)
    f.add_argument("--batch", type=int, default=128)
    f.add_argument("--lr", type=float, default=0.05)
    f.add_argument("--shots", type=int, default=0)
    f.add_argument("--cost-bps", type=float, default=10.0)
    f.add_argument("--seed", type=int, default=0)
    for name in ("forward", "verify", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="artifacts_quantum")
        if name == "forward":
            p.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        freeze(a)
    elif a.cmd == "forward":
        forward(a.out, once=a.once)
    elif a.cmd == "verify":
        path = os.path.join(a.out, "paper_ledger.jsonl")
        ok, n, err = verify(path)
        print(f"{path}: {'OK' if ok else 'BROKEN'} · {n} records" + (f" · {err}" if err else ""))
        raise SystemExit(0 if ok else 1)
    else:
        s = summary(a.out)
        print(f"ledger {'OK' if s['ok'] else 'BROKEN'} · {s['records']} records")
        for k, v in s["models"].items():
            hit = v["hits"] / v["resolved"] if v["resolved"] else float("nan")
            print(f"  {k:16s} {v['family']:9s} predictions {v['predictions']:4d} resolved {v['resolved']:4d} "
                  f"hit {hit:.2f} trades {v['trades']:3d} paper pnl {v['pnl_bps']:+8.1f} bps")


if __name__ == "__main__":
    main()
