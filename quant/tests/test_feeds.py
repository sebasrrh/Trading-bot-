"""Real-time feed adapters: normalisers, stream-mode book sync, engine config
adaptation, and live == replay parity with Coinbase-format messages."""

import asyncio
import base64
import json

import numpy as np
import pytest

from btc15m.core import SPOT, BookDelta, BookSnapshot, Control, Trade, fmt_iso
from btc15m.data_pipeline import SyntheticConfig, generate_synthetic, load_recorded_events, replay
from btc15m.live_feed import (
    FEEDS,
    RawMsg,
    RobinhoodAuth,
    SimClock,
    SimulatedExchange,
    control_msg,
    normalize_bitstamp,
    normalize_coinbase,
    normalize_raw,
    normalize_robinhood,
    parse_iso_ns,
)
from btc15m.live_scorer import DiffusionProxyQuotes, LiveConfig, LiveEngine, adapt_engine_config
from btc15m.recorder import Recorder, load_scored
from btc15m.state_engine import MarketState, preset_config
from btc15m.validation_ev import DecisionConfig
from test_parity import _same, _StubModel


def test_iso_roundtrip_exact():
    ts = 1_767_571_610_123_456_000
    assert parse_iso_ns(fmt_iso(ts)) == ts
    assert parse_iso_ns("2026-12-16T10:00:00Z") == parse_iso_ns("2026-12-16T10:00:00.000000Z")


def test_coinbase_normalizer():
    (t,) = normalize_coinbase(SPOT, {"type": "match", "time": "2026-12-16T10:00:00.5Z", "price": "101234.56", "size": "0.01", "side": "buy"}, 7)
    assert isinstance(t, Trade) and t.price == 101234.56 and t.qty == 0.01 and t.buyer_is_maker and t.ts == 7
    (t,) = normalize_coinbase(SPOT, {"type": "match", "time": "2026-12-16T10:00:00Z", "price": "1", "size": "1", "side": "sell"}, 7)
    assert not t.buyer_is_maker  # maker sold => taker bought
    (s,) = normalize_coinbase(SPOT, {"type": "snapshot", "bids": [["100.5", "2"]], "asks": [["101", "1.5"]]}, 1)
    assert isinstance(s, BookSnapshot) and s.bids == ((100.5, 2.0),) and not s.is_partial
    (d,) = normalize_coinbase(SPOT, {"type": "l2update", "time": "2026-12-16T10:00:00Z", "changes": [["buy", "100.5", "0"], ["sell", "101", "3"]]}, 1)
    assert isinstance(d, BookDelta) and d.bids == ((100.5, 0.0),) and d.asks == ((101.0, 3.0),)
    assert normalize_coinbase(SPOT, {"type": "heartbeat"}, 1) == []
    assert normalize_coinbase(SPOT, {"type": "subscriptions"}, 1) == []


def test_bitstamp_and_robinhood_normalizers():
    (t,) = normalize_bitstamp(SPOT, {"event": "trade", "channel": "live_trades_btcusd",
                                     "data": {"microtimestamp": "1765879200123456", "price": 101000.5, "amount": 0.2, "type": 1}}, 1)
    assert t.exch_ts == 1765879200123456000 and t.buyer_is_maker  # taker sold
    (b,) = normalize_bitstamp(SPOT, {"event": "data", "channel": "order_book_btcusd",
                                     "data": {"microtimestamp": "1765879200000000", "bids": [["100", "1"]], "asks": [["101", "2"]]}}, 1)
    assert isinstance(b, BookSnapshot) and b.asks == ((101.0, 2.0),)
    assert normalize_bitstamp(SPOT, {"event": "bts:subscription_succeeded", "channel": "x", "data": {}}, 1) == []
    (q,) = normalize_robinhood(SPOT, {"results": [{"symbol": "BTC-USD", "price": "100", "bid_inclusive_of_sell_spread": "99",
                                                   "ask_inclusive_of_buy_spread": "101", "timestamp": "2024-04-10T21:09:04.5-04:00"}]}, 1)
    assert (q.bid, q.ask) == (99.0, 101.0) and q.exch_ts == parse_iso_ns("2024-04-11T01:09:04.5Z")


def test_normalize_raw_dispatch():
    m = RawMsg(5, SPOT, "cb", json.dumps({"type": "match", "time": "2026-01-01T00:00:00Z", "price": "1", "size": "2", "side": "buy"}), 1)
    assert normalize_raw(m)[0].qty == 2.0
    assert normalize_raw(m._replace(stream="bs", text='{"event":"bts:heartbeat"}')) == []


def test_stream_book_sync():
    cfg = preset_config("coinbase")
    st = MarketState(cfg)
    v = st.venues[SPOT]
    st.on_event(BookDelta(1, 0, SPOT, ((99.0, 1.0),), (), 0, 0, 0))  # before snapshot: ignored
    assert not v.book_ok and v.needs_snapshot
    st.on_event(BookSnapshot(2, 0, SPOT, ((100.0, 1.0),), ((101.0, 1.0),), 0, False))
    assert v.book_ok and not v.needs_snapshot and v.mid == 100.5
    st.on_event(BookDelta(3, 0, SPOT, ((100.5, 2.0),), ((101.0, 0.0), (100.8, 1.0)), 0, 0, 0))
    assert (v.bid, v.ask) == (100.5, 100.8)
    st.on_event(Control(4, SPOT, "disconnect"))
    assert not v.book_ok and v.needs_snapshot and not (v.mid == v.mid)
    st.on_event(BookSnapshot(5, 0, SPOT, ((100.0, 1.0),), ((101.0, 1.0),), 0, False))
    assert v.book_ok and v.sync.resyncs == 2


def test_spot_only_config_ignores_perp_and_nans_cross_venue():
    tape = generate_synthetic(SyntheticConfig(days=0.03, seed=4))
    snaps, settles = replay(tape.iter_events(), preset_config("synthetic_spot"), 5.0)
    assert not [c for c in snaps.columns if c.startswith("perp_")]
    assert snaps["basis_bps"].isna().all() and snaps["leadlag_1"].isna().all()
    assert snaps["is_warmed_up"].max() == 1 and len(settles) > 0


def test_adapt_engine_config():
    two = preset_config("synthetic").to_dict()
    cfg, mismatch = adapt_engine_config(two, FEEDS["coinbase"])
    assert mismatch and list(cfg.venues) == [SPOT] and cfg.lead_venue == SPOT and cfg.venues[SPOT].depth_mode == "stream"
    cfg, mismatch = adapt_engine_config(preset_config("synthetic_spot").to_dict(), FEEDS["bitstamp"])
    assert not mismatch and cfg.venues[SPOT].depth_mode == "stream"
    cfg, mismatch = adapt_engine_config(two, FEEDS["binance"])
    assert not mismatch and len(cfg.venues) == 2 and cfg.venues[SPOT].depth_mode == "spot"
    cfg, _ = adapt_engine_config(two, FEEDS["robinhood"])
    assert cfg.venues[SPOT].tob_source == "bbo" and cfg.venues[SPOT].depth_mode is None
    # vpin bucket and every feature parameter come from the model, not the feed
    assert cfg.venues[SPOT].vpin_bucket_volume == preset_config("synthetic").venues[SPOT].vpin_bucket_volume


def test_robinhood_signature_verifies():
    crypto = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    seed = bytes(range(32))
    auth = RobinhoodAuth("rh-key", base64.b64encode(seed).decode())
    h = auth.headers("/api/v1/crypto/marketdata/best_bid_ask/?symbol=BTC-USD")
    pub = crypto.Ed25519PrivateKey.from_private_bytes(seed).public_key()
    msg = f"rh-key{h['x-timestamp']}/api/v1/crypto/marketdata/best_bid_ask/?symbol=BTC-USDGET".encode()
    pub.verify(base64.b64decode(h["x-signature"]), msg)  # raises if wrong


def test_live_equals_replay_coinbase_format(tmp_path):
    """Coinbase wire format (match / snapshot / l2update, no sequence ids),
    spot-only config, with forced book invalidations that make the feed
    re-subscribe: every live feature must equal the replay of the recording."""
    cfg, _ = adapt_engine_config(preset_config("synthetic_spot").to_dict(), FEEDS["coinbase"])
    model = _StubModel(cfg)
    tape = generate_synthetic(SyntheticConfig(days=0.03, seed=6))
    out = str(tmp_path / "live")

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, resync_min_interval_s=0.5)
        eng = LiveEngine(model, lc, clock, DiffusionProxyQuotes(), DecisionConfig(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE BTC-USD", "symbol": "BTC-USD"})
        sim = SimulatedExchange(tape, clock, fmt="coinbase")
        eng.feed_stats = {SPOT: sim.stats[SPOT]}

        async def chaos():  # in-band, recorded => replay sees the same thing
            while not sim.done:
                await asyncio.sleep(0.4)
                eng.enqueue(control_msg(clock, SPOT, "data_loss"))

        async def stopper():
            while not sim.done:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.3)
            eng.stop.set()

        loop = asyncio.get_running_loop()
        loop.create_task(chaos())
        loop.create_task(stopper())
        await eng.run([sim], sim, duration_s=60)
        return eng, sim

    eng, sim = asyncio.run(run())
    assert sim.cb_resubscribes >= 2 and eng.state.settle.sync.resyncs >= 3
    assert eng.public_state()["source"]["display"] == "LIVE: COINBASE BTC-USD"
    info = json.load(open(f"{out}/run_info.json"))
    live = load_scored(out)
    snaps, _ = replay(load_recorded_events(out), preset_config(f"{out}/run_info.json"), 1.0)
    assert info["engine_cfg"]["venues"]["spot"]["depth_mode"] == "stream"
    j = live.merge(snaps, on="ts", suffixes=("_live", "_rep"))
    covered = live[live["ts"] <= snaps["ts"].max()]
    assert len(live) > 1000 and len(j) == len(covered) == len(snaps)
    assert (live["is_warmed_up"] > 0).any() and np.isfinite(live["S"]).mean() > 0.5
    for c in snaps.columns:
        if c != "ts":
            assert _same(j[c + "_live"].astype(float), j[c + "_rep"]).all(), c


def test_ssl_context_verifies_and_has_roots():
    import ssl

    from btc15m.live_feed import describe_ws_error, ssl_context

    ctx = ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    assert ctx.cert_store_stats()["x509_ca"] > 0  # certifi roots loaded even if the system store is empty
    msg = describe_ws_error(ssl.SSLCertVerificationError("[SSL: CERTIFICATE_VERIFY_FAILED] x"), "wss://x")
    assert "pip install -U certifi" in msg
