"""[1,2] Market Data Collector + Historical Data Manager (Phase 2).

Collector: Binance via CCXT (public endpoints only, no credentials). REST for history
and recovery, WebSocket streams for live candles/book/trades. Emits only FINALIZED
candles; reconnects with exponential backoff; respects exchange rate limits.
History manager: backfill, gap and duplicate detection, revision detection, and a
data-freshness/reliability report that the decision engine requires before acting.
"""
