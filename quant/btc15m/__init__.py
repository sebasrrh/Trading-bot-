"""btc15m — calibrated P(S_T > K | F_t) for BTC 15-minute settlement windows.

Research + paper-only live inference. There is no order-routing layer here
(see docs/00-overview.md: no live trading, no broker keys, no real money).

Module map
----------
core              event schema, settlement clock, constants
quant_indicators  incremental microstructure / volatility estimators + analytic fair value
state_engine      bounded live/replay market state (the single feature implementation)
data_pipeline     synthetic regime generator, replay, leak-free labelled dataset
models_calibration HAR-RV, Stoikov micro-price, LightGBM residual model, calibrators
validation_ev     purged walk-forward CV, scoring rules, EV / fractional-Kelly backtest
live_feed         Binance WebSocket ingestion, normalisers, simulated exchange feed
recorder          async compressed raw/scored/settlement logging + readers
live_scorer       live engine: consumer, snapshot scheduler, scoring, safe-mode, dashboard
"""

__version__ = "0.1.0"
