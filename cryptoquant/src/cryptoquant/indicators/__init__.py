"""[3] Technical Indicator Engine (Phase 3).

Pure, vectorised functions over closed candles (EMA, RSI/Wilder, MACD, ADX, ATR,
Bollinger, VWAP, relative volume, realized volatility). Each output at bar t depends
only on bars <= t; a truncation test asserts this for every indicator.
"""
