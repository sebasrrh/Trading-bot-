"""[12] Paper Execution Engine (Phase 7).

Event-driven simulator on live data: market/limit orders, latency, partial and
missed fills, fees by actual liquidity role, spread and depth-walk slippage, stop
and take-profit handling. Every submission passes ``safety.OrderGuard``. Contains no
code path that can reach an exchange order endpoint.
"""
