"""Unified adapters for optional external data (CoinGlass, CoinGecko, CryptoPanic, FRED).

Every adapter implements one provider protocol and returns typed records carrying
``available_at_ms`` (when the value could first have been known). Unavailable metrics
are returned as missing, never estimated. Endpoints are taken from official docs only.
"""
