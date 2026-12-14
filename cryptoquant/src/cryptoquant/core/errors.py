"""Exception hierarchy. Callers catch the narrowest type they can handle."""


class CryptoQuantError(Exception):
    """Base class for all project errors."""


class ConfigError(CryptoQuantError):
    """Configuration is invalid or unsafe. The system must not start."""


class DataValidationError(CryptoQuantError):
    """A market-data record violates a basic invariant (OHLC order, alignment, ...)."""


class TradingHaltedError(CryptoQuantError):
    """An order was attempted while the safety gate or risk engine has halted trading."""


class LiveTradingBlockedError(TradingHaltedError):
    """A real-money order was attempted. Always raised in this build."""
