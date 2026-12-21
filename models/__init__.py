"""Machine learning model wrappers."""

from .winner_model import WinnerPredictor

__all__ = ["LapTimePredictor", "WinnerPredictor"]


def __getattr__(name: str):
    """Load the lap-time model only when explicitly requested."""

    if name == "LapTimePredictor":
        from .lap_time_model import LapTimePredictor
        return LapTimePredictor

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
