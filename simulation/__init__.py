"""Race simulation entities and engine."""

from .entities import DriverState, LapSnapshot, RaceSimulationResult

__all__ = ["DriverState", "LapSnapshot", "RaceSimulationResult", "RaceSimulator"]


def __getattr__(name: str):
    """Load the race simulator only when explicitly requested."""

    if name == "RaceSimulator":
        from .race_simulator import RaceSimulator
        return RaceSimulator

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
