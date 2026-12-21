"""Project-wide configuration constants and track profiles."""
# this is my config.py file.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrackProfile:
    """Static metadata used by the simulator and feature engine."""

    name: str
    country: str
    laps: int
    length_km: float
    track_type: str
    difficulty: float
    overtaking_score: float
    pit_loss_seconds: float
    drs_zones: int
    base_lap_time: float
    layout_style: str


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

for directory in (DATA_DIR, CACHE_DIR, ARTIFACTS_DIR, PLOTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


TRACK_PROFILES: dict[str, TrackProfile] = {
    "Bahrain Grand Prix": TrackProfile(
        name="Bahrain Grand Prix",
        country="Bahrain",
        laps=57,
        length_km=5.412,
        track_type="technical",
        difficulty=0.62,
        overtaking_score=0.70,
        pit_loss_seconds=22.4,
        drs_zones=3,
        base_lap_time=95.8,
        layout_style="desert",
    ),
    "Saudi Arabian Grand Prix": TrackProfile(
        name="Saudi Arabian Grand Prix",
        country="Saudi Arabia",
        laps=50,
        length_km=6.174,
        track_type="street",
        difficulty=0.74,
        overtaking_score=0.58,
        pit_loss_seconds=20.5,
        drs_zones=3,
        base_lap_time=89.9,
        layout_style="street_fast",
    ),
    "Australian Grand Prix": TrackProfile(
        name="Australian Grand Prix",
        country="Australia",
        laps=58,
        length_km=5.278,
        track_type="street",
        difficulty=0.66,
        overtaking_score=0.52,
        pit_loss_seconds=21.0,
        drs_zones=4,
        base_lap_time=81.2,
        layout_style="park",
    ),
    "Japanese Grand Prix": TrackProfile(
        name="Japanese Grand Prix",
        country="Japan",
        laps=53,
        length_km=5.807,
        track_type="high-speed",
        difficulty=0.81,
        overtaking_score=0.43,
        pit_loss_seconds=21.8,
        drs_zones=1,
        base_lap_time=90.5,
        layout_style="flowing",
    ),
    "Monaco Grand Prix": TrackProfile(
        name="Monaco Grand Prix",
        country="Monaco",
        laps=78,
        length_km=3.337,
        track_type="street",
        difficulty=0.91,
        overtaking_score=0.20,
        pit_loss_seconds=19.5,
        drs_zones=1,
        base_lap_time=73.4,
        layout_style="harbor",
    ),
    "British Grand Prix": TrackProfile(
        name="British Grand Prix",
        country="United Kingdom",
        laps=52,
        length_km=5.891,
        track_type="high-speed",
        difficulty=0.79,
        overtaking_score=0.65,
        pit_loss_seconds=20.9,
        drs_zones=2,
        base_lap_time=89.2,
        layout_style="airfield",
    ),
    "Belgian Grand Prix": TrackProfile(
        name="Belgian Grand Prix",
        country="Belgium",
        laps=44,
        length_km=7.004,
        track_type="high-speed",
        difficulty=0.83,
        overtaking_score=0.68,
        pit_loss_seconds=22.1,
        drs_zones=2,
        base_lap_time=109.8,
        layout_style="forest",
    ),
    "Italian Grand Prix": TrackProfile(
        name="Italian Grand Prix",
        country="Italy",
        laps=53,
        length_km=5.793,
        track_type="high-speed",
        difficulty=0.58,
        overtaking_score=0.74,
        pit_loss_seconds=23.0,
        drs_zones=2,
        base_lap_time=81.5,
        layout_style="ovalish",
    ),
    "Singapore Grand Prix": TrackProfile(
        name="Singapore Grand Prix",
        country="Singapore",
        laps=62,
        length_km=4.940,
        track_type="street",
        difficulty=0.88,
        overtaking_score=0.37,
        pit_loss_seconds=26.5,
        drs_zones=3,
        base_lap_time=102.1,
        layout_style="night_street",
    ),
    "United States Grand Prix": TrackProfile(
        name="United States Grand Prix",
        country="United States",
        laps=56,
        length_km=5.513,
        track_type="technical",
        difficulty=0.67,
        overtaking_score=0.69,
        pit_loss_seconds=20.7,
        drs_zones=2,
        base_lap_time=95.0,
        layout_style="rollercoaster",
    ),
    "Mexico City Grand Prix": TrackProfile(
        name="Mexico City Grand Prix",
        country="Mexico",
        laps=71,
        length_km=4.304,
        track_type="technical",
        difficulty=0.61,
        overtaking_score=0.77,
        pit_loss_seconds=19.8,
        drs_zones=3,
        base_lap_time=79.6,
        layout_style="stadium",
    ),
    "Las Vegas Grand Prix": TrackProfile(
        name="Las Vegas Grand Prix",
        country="United States",
        laps=50,
        length_km=6.201,
        track_type="street",
        difficulty=0.72,
        overtaking_score=0.73,
        pit_loss_seconds=24.6,
        drs_zones=2,
        base_lap_time=96.3,
        layout_style="strip",
    ),
    "Qatar Grand Prix": TrackProfile(
        name="Qatar Grand Prix",
        country="Qatar",
        laps=57,
        length_km=5.419,
        track_type="high-speed",
        difficulty=0.69,
        overtaking_score=0.59,
        pit_loss_seconds=21.4,
        drs_zones=1,
        base_lap_time=84.8,
        layout_style="desert_flow",
    ),
    "Abu Dhabi Grand Prix": TrackProfile(
        name="Abu Dhabi Grand Prix",
        country="UAE",
        laps=58,
        length_km=5.281,
        track_type="technical",
        difficulty=0.64,
        overtaking_score=0.66,
        pit_loss_seconds=22.6,
        drs_zones=2,
        base_lap_time=88.9,
        layout_style="marina",
    ),
    "Barcelona Grand Prix": TrackProfile(
        name="Barcelona Grand Prix",
        country="Spain",
        laps=66,
        length_km=4.657,
        track_type="technical",
        difficulty=0.70,
        overtaking_score=0.48,
        pit_loss_seconds=21.5,
        drs_zones=2,
        base_lap_time=80.1,
        layout_style="technical",
    ),
    "Spanish Grand Prix": TrackProfile(
        name="Spanish Grand Prix",
        country="Spain",
        laps=66,
        length_km=4.657,
        track_type="technical",
        difficulty=0.70,
        overtaking_score=0.48,
        pit_loss_seconds=21.5,
        drs_zones=2,
        base_lap_time=80.1,
        layout_style="technical",
    ),
    "Chinese Grand Prix": TrackProfile(
        name="Chinese Grand Prix",
        country="China",
        laps=56,
        length_km=5.451,
        track_type="technical",
        difficulty=0.65,
        overtaking_score=0.62,
        pit_loss_seconds=22.0,
        drs_zones=2,
        base_lap_time=95.5,
        layout_style="stadium",
    ),
    "Dutch Grand Prix": TrackProfile(
        name="Dutch Grand Prix",
        country="Netherlands",
        laps=72,
        length_km=4.259,
        track_type="high-speed",
        difficulty=0.75,
        overtaking_score=0.40,
        pit_loss_seconds=20.8,
        drs_zones=2,
        base_lap_time=72.9,
        layout_style="dunes",
    ),
    "Hungarian Grand Prix": TrackProfile(
        name="Hungarian Grand Prix",
        country="Hungary",
        laps=70,
        length_km=4.381,
        track_type="technical",
        difficulty=0.72,
        overtaking_score=0.35,
        pit_loss_seconds=21.2,
        drs_zones=1,
        base_lap_time=79.7,
        layout_style="twisty",
    ),
    "Miami Grand Prix": TrackProfile(
        name="Miami Grand Prix",
        country="United States",
        laps=57,
        length_km=5.412,
        track_type="street",
        difficulty=0.68,
        overtaking_score=0.64,
        pit_loss_seconds=22.8,
        drs_zones=3,
        base_lap_time=91.3,
        layout_style="stadium",
    ),
    "São Paulo Grand Prix": TrackProfile(
        name="São Paulo Grand Prix",
        country="Brazil",
        laps=71,
        length_km=4.309,
        track_type="technical",
        difficulty=0.73,
        overtaking_score=0.71,
        pit_loss_seconds=20.6,
        drs_zones=2,
        base_lap_time=72.0,
        layout_style="undulating",
    ),
    "Austrian Grand Prix": TrackProfile(
        name="Austrian Grand Prix",
        country="Austria",
        laps=71,
        length_km=4.318,
        track_type="high-speed",
        difficulty=0.63,
        overtaking_score=0.72,
        pit_loss_seconds=20.2,
        drs_zones=3,
        base_lap_time=66.5,
        layout_style="mountain",
    ),
    "Azerbaijan Grand Prix": TrackProfile(
        name="Azerbaijan Grand Prix",
        country="Azerbaijan",
        laps=51,
        length_km=6.003,
        track_type="street",
        difficulty=0.76,
        overtaking_score=0.67,
        pit_loss_seconds=23.5,
        drs_zones=2,
        base_lap_time=103.5,
        layout_style="street_fast",
    ),
    "Canadian Grand Prix": TrackProfile(
        name="Canadian Grand Prix",
        country="Canada",
        laps=70,
        length_km=4.361,
        track_type="street",
        difficulty=0.67,
        overtaking_score=0.69,
        pit_loss_seconds=21.9,
        drs_zones=2,
        base_lap_time=74.8,
        layout_style="island",
    ),
}

DEFAULT_TRACK = TRACK_PROFILES["Bahrain Grand Prix"]

TEAM_COLORS: dict[str, tuple[int, int, int]] = {
    "Red Bull Racing": (30, 65, 255),
    "Ferrari": (220, 0, 0),
    "Mercedes": (0, 190, 170),
    "McLaren": (255, 135, 0),
    "Aston Martin": (0, 108, 96),
    "Alpine": (0, 144, 255),
    "Williams": (0, 90, 255),
    "RB": (70, 85, 255),
    "Sauber": (0, 214, 63),
    "Haas F1 Team": (180, 180, 180),
    "Unknown": (255, 255, 255),
}

DRIVER_SKILL_PRIOR: dict[str, float] = {
    "VER": 0.97,
    "LEC": 0.90,
    "HAM": 0.89,
    "NOR": 0.91,
    "RUS": 0.88,
    "SAI": 0.87,
    "ALO": 0.86,
    "PIA": 0.86,
    "PER": 0.84,
    "GAS": 0.78,
    "ALB": 0.79,
    "OCO": 0.77,
    "TSU": 0.76,
    "HUL": 0.75,
    "BOT": 0.74,
    "STR": 0.72,
    "MAG": 0.73,
    "ZHO": 0.71,
    "RIC": 0.76,
    "SAR": 0.68,
    "Unknown": 0.70,
}

TEAM_PERFORMANCE_PRIOR: dict[str, float] = {
    "Red Bull Racing": 0.95,
    "Ferrari": 0.92,
    "Mercedes": 0.90,
    "McLaren": 0.91,
    "Aston Martin": 0.82,
    "Alpine": 0.76,
    "Williams": 0.72,
    "RB": 0.74,
    "Sauber": 0.69,
    "Haas F1 Team": 0.68,
    "Unknown": 0.70,
}

TIRE_DEGRADATION_PER_LAP: dict[str, float] = {
    "SOFT": 0.034,
    "MEDIUM": 0.024,
    "HARD": 0.017,
    "INTERMEDIATE": 0.022,
    "WET": 0.020,
    "UNKNOWN": 0.026,
}

PIT_STOP_BASE_SECONDS = 2.4
SAFETY_CAR_LAP_MULTIPLIER = 1.28
DRS_OVERTAKE_BONUS = 0.10


def get_track_profile(track_name: str) -> TrackProfile:
    """Return a known track profile, using a fuzzy fallback when needed."""
    direct = TRACK_PROFILES.get(track_name)
    if direct is not None:
        return direct

    lowered = track_name.lower()
    best: TrackProfile | None = None
    best_score = 0
    for profile in TRACK_PROFILES.values():
        profile_lower = profile.name.lower()
        if lowered == profile_lower:
            return profile
        # Score by token overlap
        t1 = set(lowered.split())
        t2 = set(profile_lower.split())
        score = len(t1 & t2)
        if score > best_score:
            best_score = score
            best = profile

    return best if best is not None else DEFAULT_TRACK


def list_track_names() -> list[str]:
    """Return sorted track names used by the interactive menu."""
    return sorted(TRACK_PROFILES.keys())

