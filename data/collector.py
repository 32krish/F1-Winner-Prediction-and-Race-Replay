"""Historical data collection with FastF1 + robust synthetic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from utils.config import (
    CACHE_DIR,
    DRIVER_SKILL_PRIOR,
    TEAM_PERFORMANCE_PRIOR,
    TRACK_PROFILES,
    TrackProfile,
    get_track_profile,
)
from utils.logger import get_logger


try:
    import fastf1
except Exception:  # pragma: no cover - handled as runtime fallback
    fastf1 = None


RACE_COLUMNS = [
    "source",
    "season",
    "round",
    "event_name",
    "track_name",
    "event_date",
    "driver",
    "team",
    "grid_position",
    "finish_position",
    "points_scored",
    "laps_completed",
    "pit_stop_count",
    "avg_stint_length",
    "avg_lap_time_s",
    "best_lap_time_s",
    "weather_temp_c",
    "weather_rainfall_mm",
    "track_type",
    "track_difficulty",
    "track_overtaking_score",
    "track_length_km",
    "total_laps",
    "compounds_used",
]


LAP_COLUMNS = [
    "source",
    "season",
    "round",
    "event_name",
    "track_name",
    "driver",
    "team",
    "lap",
    "lap_time_s",
    "sector1_s",
    "sector2_s",
    "sector3_s",
    "position",
    "stint",
    "compound",
    "tire_life",
    "pit_stop",
    "weather_temp_c",
    "weather_rainfall_mm",
]


F1_POINT_SYSTEM = {
    1: 25,
    2: 18,
    3: 15,
    4: 12,
    5: 10,
    6: 8,
    7: 6,
    8: 4,
    9: 2,
    10: 1,
}


DEFAULT_LINEUP = {
    "VER": "Red Bull Racing",
    "PER": "Red Bull Racing",
    "LEC": "Ferrari",
    "SAI": "Ferrari",
    "HAM": "Mercedes",
    "RUS": "Mercedes",
    "NOR": "McLaren",
    "PIA": "McLaren",
    "ALO": "Aston Martin",
    "STR": "Aston Martin",
    "GAS": "Alpine",
    "OCO": "Alpine",
    "ALB": "Williams",
    "SAR": "Williams",
    "TSU": "RB",
    "RIC": "RB",
    "BOT": "Sauber",
    "ZHO": "Sauber",
    "MAG": "Haas F1 Team",
    "HUL": "Haas F1 Team",
}


@dataclass
class CollectedData:
    """Container for race-level and lap-level datasets."""

    race_df: pd.DataFrame
    lap_df: pd.DataFrame
    source: str


class FastF1DataCollector:
    """Collect F1 historical race and lap data from FastF1."""

    def __init__(
        self,
        cache_dir: Path | str = CACHE_DIR,
        force_synthetic: bool = False,
    ) -> None:
        self.logger = get_logger("f1_prediction.collector")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.fastf1_available = (
            fastf1 is not None
        ) and (not force_synthetic)

        if self.fastf1_available:
            fastf1.Cache.enable_cache(str(self.cache_dir))

    def list_tracks_for_season(self, season: int) -> list[str]:
        """Return only race names that belong to the requested season."""

        if not self.fastf1_available:
            self.logger.warning(
                "FastF1 is unavailable. Cannot determine season-specific tracks."
            )
            return []

        try:
            schedule = fastf1.get_event_schedule(
                season,
                include_testing=False,
            )

            schedule = schedule.dropna(
                subset=["EventName", "EventDate"]
            ).copy()

            schedule["EventDate"] = pd.to_datetime(
                schedule["EventDate"],
                errors="coerce",
            )

            schedule = schedule.dropna(
                subset=["EventDate"]
            )

            schedule = schedule[
                schedule["EventDate"].dt.year == season
            ]

            tracks = (
                schedule["EventName"]
                .astype(str)
                .str.strip()
                .unique()
                .tolist()
            )

            return sorted(tracks)

        except Exception as error:
            self.logger.warning(
                "Could not fetch schedule for %s (%s).",
                season,
                error,
            )
            return []

    def get_current_driver_pool(self, season: int) -> pd.DataFrame:
        """Return the latest known driver/team pool for a season."""

        # Prefer a verified local roster before making FastF1 API requests.
        roster_path = (
            Path(__file__).resolve().parent
            / "driver_rosters"
            / f"{season}.csv"
        )

        if roster_path.is_file():
            try:
                pool = pd.read_csv(roster_path)
                required = {"driver", "team"}

                if not required.issubset(pool.columns):
                    raise ValueError("Roster must contain driver and team columns.")

                pool = pool[["driver", "team"]].copy()
                pool["driver"] = pool["driver"].astype(str).str.strip()
                pool["team"] = pool["team"].astype(str).str.strip()

                pool = pool[
                    pool["driver"].ne("")
                    & pool["team"].ne("")
                    & pool["driver"].ne("nan")
                    & pool["team"].ne("nan")
                ].drop_duplicates(subset=["driver"]).reset_index(drop=True)

                if len(pool) < 16:
                    raise ValueError(
                        f"Roster contains only {len(pool)} valid drivers."
                    )

                self.logger.info(
                    "Loaded verified local driver roster for %s: %s drivers.",
                    season,
                    len(pool),
                )
                return pool

            except Exception as error:
                self.logger.warning(
                    "Could not load local driver roster for %s: %s",
                    season,
                    error,
                )

        if not self.fastf1_available:
            self.logger.warning(
                "FastF1 is unavailable; no verified driver pool for %s.",
                season,
            )
            return pd.DataFrame(columns=["driver", "team"])

        try:
            schedule = fastf1.get_event_schedule(
                season, include_testing=False
            )

            schedule = schedule.dropna(
                subset=["EventName", "EventDate"]
            ).copy()

            schedule["EventDate"] = pd.to_datetime(
                schedule["EventDate"], errors="coerce"
            )

            schedule = schedule.dropna(
                subset=["EventDate"]
            ).sort_values("EventDate", ascending=False)

            for _, event in schedule.iterrows():
                event_name = str(event["EventName"])

                try:
                    session = fastf1.get_session(
                        season, event_name, "R"
                    )
                    session.load(
                        telemetry=False,
                        weather=False,
                        laps=False,
                        messages=False,
                    )

                    results = session.results

                    if results is None or results.empty:
                        continue

                    if not {"Abbreviation", "TeamName"}.issubset(results.columns):
                        continue

                    pool = results[
                        ["Abbreviation", "TeamName"]
                    ].copy()

                    pool.columns = ["driver", "team"]
                    pool["driver"] = pool["driver"].astype(str).str.strip()
                    pool["team"] = pool["team"].astype(str).str.strip()

                    pool = pool[
                        (pool["driver"] != "")
                        & (pool["driver"] != "nan")
                    ].drop_duplicates(
                        subset=["driver"]
                    ).reset_index(drop=True)

                    if not pool.empty:
                        self.logger.info(
                            "Current driver pool for %s obtained from %s: %s drivers.",
                            season, event_name, len(pool),
                        )
                        return pool

                except Exception as error:
                    self.logger.debug(
                        "Could not use %s %s for driver pool: %s",
                        season, event_name, error,
                    )

        except Exception as error:
            self.logger.warning(
                "Could not determine current driver pool for %s: %s",
                season, error,
            )

        self.logger.warning(
            "No verified driver pool is available for season %s.", season
        )

        return pd.DataFrame(columns=["driver", "team"])
    def collect_historical_data(
        self,
        end_season: int,
        seasons_back: int = 5,
        target_track: Optional[str] = None,
    ) -> CollectedData:
        """Collect data using FastF1, precomputed data, or synthetic fallback."""

        start_season = max(2018, end_season - seasons_back + 1)
        seasons = list(range(start_season, end_season + 1))

        if self.fastf1_available:
            race_df, lap_df = self._collect_from_fastf1(
                seasons,
                target_track=target_track,
            )

            if not race_df.empty and not lap_df.empty:
                if target_track:
                    race_match = race_df[
                        race_df["season"].eq(end_season)
                        & race_df["track_name"].astype(str).str.casefold().eq(
                            target_track.casefold()
                        )
                    ]

                    lap_match = lap_df[
                        lap_df["season"].eq(end_season)
                        & lap_df["track_name"].astype(str).str.casefold().eq(
                            target_track.casefold()
                        )
                    ]

                    if not race_match.empty and not lap_match.empty:
                        self.logger.info(
                            "Collected FastF1 data: %s race rows, %s lap rows.",
                            len(race_df),
                            len(lap_df),
                        )
                        return CollectedData(
                            race_df=race_df,
                            lap_df=lap_df,
                            source="fastf1",
                        )

                    self.logger.warning(
                        "Requested race missing from FastF1 data. "
                        "Checking precomputed data."
                    )
                else:
                    return CollectedData(
                        race_df=race_df,
                        lap_df=lap_df,
                        source="fastf1",
                    )
            else:
                self.logger.warning(
                    "FastF1 returned incomplete data. "
                    "Checking precomputed data."
                )
        else:
            self.logger.warning(
                "FastF1 unavailable. Checking precomputed data."
            )

        precomputed = self._load_precomputed_data(
            seasons=seasons,
            end_season=end_season,
            target_track=target_track,
        )

        if precomputed is not None:
            return precomputed

        self.logger.warning(
            "No suitable precomputed data found. Using synthetic fallback."
        )

        race_df, lap_df = self._generate_synthetic_data(
            seasons,
            target_track=target_track,
        )

        return CollectedData(
            race_df=race_df,
            lap_df=lap_df,
            source="synthetic",
        )

    def _load_precomputed_data(
        self,
        seasons: list[int],
        end_season: int,
        target_track: Optional[str],
    ) -> Optional[CollectedData]:
        """Load verified precomputed Austrian GP FastF1 records."""

        if not target_track:
            return None

        if target_track.casefold() != "austrian grand prix":
            return None

        precomputed_dir = (
            Path(__file__).resolve().parent / "precomputed"
        )

        race_path = precomputed_dir / "austrian_gp_races_2022_2026.csv"
        lap_path = precomputed_dir / "austrian_gp_laps_2022_2026.csv"

        if not race_path.is_file() or not lap_path.is_file():
            self.logger.warning("Precomputed CSV files are missing.")
            return None

        try:
            race_df = pd.read_csv(race_path)
            lap_df = pd.read_csv(lap_path)

            missing_race = set(RACE_COLUMNS) - set(race_df.columns)
            missing_lap = set(LAP_COLUMNS) - set(lap_df.columns)

            if missing_race or missing_lap:
                self.logger.error(
                    "Precomputed schema mismatch. Race missing: %s; "
                    "Lap missing: %s",
                    sorted(missing_race),
                    sorted(missing_lap),
                )
                return None

            race_df = race_df[
                race_df["season"].isin(seasons)
            ].copy()

            lap_df = lap_df[
                lap_df["season"].isin(seasons)
            ].copy()

            race_mask = (
                race_df["season"].eq(end_season)
                & race_df["track_name"].astype(str).str.casefold().eq(
                    target_track.casefold()
                )
            )

            lap_mask = (
                lap_df["season"].eq(end_season)
                & lap_df["track_name"].astype(str).str.casefold().eq(
                    target_track.casefold()
                )
            )

            if not race_mask.any() or not lap_mask.any():
                self.logger.warning(
                    "Precomputed data does not contain %s %s.",
                    end_season,
                    target_track,
                )
                return None

            race_df["source"] = "fastf1_precomputed"
            lap_df["source"] = "fastf1_precomputed"

            self.logger.info(
                "Loaded precomputed data: %s race rows, %s lap rows.",
                len(race_df),
                len(lap_df),
            )

            return CollectedData(
                race_df=race_df,
                lap_df=lap_df,
                source="fastf1_precomputed",
            )

        except Exception:
            self.logger.exception(
                "Failed to load precomputed Austrian GP data."
            )
            return None
    def _collect_from_fastf1(
        self,
        seasons: list[int],
        target_track: Optional[str] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Internal FastF1 extraction loop with per-session failure isolation."""

        race_rows: list[dict] = []
        lap_rows: list[dict] = []

        consecutive_failures = 0

        for season in seasons:

            try:
                schedule = fastf1.get_event_schedule(
                    season,
                    include_testing=False,
                )

            except Exception as error:
                self.logger.warning(
                    "Skipping season %s (schedule failed: %s).",
                    season,
                    error,
                )

                consecutive_failures += 1
                continue

            for _, event in schedule.iterrows():

                event_name = str(
                    event.get(
                        "EventName",
                        "Unknown GP",
                    )
                )

                if (
                    target_track
                    and target_track.lower()
                    not in event_name.lower()
                ):
                    continue

                round_number = int(
                    event.get(
                        "RoundNumber",
                        0,
                    )
                    or 0
                )

                event_date = event.get(
                    "EventDate"
                )

                try:
                    session = fastf1.get_session(
                        season,
                        event_name,
                        "R",
                    )

                    session.load(
                        telemetry=False,
                        weather=True,
                        laps=True,
                        messages=False,
                    )

                except Exception as error:
                    self.logger.warning(
                        "Session load failed for %s %s (%s).",
                        season,
                        event_name,
                        error,
                    )

                    consecutive_failures += 1

                    continue

                try:
                    results = session.results
                    laps = session.laps

                except Exception as error:
                    self.logger.warning(
                        "Session data unavailable for %s %s (%s).",
                        season,
                        event_name,
                        error,
                    )

                    consecutive_failures += 1

                    continue

                if (
                    results is None
                    or laps is None
                    or results.empty
                    or laps.empty
                ):
                    consecutive_failures += 1
                    continue

                # Reset after successfully loading a valid race session.
                consecutive_failures = 0

                weather_temp, rainfall = (
                    self._extract_weather_snapshot(
                        session
                    )
                )

                track_profile = get_track_profile(
                    event_name
                )

                driver_col = (
                    "Driver"
                    if "Driver" in laps.columns
                    else "DriverNumber"
                )

                for _, result_row in results.iterrows():

                    driver_code = str(
                        result_row.get(
                            "Abbreviation",
                            result_row.get(
                                "DriverNumber",
                                "UNK",
                            ),
                        )
                    )

                    team_name = str(
                        result_row.get(
                            "TeamName",
                            result_row.get(
                                "Team",
                                "Unknown",
                            ),
                        )
                    )

                    if driver_col == "Driver":
                        driver_laps = laps[
                            laps["Driver"]
                            == driver_code
                        ].copy()

                    else:
                        driver_laps = laps[
                            laps["DriverNumber"]
                            == result_row.get(
                                "DriverNumber"
                            )
                        ].copy()

                    if driver_laps.empty:
                        continue

                    driver_laps = driver_laps.sort_values(
                        "LapNumber"
                    )

                    race_rows.append(
                        self._build_race_row(
                            season=season,
                            round_number=round_number,
                            event_name=event_name,
                            event_date=event_date,
                            driver_code=driver_code,
                            team_name=team_name,
                            result_row=result_row,
                            driver_laps=driver_laps,
                            weather_temp=weather_temp,
                            rainfall=rainfall,
                            track_profile=track_profile,
                        )
                    )

                    lap_rows.extend(
                        self._build_lap_rows(
                            season=season,
                            round_number=round_number,
                            event_name=event_name,
                            driver_code=driver_code,
                            team_name=team_name,
                            driver_laps=driver_laps,
                            weather_temp=weather_temp,
                            rainfall=rainfall,
                        )
                    )

                    consecutive_failures = 0

        race_df = pd.DataFrame(
            race_rows,
            columns=RACE_COLUMNS,
        )

        lap_df = pd.DataFrame(
            lap_rows,
            columns=LAP_COLUMNS,
        )

        return race_df, lap_df

    def _build_race_row(
        self,
        season: int,
        round_number: int,
        event_name: str,
        event_date: object,
        driver_code: str,
        team_name: str,
        result_row: pd.Series,
        driver_laps: pd.DataFrame,
        weather_temp: float,
        rainfall: float,
        track_profile: TrackProfile,
    ) -> dict:
        """Create one race-level row for a driver."""

        lap_time_seconds = (
            pd.to_timedelta(
                driver_laps["LapTime"],
                errors="coerce",
            ).dt.total_seconds()
        )

        valid_lap_times = lap_time_seconds[
            lap_time_seconds.notna()
            & (lap_time_seconds > 0.0)
        ]

        compounds = (
            driver_laps["Compound"]
            .dropna()
            .astype(str)
            .map(self._normalize_compound)
            .unique()
            .tolist()
            if "Compound" in driver_laps.columns
            else []
        )

        stint_lengths = (
            driver_laps.groupby(
                "Stint",
                as_index=False,
            )["LapNumber"]
            .count()["LapNumber"]
            if "Stint" in driver_laps.columns
            else pd.Series(dtype=float)
        )

        row = {
            "source": "fastf1",
            "season": int(season),
            "round": int(round_number),
            "event_name": event_name,
            "track_name": event_name,
            "event_date": (
                pd.to_datetime(event_date)
                if event_date is not None
                else pd.NaT
            ),
            "driver": driver_code,
            "team": team_name,
            "grid_position": self._safe_int(
                result_row.get("GridPosition"),
                default=20,
            ),
            "finish_position": self._safe_int(
                result_row.get("Position"),
                default=20,
            ),
            "points_scored": float(
                result_row.get(
                    "Points",
                    0.0,
                )
                or 0.0
            ),
            "laps_completed": int(
                len(valid_lap_times)
            ),
            "pit_stop_count": int(
                driver_laps["PitInTime"].notna().sum()
                if "PitInTime" in driver_laps.columns
                else 0
            ),
            "avg_stint_length": float(
                stint_lengths.mean()
                if not stint_lengths.empty
                else 0.0
            ),
            "avg_lap_time_s": float(
                valid_lap_times.mean()
                if not valid_lap_times.empty
                else np.nan
            ),
            "best_lap_time_s": float(
                valid_lap_times.min()
                if not valid_lap_times.empty
                else np.nan
            ),
            "weather_temp_c": float(
                weather_temp
            ),
            "weather_rainfall_mm": float(
                rainfall
            ),
            "track_type": track_profile.track_type,
            "track_difficulty": float(
                track_profile.difficulty
            ),
            "track_overtaking_score": float(
                track_profile.overtaking_score
            ),
            "track_length_km": float(
                track_profile.length_km
            ),
            "total_laps": int(
                track_profile.laps
            ),
            "compounds_used": (
                ",".join(
                    sorted(set(compounds))
                )
                if compounds
                else "UNKNOWN"
            ),
        }

        return row

    def _build_lap_rows(
        self,
        season: int,
        round_number: int,
        event_name: str,
        driver_code: str,
        team_name: str,
        driver_laps: pd.DataFrame,
        weather_temp: float,
        rainfall: float,
    ) -> list[dict]:
        """Create lap-level rows for one driver session."""

        rows: list[dict] = []

        for _, lap_row in driver_laps.iterrows():

            lap_number = self._safe_int(
                lap_row.get("LapNumber"),
                default=0,
            )

            lap_time_s = self._safe_seconds(
                lap_row.get("LapTime")
            )

            if (
                lap_number <= 0
                or np.isnan(lap_time_s)
            ):
                continue

            tire_life = lap_row.get(
                "TyreLife"
            )

            if pd.isna(tire_life):
                tire_life = lap_number

            rows.append(
                {
                    "source": "fastf1",
                    "season": int(season),
                    "round": int(round_number),
                    "event_name": event_name,
                    "track_name": event_name,
                    "driver": driver_code,
                    "team": team_name,
                    "lap": int(lap_number),
                    "lap_time_s": float(lap_time_s),
                    "sector1_s": self._safe_seconds(
                        lap_row.get(
                            "Sector1Time"
                        )
                    ),
                    "sector2_s": self._safe_seconds(
                        lap_row.get(
                            "Sector2Time"
                        )
                    ),
                    "sector3_s": self._safe_seconds(
                        lap_row.get(
                            "Sector3Time"
                        )
                    ),
                    "position": self._safe_int(
                        lap_row.get("Position"),
                        default=20,
                    ),
                    "stint": self._safe_int(
                        lap_row.get("Stint"),
                        default=1,
                    ),
                    "compound": self._normalize_compound(
                        lap_row.get("Compound")
                    ),
                    "tire_life": float(
                        tire_life
                    ),
                    "pit_stop": bool(
                        pd.notna(
                            lap_row.get(
                                "PitInTime"
                            )
                        )
                        or pd.notna(
                            lap_row.get(
                                "PitOutTime"
                            )
                        )
                    ),
                    "weather_temp_c": float(
                        weather_temp
                    ),
                    "weather_rainfall_mm": float(
                        rainfall
                    ),
                }
            )

        return rows

    def _extract_weather_snapshot(
        self,
        session: object,
    ) -> tuple[float, float]:
        """Get aggregate weather from a loaded FastF1 session."""

        weather_data = getattr(
            session,
            "weather_data",
            None,
        )

        if (
            weather_data is None
            or len(weather_data) == 0
        ):
            return 28.0, 0.0

        temp = float(
            weather_data.get(
                "AirTemp",
                pd.Series([28.0]),
            ).dropna().mean()
        )

        rain = float(
            weather_data.get(
                "Rainfall",
                pd.Series([0.0]),
            ).dropna().mean()
        )

        return temp, rain

    def _generate_synthetic_data(
        self,
        seasons: list[int],
        target_track: Optional[str] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate realistic offline fallback data."""

        rng = np.random.default_rng(2026)

        race_rows: list[dict] = []
        lap_rows: list[dict] = []

        candidate_tracks = list(
            TRACK_PROFILES.values()
        )

        for season in seasons:

            season_tracks = rng.choice(
                candidate_tracks,
                size=min(
                    12,
                    len(candidate_tracks),
                ),
                replace=False,
            )

            season_tracks = sorted(
                season_tracks,
                key=lambda p: p.name,
            )

            for round_number, track_profile in enumerate(
                season_tracks,
                start=1,
            ):

                if (
                    target_track
                    and target_track.lower()
                    not in track_profile.name.lower()
                ):
                    continue

                race_data, lap_data = (
                    self._simulate_synthetic_race(
                        season=season,
                        round_number=round_number,
                        track_profile=track_profile,
                        rng=rng,
                    )
                )

                race_rows.extend(race_data)
                lap_rows.extend(lap_data)

        race_df = pd.DataFrame(
            race_rows,
            columns=RACE_COLUMNS,
        )

        lap_df = pd.DataFrame(
            lap_rows,
            columns=LAP_COLUMNS,
        )

        return race_df, lap_df

    def _simulate_synthetic_race(
        self,
        season: int,
        round_number: int,
        track_profile: TrackProfile,
        rng: np.random.Generator,
    ) -> tuple[list[dict], list[dict]]:
        """Simulate one synthetic race with realistic variability."""

        drivers = list(
            DEFAULT_LINEUP.keys()
        )

        qualities: list[
            tuple[str, str, float, float, float]
        ] = []

        for driver in drivers:

            team = DEFAULT_LINEUP[driver]

            skill = DRIVER_SKILL_PRIOR.get(
                driver,
                DRIVER_SKILL_PRIOR["Unknown"],
            )

            team_perf = TEAM_PERFORMANCE_PRIOR.get(
                team,
                TEAM_PERFORMANCE_PRIOR["Unknown"],
            )

            qual_score = (
                0.67 * skill
                + 0.33 * team_perf
                + rng.normal(
                    0.0,
                    0.03,
                )
            )

            race_score = (
                0.60 * skill
                + 0.40 * team_perf
                + rng.normal(
                    0.0,
                    0.05,
                )
            )

            qualities.append(
                (
                    driver,
                    team,
                    qual_score,
                    race_score,
                    skill,
                )
            )

        grid_sorted = sorted(
            qualities,
            key=lambda row: row[2],
            reverse=True,
        )

        race_sorted = sorted(
            qualities,
            key=lambda row: row[3],
            reverse=True,
        )

        grid_positions = {
            driver: idx
            for idx, (
                driver,
                *_rest,
            ) in enumerate(
                grid_sorted,
                start=1,
            )
        }

        finish_positions = {
            driver: idx
            for idx, (
                driver,
                *_rest,
            ) in enumerate(
                race_sorted,
                start=1,
            )
        }

        event_date = (
            datetime(season, 3, 1)
            + pd.Timedelta(
                days=round_number * 14
            )
        )

        weather_temp = float(
            26.0
            + 8.0 * rng.random()
        )

        rainfall = float(
            max(
                0.0,
                rng.normal(
                    0.05,
                    0.08,
                ),
            )
        )

        laps = track_profile.laps

        race_rows: list[dict] = []
        lap_rows: list[dict] = []

        for (
            driver,
            team,
            _,
            race_score,
            skill,
        ) in qualities:

            grid_pos = grid_positions[
                driver
            ]

            finish_pos = finish_positions[
                driver
            ]

            points = self._points_for_finish(
                finish_pos
            )

            pit_stop_count = (
                2
                if (
                    track_profile.track_type
                    == "street"
                    and laps > 60
                )
                else 1
            )

            if (
                track_profile.difficulty > 0.8
                and rng.random() < 0.45
            ):
                pit_stop_count += 1

            pit_laps = self._synthetic_pit_laps(
                laps,
                pit_stop_count,
                rng,
            )

            compounds = self._synthetic_compounds(
                pit_stop_count,
                rainfall,
            )

            mean_lap_time = (
                track_profile.base_lap_time
                + (1.0 - race_score) * 8.5
                + (
                    grid_pos - finish_pos
                ) * 0.08
                + rng.normal(
                    0.0,
                    0.7,
                )
            )

            best_lap_time = (
                mean_lap_time
                - rng.uniform(
                    0.8,
                    1.9,
                )
            )

            avg_stint_length = float(
                laps
                / max(
                    1,
                    pit_stop_count + 1,
                )
            )

            race_rows.append(
                {
                    "source": "synthetic",
                    "season": season,
                    "round": round_number,
                    "event_name": track_profile.name,
                    "track_name": track_profile.name,
                    "event_date": event_date,
                    "driver": driver,
                    "team": team,
                    "grid_position": grid_pos,
                    "finish_position": finish_pos,
                    "points_scored": points,
                    "laps_completed": laps,
                    "pit_stop_count": pit_stop_count,
                    "avg_stint_length": avg_stint_length,
                    "avg_lap_time_s": mean_lap_time,
                    "best_lap_time_s": best_lap_time,
                    "weather_temp_c": weather_temp,
                    "weather_rainfall_mm": rainfall,
                    "track_type": track_profile.track_type,
                    "track_difficulty": track_profile.difficulty,
                    "track_overtaking_score": track_profile.overtaking_score,
                    "track_length_km": track_profile.length_km,
                    "total_laps": track_profile.laps,
                    "compounds_used": ",".join(
                        compounds
                    ),
                }
            )

            tire_age = 0
            stint = 1
            compound_index = 0

            for lap in range(
                1,
                laps + 1,
            ):

                if lap in pit_laps:
                    stint += 1
                    tire_age = 0
                    compound_index = min(
                        compound_index + 1,
                        len(compounds) - 1,
                    )

                compound = compounds[
                    compound_index
                ]

                tire_age += 1

                degradation = (
                    tire_age
                    * (
                        0.045
                        if compound == "SOFT"
                        else 0.03
                        if compound == "MEDIUM"
                        else 0.022
                    )
                )

                weather_penalty = (
                    rainfall
                    * rng.uniform(
                        0.0,
                        2.1,
                    )
                )

                pace_noise = rng.normal(
                    0.0,
                    0.35
                    + track_profile.difficulty
                    * 0.25,
                )

                lap_time = (
                    mean_lap_time
                    + degradation
                    + weather_penalty
                    + pace_noise
                )

                if lap in pit_laps:
                    lap_time += (
                        track_profile.pit_loss_seconds
                    )

                trend_position = (
                    grid_pos
                    + (
                        finish_pos
                        - grid_pos
                    )
                    * (lap / laps)
                )

                position = int(
                    np.clip(
                        round(
                            trend_position
                            + rng.normal(
                                0.0,
                                1.2,
                            )
                        ),
                        1,
                        len(drivers),
                    )
                )

                lap_rows.append(
                    {
                        "source": "synthetic",
                        "season": season,
                        "round": round_number,
                        "event_name": track_profile.name,
                        "track_name": track_profile.name,
                        "driver": driver,
                        "team": team,
                        "lap": lap,
                        "lap_time_s": float(
                            max(
                                55.0,
                                lap_time,
                            )
                        ),
                        "sector1_s": float(
                            max(
                                15.0,
                                lap_time
                                * rng.uniform(
                                    0.29,
                                    0.35,
                                ),
                            )
                        ),
                        "sector2_s": float(
                            max(
                                15.0,
                                lap_time
                                * rng.uniform(
                                    0.30,
                                    0.36,
                                ),
                            )
                        ),
                        "sector3_s": float(
                            max(
                                15.0,
                                lap_time
                                * rng.uniform(
                                    0.30,
                                    0.36,
                                ),
                            )
                        ),
                        "position": position,
                        "stint": stint,
                        "compound": compound,
                        "tire_life": float(
                            tire_age
                        ),
                        "pit_stop": lap in pit_laps,
                        "weather_temp_c": weather_temp,
                        "weather_rainfall_mm": rainfall,
                    }
                )

        return race_rows, lap_rows

    def _synthetic_pit_laps(
        self,
        total_laps: int,
        pit_stop_count: int,
        rng: np.random.Generator,
    ) -> list[int]:
        """Generate realistic pit windows for synthetic races."""

        if pit_stop_count <= 0:
            return []

        windows = np.linspace(
            0.25,
            0.78,
            pit_stop_count,
        )

        laps = []

        for center in windows:
            lap = int(
                np.clip(
                    round(
                        total_laps * center
                        + rng.integers(
                            -3,
                            4,
                        )
                    ),
                    5,
                    total_laps - 5,
                )
            )

            laps.append(lap)

        return sorted(
            set(laps)
        )

    def _synthetic_compounds(
        self,
        pit_stop_count: int,
        rainfall: float,
    ) -> list[str]:
        """Create a synthetic compound sequence."""

        if rainfall > 0.45:
            return [
                "INTERMEDIATE",
                "INTERMEDIATE",
                "SOFT",
            ][: pit_stop_count + 1]

        base = [
            "SOFT",
            "MEDIUM",
            "HARD",
        ]

        return base[
            : pit_stop_count + 1
        ]

    def _points_for_finish(
        self,
        finish_position: int,
    ) -> int:
        """Return championship points from finishing position."""

        return F1_POINT_SYSTEM.get(
            int(finish_position),
            0,
        )

    def _normalize_compound(
        self,
        value: object,
    ) -> str:
        """Normalize tire compound labels."""

        if value is None or (
            isinstance(value, float)
            and np.isnan(value)
        ):
            return "UNKNOWN"

        text = str(value).strip().upper()

        aliases = {
            "C1": "HARD",
            "C2": "HARD",
            "C3": "MEDIUM",
            "C4": "SOFT",
            "C5": "SOFT",
            "C6": "SOFT",
            "INTER": "INTERMEDIATE",
        }

        return aliases.get(
            text,
            text,
        )

    def _safe_seconds(
        self,
        value: object,
    ) -> float:
        """Convert timedelta-like values to seconds."""

        if value is None or (
            isinstance(value, float)
            and np.isnan(value)
        ):
            return np.nan

        if hasattr(value, "total_seconds"):
            try:
                return float(
                    value.total_seconds()
                )
            except Exception:
                return np.nan

        try:
            return float(
                pd.to_timedelta(
                    value
                ).total_seconds()
            )
        except Exception:

            try:
                return float(value)
            except Exception:
                return np.nan

    def _safe_int(
        self,
        value: object,
        default: int = 0,
    ) -> int:
        """Safe integer cast with fallback."""

        if value is None or (
            isinstance(value, float)
            and np.isnan(value)
        ):
            return default

        try:
            return int(value)
        except Exception:
            return default
