"""Preprocessing and feature engineering for winner and lap models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from utils.config import (
    DRIVER_SKILL_PRIOR,
    TEAM_PERFORMANCE_PRIOR,
    get_track_profile,
)
from utils.logger import get_logger


@dataclass
class PreparedDatasets:
    """All processed datasets required by training and simulation."""

    race_df: pd.DataFrame
    lap_df: pd.DataFrame
    race_feature_columns: list[str]
    race_numeric_features: list[str]
    race_categorical_features: list[str]
    lap_windows: np.ndarray
    lap_targets: np.ndarray
    lap_feature_names: list[str]
    window_size: int


class DataPreprocessor:
    """Feature engineering for race-level and lap-level datasets."""

    def __init__(self, window_size: int = 6, collector=None) -> None:
        self.window_size = window_size
        self.logger = get_logger("f1_prediction.preprocessor")
        self.collector = collector

    def prepare_datasets(
        self,
        race_df: pd.DataFrame,
        lap_df: pd.DataFrame,
    ) -> PreparedDatasets:
        """Prepare both winner-model and lap-model datasets."""

        clean_race = self._clean_race_df(race_df)
        clean_lap = self._clean_lap_df(lap_df)

        degradation_df = self._build_degradation_features(clean_lap)

        engineered_race = self._engineer_race_features(
            clean_race,
            degradation_df,
        )

        lap_windows, lap_targets, lap_feature_names = (
            self._build_lap_training_windows(
                clean_lap,
                engineered_race,
            )
        )

        numeric_features = [
            "season",
            "round",
            "grid_position",
            "season_progress",
            "driver_races_before",
            "driver_win_rate",
            "driver_podium_rate",
            "driver_avg_finish_before",
            "driver_points_before",
            "team_points_per_race",
            "team_win_rate",
            "qualifying_importance",
            "track_difficulty",
            "track_overtaking_score",
            "weather_temp_c",
            "weather_rainfall_mm",
            "historical_tire_deg_rate",
            "driver_skill_prior",
            "team_perf_prior",
        ]

        categorical_features = [
            "driver",
            "team",
            "track_name",
            "track_type",
        ]

        race_features = numeric_features + categorical_features

        return PreparedDatasets(
            race_df=engineered_race,
            lap_df=clean_lap,
            race_feature_columns=race_features,
            race_numeric_features=numeric_features,
            race_categorical_features=categorical_features,
            lap_windows=lap_windows,
            lap_targets=lap_targets,
            lap_feature_names=lap_feature_names,
            window_size=self.window_size,
        )

    # ------------------------------------------------------------------
    # DRIVER HISTORY FALLBACK
    # ------------------------------------------------------------------

    def _get_fallback_driver_history(
        self,
        season: int,
        drivers: set[str],
    ) -> pd.DataFrame:
        """
        Get the latest available historical feature row for drivers
        who do not have history at the target track.

        This is used mainly for future races where a current driver
        may have joined the grid recently and therefore has no
        historical result at the selected circuit.

        Historical data is collected from all available circuits,
        but only races before the target prediction point are used.
        """

        if self.collector is None or not drivers:
            return pd.DataFrame()

        try:
            fallback_data = self.collector.collect_historical_data(
                end_season=season,
                seasons_back=1,
                target_track=None,
            )

            fallback_race_df = fallback_data.race_df.copy()

            if fallback_race_df.empty:
                return pd.DataFrame()

            fallback_race_df = fallback_race_df[
                fallback_race_df["driver"]
                .astype(str)
                .isin(drivers)
            ].copy()

            if fallback_race_df.empty:
                return pd.DataFrame()

            # Clean the raw fallback race data.
            fallback_clean = self._clean_race_df(
                fallback_race_df
            )

            # We do not need lap-level degradation data here.
            # A fallback driver can safely use the global prior
            # through _engineer_race_features.
            fallback_engineered = self._engineer_race_features(
                fallback_clean,
                pd.DataFrame(
                    columns=[
                        "season",
                        "round",
                        "driver",
                        "historical_tire_deg_rate",
                    ]
                ),
            )

            if fallback_engineered.empty:
                return pd.DataFrame()

            # Use the latest known race for each missing driver.
            fallback_engineered = (
                fallback_engineered
                .sort_values(
                    ["driver", "season", "round"]
                )
                .groupby(
                    "driver",
                    as_index=False,
                )
                .tail(1)
                .reset_index(drop=True)
            )

            return fallback_engineered

        except Exception as error:
            self.logger.warning(
                "Could not build fallback driver history: %s",
                error,
            )
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # RACE CANDIDATES
    # ------------------------------------------------------------------

    def build_race_candidates(
        self,
        race_df: pd.DataFrame,
        target_track: str,
        target_season: int,
        min_drivers: int = 16,
        add_grid_noise: bool = True,
        random_seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Build the pre-race candidate grid for prediction/simulation.

        Rules:

        1. Only races before the target race can provide historical
           model information.

        2. For a completed target race, only drivers who actually
           participated in that target race are candidates.

        3. For a future race, use the latest current-season driver
           pool obtained from FastF1.

        4. Same-track historical data is preferred.

        5. If a current driver has no history at the selected track,
           use that driver's latest available history from another
           circuit.

        6. Target-race finish position and target-race points are
           never used as prediction features.
        """

        if race_df.empty:
            raise ValueError(
                "Race dataframe is empty after preprocessing."
            )

        race_df = race_df.copy()

        # --------------------------------------------------------------
        # Find the target race round.
        # --------------------------------------------------------------

        target_rows = race_df[
            (race_df["season"] == target_season)
            & (
                race_df["track_name"]
                .astype(str)
                .str.lower()
                == str(target_track).lower()
            )
        ].copy()

        target_race_exists = not target_rows.empty

        if target_race_exists:
            target_round = int(
                target_rows["round"].min()
            )
        else:
            season_rows = race_df[
                race_df["season"] == target_season
            ]

            if season_rows.empty:
                target_round = (
                    int(race_df["round"].max()) + 1
                )
            else:
                target_round = (
                    int(season_rows["round"].max()) + 1
                )

        # --------------------------------------------------------------
        # Historical data before target race only.
        # --------------------------------------------------------------

        historical_all = race_df[
            (race_df["season"] < target_season)
            |
            (
                (race_df["season"] == target_season)
                & (race_df["round"] < target_round)
            )
        ].copy()

        if historical_all.empty:
            raise ValueError(
                f"No historical races available before "
                f"{target_season} round {target_round}."
            )

        # --------------------------------------------------------------
        # Same-track historical data.
        # --------------------------------------------------------------

        same_track = historical_all[
            historical_all["track_name"]
            .astype(str)
            .str.lower()
            == str(target_track).lower()
        ].copy()

        if not same_track.empty:
            historical = same_track
        else:
            historical = historical_all.copy()

        # --------------------------------------------------------------
        # Latest feature row per driver at the selected track.
        # --------------------------------------------------------------

        latest_per_driver = (
            historical
            .sort_values(["season", "round"])
            .groupby("driver", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

        # --------------------------------------------------------------
        # COMPLETED TARGET RACE
        #
        # Use the actual target-race driver pool, but DO NOT use
        # finish_position / points from the target race as features.
        # --------------------------------------------------------------

        if target_race_exists:

            candidate_drivers = (
                target_rows["driver"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            candidate_driver_set = set(
                candidate_drivers
            )

            latest_per_driver = latest_per_driver[
                latest_per_driver["driver"]
                .astype(str)
                .isin(candidate_driver_set)
            ].copy()

            # If a driver participated in the target race but has
            # no historical record at this track, fall back to
            # broader historical data.
            missing_drivers = (
                candidate_driver_set
                - set(
                    latest_per_driver["driver"]
                    .astype(str)
                )
            )

            if missing_drivers:
                fallback = (
                    self._get_fallback_driver_history(
                        target_season,
                        missing_drivers,
                    )
                )

                if not fallback.empty:
                    latest_per_driver = pd.concat(
                        [
                            latest_per_driver,
                            fallback,
                        ],
                        ignore_index=True,
                    )

            # Current target-race team/grid are valid pre-race
            # inputs because they represent the race entry/grid.
            target_team_map = (
                target_rows
                .drop_duplicates("driver")
                .set_index("driver")["team"]
                .to_dict()
            )

            target_grid_map = (
                target_rows
                .drop_duplicates("driver")
                .set_index("driver")["grid_position"]
                .to_dict()
            )

            latest_per_driver["team"] = (
                latest_per_driver["driver"]
                .map(target_team_map)
                .fillna(latest_per_driver["team"])
            )

            latest_per_driver["grid_position"] = (
                latest_per_driver["driver"]
                .map(target_grid_map)
                .fillna(
                    latest_per_driver["grid_position"]
                )
            )

        # --------------------------------------------------------------
        # FUTURE TARGET RACE
        #
        # No completed target race exists yet.
        # Use the latest current-season FastF1 driver pool.
        # --------------------------------------------------------------

        else:

            if self.collector is None:
                raise ValueError(
                    "A FastF1 collector is required to build "
                    "future-race candidates."
                )

            current_pool = (
                self.collector.get_current_driver_pool(
                    target_season
                )
            )

            if current_pool.empty:
                raise ValueError(
                    f"Could not determine the current driver "
                    f"pool for {target_season}."
                )

            current_pool["driver"] = (
                current_pool["driver"]
                .astype(str)
                .str.strip()
            )

            current_pool["team"] = (
                current_pool["team"]
                .astype(str)
                .str.strip()
            )

            available_drivers = set(
                current_pool["driver"]
            )

            # Drivers already represented by same-track history.
            existing_drivers = set(
                latest_per_driver["driver"]
                .astype(str)
            )

            missing_drivers = (
                available_drivers
                - existing_drivers
            )

            # ----------------------------------------------------------
            # Fallback:
            # Current drivers without target-track history receive
            # their latest available historical feature row from
            # any circuit.
            # ----------------------------------------------------------

            if missing_drivers:

                fallback = (
                    self._get_fallback_driver_history(
                        target_season,
                        missing_drivers,
                    )
                )

                if not fallback.empty:
                    latest_per_driver = pd.concat(
                        [
                            latest_per_driver,
                            fallback,
                        ],
                        ignore_index=True,
                    )

            # Finally keep ONLY current-season available drivers.
            latest_per_driver = latest_per_driver[
                latest_per_driver["driver"]
                .astype(str)
                .isin(available_drivers)
            ].copy()

            # Update team names using the current-season lineup.
            team_map = (
                current_pool
                .set_index("driver")["team"]
                .to_dict()
            )

            latest_per_driver["team"] = (
                latest_per_driver["driver"]
                .map(team_map)
                .fillna(
                    latest_per_driver["team"]
                )
            )

            # ----------------------------------------------------------
            # If a current driver still has no historical row at all,
            # create a minimal valid feature row.
            #
            # This is only a final safety fallback for a genuinely new
            # driver with no usable race history.
            # ----------------------------------------------------------

            still_missing = (
                available_drivers
                - set(
                    latest_per_driver["driver"]
                    .astype(str)
                )
            )

            if still_missing:

                self.logger.warning(
                    "No historical feature data found for "
                    "drivers: %s. Using prior defaults.",
                    sorted(still_missing),
                )

                default_rows = []

                for driver in sorted(
                    still_missing
                ):
                    default_rows.append(
                        {
                            "driver": driver,
                            "team": team_map.get(
                                driver,
                                "Unknown",
                            ),
                            "season": target_season,
                            "round": target_round,
                            "grid_position": 20,
                            "driver_races_before": 0,
                            "driver_win_rate": 0.02,
                            "driver_podium_rate": 0.06,
                            "driver_avg_finish_before": 15.0,
                            "driver_points_before": 0.0,
                            "team_points_per_race": 2.0,
                            "team_win_rate": 0.02,
                            "weather_temp_c": 28.0,
                            "weather_rainfall_mm": 0.0,
                            "historical_tire_deg_rate": 0.02,
                            "driver_skill_prior": DRIVER_SKILL_PRIOR.get(
                                driver,
                                DRIVER_SKILL_PRIOR["Unknown"],
                            ),
                            "team_perf_prior": TEAM_PERFORMANCE_PRIOR.get(
                                team_map.get(
                                    driver,
                                    "Unknown",
                                ),
                                TEAM_PERFORMANCE_PRIOR["Unknown"],
                            ),
                        }
                    )

                default_df = pd.DataFrame(
                    default_rows
                )

                latest_per_driver = pd.concat(
                    [
                        latest_per_driver,
                        default_df,
                    ],
                    ignore_index=True,
                )

        # --------------------------------------------------------------
        # Minimum candidate validation.
        # --------------------------------------------------------------

        if len(latest_per_driver) < min_drivers:
            raise ValueError(
                f"Only {len(latest_per_driver)} drivers "
                f"are available for {target_track}. "
                f"At least {min_drivers} are required."
            )

        # --------------------------------------------------------------
        # Target race context.
        # --------------------------------------------------------------

        latest_per_driver["season"] = int(
            target_season
        )

        latest_per_driver["round"] = int(
            target_round
        )

        latest_per_driver["track_name"] = (
            target_track
        )

        track_profile = get_track_profile(
            target_track
        )

        latest_per_driver["track_type"] = (
            track_profile.track_type
        )

        latest_per_driver["track_difficulty"] = (
            track_profile.difficulty
        )

        latest_per_driver[
            "track_overtaking_score"
        ] = track_profile.overtaking_score

        # --------------------------------------------------------------
        # Season progress.
        # --------------------------------------------------------------

        latest_per_driver["season_progress"] = (
            np.clip(
                latest_per_driver["round"]
                / max(
                    24.0,
                    float(
                        latest_per_driver[
                            "round"
                        ].max()
                    ),
                ),
                0.01,
                1.0,
            )
        )

        # --------------------------------------------------------------
        # Ensure required numeric feature columns exist.
        # --------------------------------------------------------------

        numeric_defaults = {
            "driver_races_before": 0.0,
            "driver_win_rate": 0.02,
            "driver_podium_rate": 0.06,
            "driver_avg_finish_before": 15.0,
            "driver_points_before": 0.0,
            "team_points_per_race": 2.0,
            "team_win_rate": 0.02,
            "weather_temp_c": 28.0,
            "weather_rainfall_mm": 0.0,
            "historical_tire_deg_rate": 0.02,
            "driver_skill_prior": DRIVER_SKILL_PRIOR[
                "Unknown"
            ],
            "team_perf_prior": TEAM_PERFORMANCE_PRIOR[
                "Unknown"
            ],
            "grid_position": 20.0,
        }

        for column, default in numeric_defaults.items():

            if column not in latest_per_driver.columns:
                latest_per_driver[column] = default
            else:
                latest_per_driver[column] = (
                    pd.to_numeric(
                        latest_per_driver[column],
                        errors="coerce",
                    )
                    .fillna(default)
                )

        # --------------------------------------------------------------
        # Team/driver priors.
        # --------------------------------------------------------------

        latest_per_driver["driver_skill_prior"] = (
            latest_per_driver["driver"]
            .map(DRIVER_SKILL_PRIOR)
            .fillna(
                latest_per_driver[
                    "driver_skill_prior"
                ]
            )
        )

        latest_per_driver["team_perf_prior"] = (
            latest_per_driver["team"]
            .map(TEAM_PERFORMANCE_PRIOR)
            .fillna(
                latest_per_driver[
                    "team_perf_prior"
                ]
            )
        )

        # --------------------------------------------------------------
        # Approximate qualifying strength.
        # --------------------------------------------------------------

        score = (
            0.40
            * latest_per_driver[
                "driver_win_rate"
            ]
            + 0.25
            * latest_per_driver[
                "driver_podium_rate"
            ]
            + 0.20
            * latest_per_driver[
                "team_points_per_race"
            ]
            + 0.15
            * latest_per_driver[
                "driver_skill_prior"
            ]
        )

        if add_grid_noise:
            rng = np.random.default_rng(
                random_seed
            )

            score = (
                score
                + rng.normal(
                    0.0,
                    0.035,
                    size=len(score),
                )
            )

        latest_per_driver = (
            latest_per_driver.assign(
                _qual_score=score
            )
        )

        # --------------------------------------------------------------
        # For completed target races, use the known target grid when
        # it exists. For future races, generate the predicted grid
        # from qualifying score.
        # --------------------------------------------------------------

        if target_race_exists:

            known_grid = pd.to_numeric(
                latest_per_driver[
                    "grid_position"
                ],
                errors="coerce",
            )

            has_valid_grid = (
                known_grid.notna()
                & (known_grid > 0)
            )

            # Keep actual/known grid where available.
            # Generate positions only for missing entries.
            latest_per_driver[
                "grid_position"
            ] = known_grid

            if not bool(has_valid_grid.all()):

                ranked_positions = (
                    latest_per_driver[
                        "_qual_score"
                    ]
                    .rank(
                        method="first",
                        ascending=False,
                    )
                    .astype(int)
                )

                latest_per_driver[
                    "grid_position"
                ] = (
                    latest_per_driver[
                        "grid_position"
                    ]
                    .where(
                        has_valid_grid,
                        ranked_positions,
                    )
                )

        else:

            latest_per_driver = (
                latest_per_driver
                .sort_values(
                    "_qual_score",
                    ascending=False,
                )
                .reset_index(drop=True)
            )

            latest_per_driver[
                "grid_position"
            ] = np.arange(
                1,
                len(latest_per_driver) + 1,
            )

        # --------------------------------------------------------------
        # Qualifying importance.
        # --------------------------------------------------------------

        latest_per_driver[
            "qualifying_importance"
        ] = np.exp(
            -0.16
            * (
                latest_per_driver[
                    "grid_position"
                ]
                - 1
            )
        )

        # --------------------------------------------------------------
        # Weather defaults.
        # --------------------------------------------------------------

        if (
            latest_per_driver[
                "weather_temp_c"
            ].isna().all()
        ):
            latest_per_driver[
                "weather_temp_c"
            ] = 28.0

        if (
            latest_per_driver[
                "weather_rainfall_mm"
            ].isna().all()
        ):
            latest_per_driver[
                "weather_rainfall_mm"
            ] = 0.0

        # --------------------------------------------------------------
        # Final cleanup.
        # --------------------------------------------------------------

        latest_per_driver = (
            latest_per_driver
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )

        for column, default in numeric_defaults.items():

            if column in latest_per_driver.columns:
                latest_per_driver[column] = (
                    pd.to_numeric(
                        latest_per_driver[column],
                        errors="coerce",
                    )
                    .fillna(default)
                )

        latest_per_driver = (
            latest_per_driver.drop(
                columns=["_qual_score"],
                errors="ignore",
            )
        )

        latest_per_driver = (
            latest_per_driver
            .drop_duplicates(
                subset=["driver"],
                keep="first",
            )
            .reset_index(drop=True)
        )

        return latest_per_driver

    # ------------------------------------------------------------------
    # CLEAN RACE DATA
    # ------------------------------------------------------------------

    def _clean_race_df(
        self,
        race_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean race-level raw data."""

        df = race_df.copy()

        if df.empty:
            return df

        df["event_date"] = pd.to_datetime(
            df["event_date"],
            errors="coerce",
        )

        df = (
            df
            .sort_values(
                [
                    "season",
                    "round",
                    "event_date",
                    "driver",
                ]
            )
            .reset_index(drop=True)
        )

        numeric_cols = [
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
            "track_difficulty",
            "track_overtaking_score",
            "track_length_km",
            "total_laps",
        ]

        for col in numeric_cols:

            if col not in df.columns:
                df[col] = np.nan

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

            median = (
                float(df[col].median())
                if not df[col].dropna().empty
                else 0.0
            )

            df[col] = df[col].fillna(
                median
            )

        for col in [
            "driver",
            "team",
            "track_name",
            "track_type",
            "event_name",
            "compounds_used",
            "source",
        ]:

            if col not in df.columns:
                df[col] = "Unknown"

            df[col] = (
                df[col]
                .fillna("Unknown")
                .astype(str)
            )

        return df

    # ------------------------------------------------------------------
    # CLEAN LAP DATA
    # ------------------------------------------------------------------

    def _clean_lap_df(
        self,
        lap_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean lap-level raw data."""

        df = lap_df.copy()

        if df.empty:
            return df

        numeric_cols = [
            "lap",
            "lap_time_s",
            "sector1_s",
            "sector2_s",
            "sector3_s",
            "position",
            "stint",
            "tire_life",
            "weather_temp_c",
            "weather_rainfall_mm",
        ]

        for col in numeric_cols:

            if col not in df.columns:
                df[col] = np.nan

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

        df["lap"] = (
            df["lap"]
            .fillna(0)
            .astype(int)
        )

        df["position"] = (
            df["position"]
            .fillna(20)
            .astype(int)
        )

        df["stint"] = (
            df["stint"]
            .fillna(1)
            .astype(int)
        )

        lap_median = (
            df["lap_time_s"].median()
            if not df["lap_time_s"]
            .dropna()
            .empty
            else 90.0
        )

        df["lap_time_s"] = (
            df["lap_time_s"]
            .fillna(lap_median)
        )

        df["tire_life"] = (
            df["tire_life"]
            .fillna(
                df.groupby(
                    [
                        "season",
                        "round",
                        "driver",
                    ]
                )["lap"]
                .transform("rank")
            )
        )

        if "pit_stop" not in df.columns:
            df["pit_stop"] = False

        df["pit_stop"] = (
            df["pit_stop"]
            .fillna(False)
            .astype(bool)
        )

        for col in [
            "driver",
            "team",
            "track_name",
            "event_name",
            "compound",
            "source",
        ]:

            if col not in df.columns:
                df[col] = "Unknown"

            df[col] = (
                df[col]
                .fillna("Unknown")
                .astype(str)
            )

        df = (
            df
            .sort_values(
                [
                    "season",
                    "round",
                    "driver",
                    "lap",
                ]
            )
            .reset_index(drop=True)
        )

        return df

    # ------------------------------------------------------------------
    # RACE FEATURE ENGINEERING
    # ------------------------------------------------------------------

    def _engineer_race_features(
        self,
        race_df: pd.DataFrame,
        degradation_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create historical and track-aware features."""

        df = race_df.copy()

        if df.empty:
            return df

        df["is_winner"] = (
            df["finish_position"] == 1
        ).astype(int)

        df["is_podium"] = (
            df["finish_position"] <= 3
        ).astype(int)

        df["season_progress"] = np.clip(
            df["round"]
            / df.groupby("season")[
                "round"
            ].transform("max"),
            0.01,
            1.0,
        )

        # --------------------------------------------------------------
        # Driver historical features
        # --------------------------------------------------------------

        df["driver_races_before"] = (
            df.groupby("driver")
            .cumcount()
        )

        df["driver_wins_before"] = (
            df.groupby("driver")[
                "is_winner"
            ].cumsum()
            - df["is_winner"]
        )

        df["driver_podiums_before"] = (
            df.groupby("driver")[
                "is_podium"
            ].cumsum()
            - df["is_podium"]
        )

        df["driver_points_before"] = (
            df.groupby("driver")[
                "points_scored"
            ].cumsum()
            - df["points_scored"]
        )

        df["driver_avg_finish_before"] = (
            df.groupby("driver")[
                "finish_position"
            ]
            .transform(
                lambda s:
                s.shift(1)
                .expanding()
                .mean()
            )
        )

        global_avg_finish = float(
            df["finish_position"].median()
        )

        df[
            "driver_avg_finish_before"
        ] = df[
            "driver_avg_finish_before"
        ].fillna(
            global_avg_finish
        )

        races_denom = (
            df["driver_races_before"]
            .clip(lower=1)
        )

        df["driver_win_rate"] = (
            df["driver_wins_before"]
            / races_denom
        )

        df["driver_podium_rate"] = (
            df["driver_podiums_before"]
            / races_denom
        )

        # --------------------------------------------------------------
        # Team historical features
        # --------------------------------------------------------------

        df["team_races_before"] = (
            df.groupby("team")
            .cumcount()
        )

        df["team_points_before"] = (
            df.groupby("team")[
                "points_scored"
            ].cumsum()
            - df["points_scored"]
        )

        df["team_wins_before"] = (
            df.groupby("team")[
                "is_winner"
            ].cumsum()
            - df["is_winner"]
        )

        team_denom = (
            df["team_races_before"]
            .clip(lower=1)
        )

        df["team_points_per_race"] = (
            df["team_points_before"]
            / team_denom
        )

        df["team_win_rate"] = (
            df["team_wins_before"]
            / team_denom
        )

        # --------------------------------------------------------------
        # Qualifying and priors
        # --------------------------------------------------------------

        df["qualifying_importance"] = (
            np.exp(
                -0.16
                * (
                    df["grid_position"]
                    - 1
                )
            )
        )

        df["driver_skill_prior"] = (
            df["driver"]
            .map(DRIVER_SKILL_PRIOR)
            .fillna(
                DRIVER_SKILL_PRIOR["Unknown"]
            )
        )

        df["team_perf_prior"] = (
            df["team"]
            .map(TEAM_PERFORMANCE_PRIOR)
            .fillna(
                TEAM_PERFORMANCE_PRIOR[
                    "Unknown"
                ]
            )
        )

        # --------------------------------------------------------------
        # Tire degradation
        # --------------------------------------------------------------

        if not degradation_df.empty:

            df = df.merge(
                degradation_df,
                on=[
                    "season",
                    "round",
                    "driver",
                ],
                how="left",
            )

        if (
            "historical_tire_deg_rate"
            not in df.columns
        ):
            df[
                "historical_tire_deg_rate"
            ] = np.nan

        median_deg = (
            df[
                "historical_tire_deg_rate"
            ].median()
        )

        if pd.isna(median_deg):
            median_deg = 0.02

        df[
            "historical_tire_deg_rate"
        ] = (
            df[
                "historical_tire_deg_rate"
            ]
            .fillna(median_deg)
            .fillna(0.02)
        )

        # --------------------------------------------------------------
        # Clean engineered values
        # --------------------------------------------------------------

        for col in [
            "driver_win_rate",
            "driver_podium_rate",
            "team_points_per_race",
            "team_win_rate",
            "driver_points_before",
            "driver_races_before",
            "weather_rainfall_mm",
            "weather_temp_c",
            "track_difficulty",
            "track_overtaking_score",
        ]:

            df[col] = df[col].replace(
                [np.inf, -np.inf],
                np.nan,
            )

            median = (
                float(
                    df[col]
                    .dropna()
                    .median()
                )
                if not df[col]
                .dropna()
                .empty
                else 0.0
            )

            df[col] = (
                df[col]
                .fillna(median)
            )

        return df

    # ------------------------------------------------------------------
    # TIRE DEGRADATION
    # ------------------------------------------------------------------

    def _build_degradation_features(
        self,
        lap_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Estimate historical tire degradation rates."""

        if lap_df.empty:
            return pd.DataFrame(
                columns=[
                    "season",
                    "round",
                    "driver",
                    "historical_tire_deg_rate",
                ]
            )

        records: list[dict] = []

        grouped = lap_df.groupby(
            [
                "season",
                "round",
                "driver",
            ],
            as_index=False,
        )

        for _, group in grouped:

            g = group.sort_values("lap")

            if len(g) < 6:
                continue

            wear = (
                pd.to_numeric(
                    g["tire_life"],
                    errors="coerce",
                )
                .ffill()
                .bfill()
            )

            lap_time = pd.to_numeric(
                g["lap_time_s"],
                errors="coerce",
            )

            valid = (
                (~wear.isna())
                & (~lap_time.isna())
            )

            if valid.sum() < 5:
                continue

            slope = np.polyfit(
                wear[valid],
                lap_time[valid],
                deg=1,
            )[0]

            records.append(
                {
                    "season": int(
                        g["season"].iloc[0]
                    ),
                    "round": int(
                        g["round"].iloc[0]
                    ),
                    "driver": str(
                        g["driver"].iloc[0]
                    ),
                    "degradation_rate": float(
                        max(0.0, slope)
                    ),
                }
            )

        raw = pd.DataFrame(records)

        if raw.empty:
            return pd.DataFrame(
                columns=[
                    "season",
                    "round",
                    "driver",
                    "historical_tire_deg_rate",
                ]
            )

        raw = raw.sort_values(
            [
                "driver",
                "season",
                "round",
            ]
        )

        # Only previous races contribute.
        raw[
            "historical_tire_deg_rate"
        ] = (
            raw.groupby("driver")[
                "degradation_rate"
            ]
            .transform(
                lambda s:
                s.shift(1)
                .expanding()
                .mean()
            )
        )

        global_prior = float(
            raw[
                "degradation_rate"
            ]
            .shift(1)
            .expanding()
            .mean()
            .iloc[-1]
        )

        if not np.isfinite(
            global_prior
        ):
            global_prior = 0.02

        raw[
            "historical_tire_deg_rate"
        ] = (
            raw[
                "historical_tire_deg_rate"
            ]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .fillna(global_prior)
        )

        return raw[
            [
                "season",
                "round",
                "driver",
                "historical_tire_deg_rate",
            ]
        ]

    # ------------------------------------------------------------------
    # LAP TRAINING WINDOWS
    # ------------------------------------------------------------------

    def _build_lap_training_windows(
        self,
        lap_df: pd.DataFrame,
        race_df: pd.DataFrame,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        list[str],
    ]:
        """Create sequence windows for the LSTM lap model."""

        if lap_df.empty or race_df.empty:

            empty_x = np.empty(
                (
                    0,
                    self.window_size,
                    1,
                ),
                dtype=np.float32,
            )

            empty_y = np.empty(
                (0, 4),
                dtype=np.float32,
            )

            return (
                empty_x,
                empty_y,
                ["dummy"],
            )

        race_aux = (
            race_df[
                [
                    "season",
                    "round",
                    "driver",
                    "driver_win_rate",
                    "team_points_per_race",
                    "track_difficulty",
                ]
            ]
            .drop_duplicates(
                subset=[
                    "season",
                    "round",
                    "driver",
                ],
                keep="last",
            )
        )

        merged = lap_df.merge(
            race_aux,
            on=[
                "season",
                "round",
                "driver",
            ],
            how="left",
        )

        merged[
            "driver_win_rate"
        ] = (
            merged[
                "driver_win_rate"
            ].fillna(0.02)
        )

        merged[
            "team_points_per_race"
        ] = (
            merged[
                "team_points_per_race"
            ].fillna(2.0)
        )

        merged[
            "track_difficulty"
        ] = (
            merged[
                "track_difficulty"
            ].fillna(
                merged[
                    "track_name"
                ].map(
                    lambda x:
                    get_track_profile(
                        x
                    ).difficulty
                )
            )
        )

        merged[
            "track_difficulty"
        ] = (
            merged[
                "track_difficulty"
            ].fillna(0.65)
        )

        compound_map = {
            "SOFT": 0,
            "MEDIUM": 1,
            "HARD": 2,
            "INTERMEDIATE": 3,
            "WET": 4,
            "UNKNOWN": 5,
        }

        merged["compound_code"] = (
            merged["compound"]
            .str.upper()
            .map(compound_map)
            .fillna(5)
        )

        lap_max = merged.groupby(
            [
                "season",
                "round",
                "driver",
            ]
        )["lap"].transform("max")

        merged["lap_norm"] = (
            merged["lap"]
            / lap_max.replace(
                0,
                np.nan,
            )
        ).fillna(0.0)

        position_max = (
            merged.groupby(
                [
                    "season",
                    "round",
                ]
            )["position"]
            .transform("max")
            .replace(0, np.nan)
        )

        merged["position_norm"] = (
            merged["position"]
            / position_max
        ).fillna(1.0)

        tire_max = (
            merged.groupby(
                [
                    "season",
                    "round",
                    "driver",
                    "stint",
                ]
            )["tire_life"]
            .transform("max")
            .clip(lower=1.0)
        )

        merged["tire_life_norm"] = (
            merged["tire_life"]
            / tire_max
        ).fillna(0.0)

        merged["rain_norm"] = np.clip(
            merged[
                "weather_rainfall_mm"
            ]
            / 1.0,
            0.0,
            1.0,
        )

        merged["temp_norm"] = np.clip(
            (
                merged[
                    "weather_temp_c"
                ]
                - 5.0
            )
            / 40.0,
            0.0,
            1.0,
        )

        merged["next_position"] = (
            merged.groupby(
                [
                    "season",
                    "round",
                    "driver",
                ]
            )["position"]
            .shift(-1)
        )

        merged[
            "overtake_label"
        ] = (
            merged[
                "next_position"
            ]
            < merged["position"]
        ).astype(float)

        merged["pit_label"] = (
            merged["pit_stop"]
            .astype(float)
        )

        merged[
            "degradation_target"
        ] = (
            merged["lap_time_s"]
            - merged.groupby(
                [
                    "season",
                    "round",
                    "driver",
                ]
            )["lap_time_s"]
            .transform("cummin")
        ).clip(lower=0.0)

        feature_names = [
            "lap_norm",
            "position_norm",
            "tire_life_norm",
            "compound_code",
            "driver_win_rate",
            "team_points_per_race",
            "track_difficulty",
            "rain_norm",
            "temp_norm",
        ]

        windows: list[np.ndarray] = []
        targets: list[np.ndarray] = []

        grouped = merged.groupby(
            [
                "season",
                "round",
                "driver",
            ],
            as_index=False,
        )

        for _, group in grouped:

            g = (
                group
                .sort_values("lap")
                .reset_index(drop=True)
            )

            if len(g) <= self.window_size:
                continue

            x_matrix = (
                g[feature_names]
                .to_numpy(
                    dtype=np.float32
                )
            )

            y_matrix = (
                g[
                    [
                        "lap_time_s",
                        "pit_label",
                        "overtake_label",
                        "degradation_target",
                    ]
                ]
                .to_numpy(
                    dtype=np.float32
                )
            )

            for idx in range(
                self.window_size,
                len(g),
            ):

                windows.append(
                    x_matrix[
                        idx
                        - self.window_size : idx
                    ]
                )

                targets.append(
                    y_matrix[idx]
                )

        if not windows:

            empty_x = np.empty(
                (
                    0,
                    self.window_size,
                    len(feature_names),
                ),
                dtype=np.float32,
            )

            empty_y = np.empty(
                (0, 4),
                dtype=np.float32,
            )

            return (
                empty_x,
                empty_y,
                feature_names,
            )

        return (
            np.stack(windows),
            np.stack(targets),
            feature_names,
        )