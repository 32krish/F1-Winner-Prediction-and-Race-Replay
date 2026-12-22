"""CLI entry point for F1 winner prediction and lap simulation."""
# this is my main.py file.

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd 

from data.collector import FastF1DataCollector
from data.preprocessor import DataPreprocessor, PreparedDatasets
from models.lap_time_model import LapModelConfig, LapTimePredictor
from models.winner_model import WinnerModelConfig, WinnerPredictor
from simulation.real_race_builder import build_real_race_result
from simulation.race_simulator import RaceSimulator
from utils.analytics import RaceAnalytics
from utils.config import ARTIFACTS_DIR, get_track_profile
from utils.logger import get_logger
from visualization.arcade_replay import launch_replay


LOGGER = get_logger("f1_prediction.main")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="F1 Winner Prediction & Lap-by-Lap Simulation System (2026)"
    )
    parser.add_argument("--season", type=int, default=None, help="Target season year (default: current year).")
    parser.add_argument("--track", type=str, default=None, help="Target track/event name.")
    parser.add_argument("--seasons-back", type=int, default=5, help="Historical seasons to collect.")
    parser.add_argument("--retrain", action="store_true", help="Retrain models even if saved artifacts exist.")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Skip FastF1 network collection and use synthetic historical data directly.",
    )
    parser.add_argument("--no-visual", action="store_true", help="Disable Arcade replay visualization.")
    parser.add_argument(
        "--historical-only",
        action="store_true",
        help="For past seasons, skip prediction/simulation and show official FastF1 race result + replay.",
    )
    parser.add_argument(
        "--replay-mode",
        type=str,
        choices=["auto", "simulated", "real"],
        default="auto",
        help="Replay source: simulated race, real FastF1 race, or auto (real for past seasons).",
    )
    parser.add_argument(
        "--export-analytics",
        action="store_true",
        help="Export static PNG/GIF analytics after simulation (optional).",
    )
    parser.add_argument("--no-weather", action="store_true", help="Disable dynamic weather in simulation.")
    parser.add_argument("--no-safety-car", action="store_true", help="Disable safety car logic.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for simulation reproducibility.")
    parser.add_argument(
        "--deterministic-grid",
        action="store_true",
        help="Disable random qualifying noise when building the candidate grid.",
    )
    parser.add_argument(
        "--strict-fastf1",
        action="store_true",
        help="Fail instead of falling back to synthetic data when FastF1 data is unavailable.",
    )
    parser.add_argument(
        "--eval-mode",
        action="store_true",
        help="Lower simulation randomness for more stable evaluation runs.",
    )
    parser.add_argument(
        "--variability-scale",
        type=float,
        default=None,
        help="Override simulator stochasticity (0.05 to 2.5). Lower is more stable.",
    )
    parser.add_argument(
        "--winner-model",
        type=str,
        choices=["random_forest", "gradient_boosting"],
        default="random_forest",
        help="Winner model algorithm.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full prediction + simulation pipeline."""
    args = parse_args()
    _warn_invalid_proxy_config()
    current_year = datetime.now().year
    target_season = args.season or _prompt_int("Select season/year", default=current_year, min_value=2018)
    seed = int(args.seed if args.seed is not None else (42 if args.eval_mode else np.random.default_rng().integers(0, 1_000_000)))

    collector = FastF1DataCollector(force_synthetic=args.synthetic_only)

    if args.synthetic_only:
        # Synthetic mode must not depend on FastF1/network availability.
        available_tracks = [
            "Abu Dhabi Grand Prix",
            "Bahrain Grand Prix",
            "Spanish Grand Prix",
            "Monaco Grand Prix",
            "British Grand Prix",
            "Belgian Grand Prix",
            "Italian Grand Prix",
            "Singapore Grand Prix",
            "Japanese Grand Prix",
            "United States Grand Prix",
        ]
    else:
        available_tracks = collector.list_tracks_for_season(target_season)

        if not available_tracks:
            raise RuntimeError(
                f"No FastF1 races were found for season {target_season}. "
                "Please check the FastF1 connection and try again."
            )

    target_track = args.track or _prompt_track(available_tracks)
    LOGGER.info("Selected season=%s | track=%s", target_season, target_track)
    track_profile = get_track_profile(target_track)

    if args.historical_only:
        historical_result, resolved = build_real_race_result(
            season=target_season,
            track_name=target_track,
            track_profile=track_profile,
        )
        LOGGER.info(
            "Loaded official FastF1 historical race result: %s (%s).",
            resolved.event_name,
            resolved.season,
        )
        print("\nOfficial Race Standings (FastF1)")
        printable = historical_result.standings.copy()
        printable["total_time_s"] = printable["total_time_s"].map(_format_seconds)
        printable["gap_to_leader_s"] = printable["gap_to_leader_s"].map(_format_seconds)
        printable["best_lap_s"] = printable["best_lap_s"].map(_format_seconds)
        print(printable.to_string(index=False))

        if not args.no_visual:
            LOGGER.info("Launching telemetry-driven Arcade replay...")
            launch_replay(
                historical_result,
                track_profile,
                season=target_season,
                playback_speed=14.0,
            )
        return

    collected = collector.collect_historical_data(
        end_season=target_season,
        seasons_back=max(3, args.seasons_back),
        target_track=target_track,
    )
    if args.strict_fastf1 and collected.source != "fastf1":
        raise RuntimeError(
            "Strict FastF1 mode is enabled, but FastF1 data was unavailable and fallback synthetic data was used. "
            "Fix proxy/network and run again."
        )
    LOGGER.info("Historical data source: %s", collected.source)
    if collected.race_df.empty or collected.lap_df.empty:
        raise RuntimeError("Data collection returned empty race/lap datasets.")

    preprocessor = DataPreprocessor(
        window_size=6,
        collector=collector,
    )
    prepared = preprocessor.prepare_datasets(collected.race_df, collected.lap_df)
    if prepared.race_df.empty:
        raise RuntimeError("Preprocessing produced an empty race dataset.")

    winner_model, lap_model = _load_or_train_models(prepared, args)

    candidate_grid = preprocessor.build_race_candidates(
        race_df=prepared.race_df,
        target_track=target_track,
        target_season=target_season,
        add_grid_noise=not (args.deterministic_grid or args.eval_mode),
        random_seed=seed,
    )
    candidate_grid = _ensure_feature_columns(candidate_grid, prepared.race_feature_columns)
    winner_probs = winner_model.predict_probabilities(candidate_grid)
    predicted_winner = winner_probs.iloc[0]

    _print_winner_probabilities(winner_probs)
    print("\nPredicted Winner")
    print(
        f"{predicted_winner['driver']} ({predicted_winner['team']}) "
        f"with {predicted_winner['win_probability'] * 100:.2f}% win probability"
    )

    variability_scale = float(np.clip(args.variability_scale if args.variability_scale is not None else (0.35 if args.eval_mode else 1.0), 0.05, 2.5))
    simulator = RaceSimulator(
        track_profile=track_profile,
        lap_model=lap_model,
        random_seed=seed,
        variability_scale=variability_scale,
    )
    simulation_result = simulator.simulate_race(
        participants=candidate_grid,
        winner_probabilities=winner_probs,
        total_laps=track_profile.laps,
        enable_weather=(not args.no_weather) and (not args.eval_mode),
        enable_safety_car=(not args.no_safety_car) and (not args.eval_mode),
    )
    official_result = None
    official_resolved = None
    should_try_real_history = (
        args.replay_mode != "simulated"
        and (not args.synthetic_only or args.replay_mode == "real")
    )
    if should_try_real_history:
        try:
            official_result, official_resolved = build_real_race_result(
                season=target_season,
                track_name=target_track,
                track_profile=track_profile,
            )
            LOGGER.info(
                "Loaded official FastF1 historical race result: %s (%s).",
                official_resolved.event_name,
                official_resolved.season,
            )
        except Exception as error:
            if args.replay_mode == "real" and args.strict_fastf1:
                raise
            LOGGER.warning("Could not load official historical result (%s). Using simulated standings.", error)

    leaderboard_result = official_result if official_result is not None else simulation_result
    replay_result = leaderboard_result

    if official_result is not None:
        print("\nOfficial Race Standings (FastF1)")
    else:
        print("\nFinal Race Standings")
    standings = leaderboard_result.standings.copy()
    printable = standings.copy()
    printable["total_time_s"] = printable["total_time_s"].map(_format_seconds)
    printable["gap_to_leader_s"] = printable["gap_to_leader_s"].map(_format_seconds)
    printable["best_lap_s"] = printable["best_lap_s"].map(_format_seconds)
    print(printable.to_string(index=False))

    if official_result is not None and not standings.empty:
        actual_winner = str(standings.iloc[0]["driver"])
        print("\nPrediction vs Actual")
        print(f"Predicted winner: {predicted_winner['driver']}")
        print(f"Actual winner: {actual_winner}")
        print(f"Match: {'YES' if predicted_winner['driver'] == actual_winner else 'NO'}")

    if simulation_result.events and official_result is None:
        print("\nSimulation Highlights")
        for event in simulation_result.events[:20]:
            print(f"- {event}")
        if len(simulation_result.events) > 20:
            print(f"- ... {len(simulation_result.events) - 20} additional race events")

    if not args.no_visual:
        try:
            replay_mode = _resolve_replay_mode(
                requested=args.replay_mode,
                target_season=target_season,
                current_year=current_year,
                data_source=collected.source,
                synthetic_only=args.synthetic_only,
            )
            if replay_mode == "real" and official_result is None:
                replay_result, resolved = build_real_race_result(
                    season=target_season,
                    track_name=target_track,
                    track_profile=track_profile,
                )
                LOGGER.info(
                    "Replay source switched to real FastF1 race: %s (%s).",
                    resolved.event_name,
                    resolved.season,
                )
            LOGGER.info("Launching telemetry-driven Arcade replay...")
            launch_replay(
                replay_result,
                track_profile,
                season=target_season,
                playback_speed=14.0,
            )
        except Exception as error:
            LOGGER.warning("Replay skipped: %s", error)

    if args.export_analytics:
        analytics = RaceAnalytics()
        generated = analytics.generate_all(leaderboard_result, winner_probs)
        print("\nGenerated Analytics")
        for name, path in generated.items():
            print(f"- {name}: {path}")


def _load_or_train_models(
    prepared: PreparedDatasets,
    args: argparse.Namespace,
) -> tuple[WinnerPredictor, Optional[LapTimePredictor]]:
    """Load existing models or train and persist new models."""
    winner_path = ARTIFACTS_DIR / "winner_model.joblib"
    lap_path = ARTIFACTS_DIR / "lap_model.pt"

    if winner_path.exists() and not args.retrain:
        try:
            winner_model = WinnerPredictor.load(winner_path)
            _validate_winner_model_compatibility(winner_model, prepared)
            LOGGER.info("Loaded winner model from %s", winner_path)
        except Exception as error:
            LOGGER.warning("Failed loading compatible winner model (%s). Retraining.", error)
            winner_model = _train_winner_model(prepared, args, winner_path)
    else:
        winner_model = _train_winner_model(prepared, args, winner_path)

    lap_model: Optional[LapTimePredictor] = None
    has_lap_data = prepared.lap_windows.shape[0] > 48
    if has_lap_data and lap_path.exists() and not args.retrain:
        try:
            lap_model = LapTimePredictor.load(lap_path)
            LOGGER.info("Loaded lap model from %s", lap_path)
        except Exception as error:
            LOGGER.warning("Failed loading lap model (%s). Will retrain.", error)

    if has_lap_data and (lap_model is None):
        config = LapModelConfig(
            input_size=prepared.lap_windows.shape[-1],
            epochs=16,
            batch_size=192,
        )
        lap_model = LapTimePredictor(config=config)
        metrics = lap_model.fit(prepared.lap_windows, prepared.lap_targets)
        lap_model.save(lap_path)
        LOGGER.info("Trained lap model. Metrics: %s", metrics)
    elif not has_lap_data:
        LOGGER.warning(
            "Not enough lap windows (%s) to train LSTM; simulation will use physics-first fallback.",
            prepared.lap_windows.shape[0],
        )

    return winner_model, lap_model


def _train_winner_model(
    prepared: PreparedDatasets,
    args: argparse.Namespace,
    winner_path: Path,
) -> WinnerPredictor:
    """Train and persist winner model."""
    winner_model = WinnerPredictor(
        numeric_features=prepared.race_numeric_features,
        categorical_features=prepared.race_categorical_features,
        config=WinnerModelConfig(algorithm=args.winner_model),
    )
    metrics = winner_model.fit(prepared.race_df)
    winner_model.save(winner_path)
    LOGGER.info("Trained winner model. Metrics: %s", metrics)
    return winner_model


def _validate_winner_model_compatibility(
    winner_model: WinnerPredictor,
    prepared: PreparedDatasets,
) -> None:
    """Run a tiny pipeline sanity check to catch stale/incompatible artifacts."""
    sample = prepared.race_df[winner_model.numeric_features + winner_model.categorical_features].head(5).copy()
    if sample.empty:
        raise ValueError("No sample rows available for winner model validation.")
    winner_model.pipeline.predict_proba(sample)


def _ensure_feature_columns(df: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    """Ensure candidate dataframe contains all required model feature columns."""
    out = df.copy()
    for col in expected_columns:
        if col not in out.columns:
            out[col] = 0.0
    return out


def _prompt_int(prompt: str, default: int, min_value: Optional[int] = None) -> int:
    """Prompt user for integer input with fallback default."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = int(raw)
            if min_value is not None and value < min_value:
                print(f"Value must be >= {min_value}")
                continue
            return value
        except ValueError:
            print("Please enter a valid integer.")


def _prompt_track(available_tracks: list[str]) -> str:
    """Interactive track selection menu."""
    unique_tracks = sorted(set(available_tracks))
    print("\nSelect Track")
    for idx, track_name in enumerate(unique_tracks, start=1):
        print(f"{idx:>2}. {track_name}")

    while True:
        raw = input("Track number [1]: ").strip()
        if raw == "":
            return unique_tracks[0]
        try:
            index = int(raw) - 1
            if 0 <= index < len(unique_tracks):
                return unique_tracks[index]
        except ValueError:
            pass
        print("Please choose a valid track number from the list.")


def _print_winner_probabilities(winner_probs: pd.DataFrame, top_n: int = 10) -> None:
    """Print top winner probabilities in descending order."""
    print("\nPredicted Winner Probabilities")
    preview = winner_probs.head(top_n).copy()
    preview["win_probability"] = preview["win_probability"] * 100.0
    preview["win_probability"] = preview["win_probability"].map(lambda value: f"{value:5.2f}%")
    print(preview[["driver", "team", "grid_position", "win_probability"]].to_string(index=False))


def _format_seconds(value: object) -> str:
    """Format timing values while hiding missing or non-finite samples."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(numeric):
        return "N/A"
    return f"{numeric:.3f}"


def _resolve_replay_mode(
    requested: str,
    target_season: int,
    current_year: int,
    data_source: str,
    synthetic_only: bool,
) -> str:
    """Resolve final replay mode."""
    if requested in {"simulated", "real"}:
        return requested
    if synthetic_only:
        return "simulated"
    return "real"


def _warn_invalid_proxy_config() -> None:
    """Warn if known-bad local proxy values are set."""
    proxy_vars = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]
    bad_values = {
        "http://127.0.0.1:9",
        "https://127.0.0.1:9",
        "http://localhost:9",
        "https://localhost:9",
    }
    bad = [name for name in proxy_vars if os.environ.get(name, "").strip().lower() in bad_values]
    if bad:
        LOGGER.warning(
            "Detected invalid proxy settings in %s. FastF1 downloads may hang/fail. "
            "Clear these env vars before running real-data mode.",
            ", ".join(bad),
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        LOGGER.exception("Fatal error: %s", exc)
        sys.exit(1)
