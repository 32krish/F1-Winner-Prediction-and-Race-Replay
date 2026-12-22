from __future__ import annotations

# ============================================================

# STANDARD LIBRARY

# ============================================================

from pathlib import Path

import subprocess
import pandas as pd
import sys
import traceback
import hashlib
from importlib.metadata import version, PackageNotFoundError

# ============================================================

# GLOBAL REPLAY PROCESS

# ============================================================

replay_process = None

# ============================================================

# THIRD-PARTY LIBRARIES

# ============================================================

import numpy as np

from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException

from fastapi.responses import FileResponse

from fastapi.middleware.cors import CORSMiddleware

# ============================================================

# PROJECT IMPORTS

# ============================================================

from data.collector import FastF1DataCollector

from data.preprocessor import DataPreprocessor

from models.winner_model import WinnerPredictor

from utils.config import ARTIFACTS_DIR

from api.replay_data import build_replay_payload

# ============================================================

# FASTAPI APPLICATION

# ============================================================

app = FastAPI(

    title="F1 Winner Prediction API",

    description="API for the F1 Winner Prediction & Race Simulation System",

    version="1.0.0",

)


@app.get("/api/diagnostics")
def get_diagnostics():
    """Return safe deployment diagnostics for reproducibility checks."""

    model_path = ARTIFACTS_DIR / "winner_model.joblib"
    collector_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "collector.py"
    )

    model_hash = None
    collector_hash = None
    early_abort_code_present = None

    if model_path.is_file():
        with model_path.open("rb") as model_file:
            model_hash = hashlib.sha256(model_file.read()).hexdigest()

    if collector_path.is_file():
        collector_content = collector_path.read_bytes()
        collector_hash = hashlib.sha256(collector_content).hexdigest()

        early_abort_code_present = (
            b"Aborting FastF1 collection early" in collector_content
            or b"max_consecutive_failures" in collector_content
        )

    packages = ["fastf1", "numpy", "pandas", "scikit-learn", "torch", "joblib"]
    package_versions = {}

    for package in packages:
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "NOT INSTALLED"

    return {
        "status": "success",
        "deployment_commit": (
            __import__("os").environ.get("RENDER_GIT_COMMIT") or "UNAVAILABLE"
        ),
        "winner_model_exists": model_path.is_file(),
        "winner_model_sha256": model_hash,
        "collector_file_exists": collector_path.is_file(),
        "collector_file_path": str(collector_path),
        "collector_file_sha256": collector_hash,
        "early_abort_code_present": early_abort_code_present,
        "package_versions": package_versions,
    }

# CORS CONFIGURATION

# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:5173",

        "http://127.0.0.1:5173",
        "https://f1-winner-prediction-and-race-repla.vercel.app",

    ],

    allow_origin_regex=r"https://f1-winner-prediction-and-race-replay-[a-z0-9-]+\.vercel\.app",

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],

)

# ============================================================

# ANALYTICS STATIC FILES

# ============================================================

ANALYTICS_DIR = ARTIFACTS_DIR / "plots"

@app.get("/analytics/{file_path:path}")

def serve_analytics_file(file_path: str):

    """

    Serve generated analytics files from the artifacts/plots directory.

    Supports both legacy analytics files and race-specific analytics folders.

    """

    requested_file = (ANALYTICS_DIR / file_path).resolve()

    analytics_root = ANALYTICS_DIR.resolve()

    # Prevent access outside the analytics directory.

    if (

        requested_file != analytics_root

        and analytics_root not in requested_file.parents

    ):

        raise HTTPException(

            status_code=403,

            detail="Invalid analytics file path.",

        )

    if not requested_file.is_file():

        raise HTTPException(

            status_code=404,

            detail="Analytics file not found.",

        )

    return FileResponse(requested_file)

# ============================================================

# REQUEST MODEL

# ============================================================

class PredictionRequest(BaseModel):

    season: int = Field(

        default=2026,

        ge=2018,

        le=2100,

    )

    track: str = Field(

        default="Austrian Grand Prix",

        min_length=2,

    )

    synthetic_only: bool = False

    seed: int | None = None

# ============================================================

# REPLAY REQUEST MODEL

# ============================================================

class ReplayRequest(BaseModel):

    season: int = Field(

        default=2026,

        ge=2018,

        le=2100,

    )

    track: str = Field(

        default="Austrian Grand Prix",

        min_length=2,

    )

    mode: str = Field(

        default="simulation",

    )

    seed: int = 42

# ============================================================

# BASIC ENDPOINTS

# ============================================================

@app.get("/")

def root():

    return {

        "message": "F1 Winner Prediction API",

        "status": "running",

    }

@app.get("/api/health")

def health():

    return {

        "status": "healthy",

        "service": "f1-prediction-api",

    }

# ============================================================

# MODEL LOADER

# ============================================================

def load_winner_model() -> WinnerPredictor:

    """

    Load the existing trained winner model.

    The model is NOT retrained by the API.

    """

    model_path = ARTIFACTS_DIR / "winner_model.joblib"

    if not model_path.exists():

        raise FileNotFoundError(

            f"Winner model artifact not found: {model_path}"

        )

    return WinnerPredictor.load(model_path)

# ============================================================

# ANALYTICS ENDPOINT

# ============================================================

@app.get("/api/analytics")

def get_analytics(

    season: int = 2026,

    track: str = "Austrian Grand Prix",

):

    """

    Generate race analytics dynamically for the selected season and track.

    The generated charts are stored in a race-specific directory so that

    changing the selected race does not overwrite another race's analytics.

    """

    try:

        # Return existing analytics charts before expensive processing.
        safe_track = "".join(
            character.lower() if character.isalnum() else "_"
            for character in track
        ).strip("_")

        race_analytics_dir = (
            ANALYTICS_DIR / f"{season}_{safe_track}"
        )

        cached_files = {
            "lap_time_comparison": "lap_time_comparison.png",
            "tire_degradation": "tire_degradation.png",
            "position_vs_lap": "position_vs_lap.png",
            "winner_probability": "winner_probability.png",
        }

        if all(
            (race_analytics_dir / filename).is_file()
            for filename in cached_files.values()
        ):
            return {
                "status": "success",
                "season": season,
                "track": track,
                "laps": 71 if season == 2026 and safe_track == "austrian_grand_prix" else None,
                "data_source": "pre_generated",
                "analytics": {
                    name: {
                        "available": True,
                        "url": f"/analytics/{season}_{safe_track}/{filename}",
                    }
                    for name, filename in cached_files.items()
                },
            }


        # ------------------------------------------------------------

        # Local imports keep the rest of server startup lightweight.

        # ------------------------------------------------------------

        from data.collector import FastF1DataCollector

        from data.preprocessor import DataPreprocessor

        from models.lap_time_model import LapTimePredictor

        from simulation.race_simulator import RaceSimulator

        from utils.analytics import RaceAnalytics

        from utils.config import get_track_profile

        # ------------------------------------------------------------

        # 1. Resolve selected track

        # ------------------------------------------------------------

        track_profile = get_track_profile(track)

        # ------------------------------------------------------------

        # 2. Collect historical data

        # ------------------------------------------------------------

        collector = FastF1DataCollector()

        collected = collector.collect_historical_data(

            end_season=season,

            seasons_back=5,

            target_track=track,

        )

        if collected.race_df.empty:

            raise ValueError(

                "FastF1 returned an empty race dataset."

            )

        if collected.lap_df.empty:

            raise ValueError(

                "FastF1 returned an empty lap dataset."

            )

        # ------------------------------------------------------------

        # 3. Prepare data

        # ------------------------------------------------------------

        preprocessor = DataPreprocessor(
            window_size=6,
            collector=collector,
        )

        prepared = preprocessor.prepare_datasets(

            collected.race_df,

            collected.lap_df,

        )

        if prepared.race_df.empty:

            raise ValueError(

                "Preprocessing produced an empty race dataset."

            )

        # ------------------------------------------------------------

        # 4. Load trained winner model

        # ------------------------------------------------------------

        winner_model = load_winner_model()

        # ------------------------------------------------------------

        # 5. Build candidate grid for selected race

        # ------------------------------------------------------------

        candidate_grid = preprocessor.build_race_candidates(

            race_df=prepared.race_df,

            target_track=track,

            target_season=season,

            add_grid_noise=False,

            random_seed=42,

        )

        # Make sure all model features exist.

        expected_features = (

            winner_model.numeric_features

            + winner_model.categorical_features

        )

        for column in expected_features:

            if column not in candidate_grid.columns:

                if column in winner_model.categorical_features:

                    candidate_grid[column] = "Unknown"

                else:

                    candidate_grid[column] = 0.0

        # ------------------------------------------------------------

        # 6. Generate winner probabilities

        # ------------------------------------------------------------

        winner_probs = winner_model.predict_probabilities(

            candidate_grid

        )

        if winner_probs.empty:

            raise ValueError(

                "Winner model returned no predictions."

            )

        # ------------------------------------------------------------

        # 7. Load lap-time model if available

        # ------------------------------------------------------------

        lap_model = None

        lap_model_paths = [

            ARTIFACTS_DIR / "lap_model.pt",

            ARTIFACTS_DIR / "lap_time_model.joblib",

        ]

        for lap_model_path in lap_model_paths:

            if lap_model_path.exists():

                try:

                    lap_model = LapTimePredictor.load(

                        lap_model_path

                    )

                    break

                except Exception:

                    lap_model = None

        # ------------------------------------------------------------

        # 8. Run race simulation

        # ------------------------------------------------------------

        simulator = RaceSimulator(

            track_profile=track_profile,

            lap_model=lap_model,

            random_seed=42,

        )

        simulation_result = simulator.simulate_race(

            participants=candidate_grid,

            winner_probabilities=winner_probs,

            total_laps=track_profile.laps,

            enable_weather=True,

            enable_safety_car=True,

        )

        # ------------------------------------------------------------

        # 9. Create race-specific analytics directory

        # ------------------------------------------------------------

        safe_track = "".join(

            character.lower()

            if character.isalnum()

            else "_"

            for character in track

        ).strip("_")

        race_analytics_dir = (
            ANALYTICS_DIR
            / f"{season}_{safe_track}"
        )

        race_analytics_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ------------------------------------------------------------

        # 10. Generate all analytics

        # ------------------------------------------------------------

        analytics = RaceAnalytics(

            output_dir=race_analytics_dir

        )

        generated = analytics.generate_all(
            simulation_result,
            winner_probs,
            include_animation=False,
        )

        # ------------------------------------------------------------

        # 11. Convert generated files to API URLs

        # ------------------------------------------------------------

        analytics_files = {}

        filename_map = {

            "lap_time_comparison": "lap_time_comparison.png",

            "tire_degradation": "tire_degradation.png",

            "position_vs_lap": "position_vs_lap.png",

            "winner_probability": "winner_probability.png",

            "position_animation": "position_evolution.gif",

            "lap_time_animation": "lap_time_progression.gif",

        }

        for name, filename in filename_map.items():

            file_path = race_analytics_dir / filename

            analytics_files[name] = {

                "available": file_path.exists(),

                "url": (

                    f"/analytics/{season}_{safe_track}/{filename}"

                    if file_path.exists()

                    else None

                ),

            }

        return {

            "status": "success",

            "season": season,

            "track": track,

            "laps": int(track_profile.laps),

            "data_source": collected.source,

            "analytics": analytics_files,

        }

    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=f"Analytics generation failed: {error}",

        )

# ============================================================

# PREDICTION ENDPOINT

# ============================================================

@app.post("/api/predict")

def predict_winner(request: PredictionRequest):

    try:

        # --------------------------------------------------------

        # 1. Load existing trained model

        # --------------------------------------------------------

        winner_model = load_winner_model()

        # --------------------------------------------------------

        # 2. Collect historical data

        # --------------------------------------------------------

        collector = FastF1DataCollector(

            force_synthetic=request.synthetic_only

        )

        collected = collector.collect_historical_data(

            end_season=request.season,

            seasons_back=5,

            target_track=request.track,

        )

        if collected.race_df.empty:

            raise HTTPException(status_code=422, detail="FastF1 returned an empty race dataset.")

        if collected.lap_df.empty:

            raise HTTPException(status_code=422, detail="FastF1 returned an empty lap dataset.")

        # --------------------------------------------------------

        # --------------------------------------------------------
        # 2A. Validate requested race data
        # --------------------------------------------------------

        def filter_target_race(df):
            required_columns = {"season", "track_name"}

            if not required_columns.issubset(df.columns):
                return df.iloc[0:0].copy()

            seasons = pd.to_numeric(df["season"], errors="coerce")
            tracks = (
                df["track_name"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            return df[
                (seasons == request.season)
                & (tracks == request.track.strip().lower())
            ].copy()

        target_race_df = filter_target_race(collected.race_df)
        target_lap_df = filter_target_race(collected.lap_df)

        if target_race_df.empty:
            raise HTTPException(
                status_code=422,
                detail=f"No race data found for {request.season} {request.track}.",
            )

        if target_lap_df.empty:
            raise HTTPException(
                status_code=422,
                detail=f"No lap data found for {request.season} {request.track}.",
            )

        if "lap" not in target_lap_df.columns:
            raise HTTPException(
                status_code=422,
                detail="Collected lap dataset is missing the lap column.",
            )

        valid_laps = pd.to_numeric(
            target_lap_df["lap"],
            errors="coerce",
        ).notna()

        if not valid_laps.any():
            raise HTTPException(
                status_code=422,
                detail="No valid lap records found for the requested race.",
            )

        # 3. Prepare data

        # --------------------------------------------------------

        # IMPORTANT:

        # Pass the same collector into DataPreprocessor so that

        # the candidate pool can dynamically use the current

        # season driver lineup when required.

        preprocessor = DataPreprocessor(

            window_size=6,

            collector=collector,

        )

        prepared = preprocessor.prepare_datasets(

            collected.race_df,

            collected.lap_df,

        )

        if prepared.race_df.empty:

            raise ValueError(

                "Preprocessing produced an empty race dataset."

            )

        # --------------------------------------------------------

        # 4. Build candidate grid

        # --------------------------------------------------------

        candidate_grid = preprocessor.build_race_candidates(

            race_df=prepared.race_df,

            target_track=request.track,

            target_season=request.season,

            add_grid_noise=False,

            random_seed=request.seed,

        )

        if candidate_grid.empty:

            raise ValueError(

                "No eligible drivers were found for the selected race."

            )

        # --------------------------------------------------------

        # 5. Ensure model feature columns exist

        # --------------------------------------------------------

        expected_features = (

            winner_model.numeric_features

            + winner_model.categorical_features

        )

        for column in expected_features:

            if column not in candidate_grid.columns:

                if column in winner_model.categorical_features:

                    candidate_grid[column] = "Unknown"

                else:

                    candidate_grid[column] = 0.0

        # --------------------------------------------------------

        # 6. Predict

        # --------------------------------------------------------

        winner_probs = winner_model.predict_probabilities(

            candidate_grid

        )

        if winner_probs.empty:

            raise ValueError(

                "Winner model returned no predictions."

            )

        # --------------------------------------------------------

        # 7. Convert probabilities to API format

        # --------------------------------------------------------

        predictions = []

        for _, row in winner_probs.iterrows():

            predictions.append(

                {

                    "driver": str(row["driver"]),

                    "team": str(row["team"]),

                    "grid_position": int(

                        row["grid_position"]

                    ),

                    "win_probability": float(

                        row["win_probability"]

                    ),

                    "win_probability_percent": round(

                        float(row["win_probability"]) * 100,

                        2,

                    ),

                }

            )

        predicted = predictions[0]

        # --------------------------------------------------------

        # 8. Get official actual race winner from collected FastF1 data

        # --------------------------------------------------------
        actual_winner = None
        actual_team = None

        if str(collected.source).lower() in {"fastf1", "fastf1_precomputed"}:
            race_df = collected.race_df

            required_actual_columns = {
                "season",
                "track_name",
                "driver",
                "team",
                "finish_position",
            }

            if required_actual_columns.issubset(race_df.columns):
                actual_race = race_df[
                    (race_df["season"] == request.season)
                    & (
                        race_df["track_name"].astype(str).str.strip().str.lower()
                        == request.track.strip().lower()
                    )
                ].copy()

                if not actual_race.empty:
                    actual_race["finish_position_numeric"] = pd.to_numeric(
                        actual_race["finish_position"],
                        errors="coerce",
                    )

                    official_winner = actual_race[
                        actual_race["finish_position_numeric"] == 1
                    ]

                    if not official_winner.empty:
                        winner_row = official_winner.iloc[0]

                        actual_winner = str(winner_row["driver"])
                        actual_team = str(winner_row["team"])

        prediction_match = (
            None
            if actual_winner is None
            else predicted["driver"] == actual_winner
        )


        # --------------------------------------------------------
        # TEMPORARY CROSS-ENVIRONMENT DIAGNOSTICS
        # --------------------------------------------------------

        def get_target_race_rows(df):
            if not {
                "season",
                "track_name",
                "driver",
            }.issubset(df.columns):
                return df.iloc[0:0].copy()

            season_values = pd.to_numeric(
                df["season"],
                errors="coerce",
            )

            track_values = (
                df["track_name"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            return df[
                (season_values == request.season)
                & (track_values == request.track.strip().lower())
            ].copy()

        raw_target_rows = get_target_race_rows(
            collected.race_df
        )

        prepared_target_rows = get_target_race_rows(
            prepared.race_df
        )

        diagnostics = {
            "data_source": str(collected.source),

            "raw_race_rows": int(len(collected.race_df)),
            "prepared_race_rows": int(len(prepared.race_df)),

            "raw_target_race_rows": int(len(raw_target_rows)),
            "prepared_target_race_rows": int(len(prepared_target_rows)),

            "raw_target_drivers": sorted(
                raw_target_rows["driver"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),

            "prepared_target_drivers": sorted(
                prepared_target_rows["driver"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),

            "candidate_drivers": sorted(
                candidate_grid["driver"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),

            "raw_actual_winner": actual_winner,
            "raw_actual_team": actual_team,

            "target_race_detected": not prepared_target_rows.empty,
        }



        # --------------------------------------------------------
        # 8. Return JSON

        # --------------------------------------------------------

        return{
            "status": "success",
            "diagnostics": diagnostics,

            "race": {

                "season": request.season,

                "track": request.track,

                "data_source": collected.source,

            },

            "prediction": {

                "predicted_winner": predicted["driver"],

                "team": predicted["team"],

                "grid_position": predicted["grid_position"],

                "win_probability": predicted[

                    "win_probability"

                ],

                "win_probability_percent": predicted[

                    "win_probability_percent"

                ],

            },

            "drivers": predictions,

            "actual_winner": actual_winner,
            "actual_team": actual_team,

            "prediction_vs_actual": {
                "predicted_winner": predicted["driver"],
                "predicted_team": predicted["team"],
                "predicted_probability_percent": predicted["win_probability_percent"],
                "actual_winner": actual_winner,
                "actual_team": actual_team,
                "correct": prediction_match,
            },

        }

    except HTTPException:
        raise

    except Exception as error:

        traceback.print_exc()
        raise HTTPException(

            status_code=500,

            detail=str(error),

        ) from error

# ============================================================

# RACE REPLAY ENDPOINT

# ============================================================

@app.post("/api/replay/start")

def start_replay(request: ReplayRequest):

    try:

        # --------------------------------------------------------

        # Validate replay mode

        # --------------------------------------------------------

        allowed_modes = {

            "simulation",

            "historical",

            "telemetry",

        }

        if request.mode not in allowed_modes:

            raise ValueError(

                "Invalid replay mode. "

                "Use simulation, historical, or telemetry."

            )

        # --------------------------------------------------------

        # Project root

        # --------------------------------------------------------

        project_root = Path(__file__).resolve().parent.parent

        main_file = project_root / "main.py"

        if not main_file.exists():

            raise FileNotFoundError(

                f"main.py not found: {main_file}"

            )

        # --------------------------------------------------------

        # Build command

        # --------------------------------------------------------

        command = [

            sys.executable,

            str(main_file),

            "--season",

            str(request.season),

            "--track",

            request.track,

            "--seed",

            str(request.seed),

        ]

        # --------------------------------------------------------

        # Replay mode

        # --------------------------------------------------------

        if request.mode == "historical":

            command.extend([

                "--historical-only",

                "--strict-fastf1",

            ])

        elif request.mode == "telemetry":

            command.extend([

                "--replay-mode",

                "real",

                "--strict-fastf1",

            ])

        else:

            command.extend([

                "--replay-mode",

                "simulated",

            ])

        # --------------------------------------------------------

        # Start Arcade in a separate process

        # --------------------------------------------------------

        global replay_process

        # Stop the previous replay if it is still running

        if (

            replay_process is not None

            and replay_process.poll() is None

        ):

            replay_process.terminate()

            try:

                replay_process.wait(timeout=3)

            except subprocess.TimeoutExpired:

                replay_process.kill()

        replay_process = subprocess.Popen(

            command,

            cwd=str(project_root),

        )

        process = replay_process

        return {

            "status": "success",

            "message": "Race replay started.",

            "replay": {

                "season": request.season,

                "track": request.track,

                "mode": request.mode,

                "pid": process.pid,

            },

        }

    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=str(error),

        ) from error

# ============================================================

# BROWSER REPLAY DATA ENDPOINT

# ============================================================

@app.post("/api/replay/data")

def get_replay_data(request: ReplayRequest):

    """Build replay data for the React browser replay."""

    try:

        project_root = Path(__file__).resolve().parent.parent

        # Serve the pre-generated default Austrian GP simulation.
        if (
            request.mode == "simulation"
            and request.season == 2026
            and request.track == "Austrian Grand Prix"
            and request.seed == 42
        ):
            import json

            cache_path = (
                project_root
                / "artifacts"
                / "2026_austrian_replay_cache.json"
            )

            if cache_path.is_file():
                return json.loads(
                    cache_path.read_text(encoding="utf-8-sig")
                )



        # --------------------------------------------------------

        # Historical replay

        # --------------------------------------------------------

        if request.mode == "historical":

            from simulation.real_race_builder import build_real_race_result

            from utils.config import get_track_profile

            track_profile = get_track_profile(

                request.track

            )

            result, resolved = build_real_race_result(

                season=request.season,

                track_name=request.track,

                track_profile=track_profile,

            )

            return build_replay_payload(

                result=result,

                season=resolved.season,

                track=resolved.event_name,

                mode=request.mode,

            )

        # --------------------------------------------------------

        # Simulation mode uses the existing

        # prediction/simulation pipeline.

        # --------------------------------------------------------

        from data.collector import FastF1DataCollector

        from data.preprocessor import DataPreprocessor

        from models.lap_time_model import LapTimePredictor

        from simulation.race_simulator import RaceSimulator

        from utils.config import get_track_profile

        track_profile = get_track_profile(

            request.track

        )

        winner_model = load_winner_model()

        collector = FastF1DataCollector()

        collected = collector.collect_historical_data(

            end_season=request.season,

            seasons_back=5,

            target_track=request.track,

        )

        if (

            collected.race_df.empty

            or collected.lap_df.empty

        ):

            raise ValueError(

                "FastF1 returned insufficient race/lap data."

            )

        # IMPORTANT:

        # Pass the collector so the browser replay prediction

        # uses the same dynamic driver-pool logic as main.py.

        preprocessor = DataPreprocessor(

            window_size=6,

            collector=collector,

        )

        prepared = preprocessor.prepare_datasets(

            collected.race_df,

            collected.lap_df,

        )

        if prepared.race_df.empty:

            raise ValueError(

                "Preprocessing produced an empty race dataset."

            )

        candidate_grid = preprocessor.build_race_candidates(

            race_df=prepared.race_df,

            target_track=request.track,

            target_season=request.season,

            add_grid_noise=False,

            random_seed=request.seed,

        )

        if candidate_grid.empty:

            raise ValueError(

                "No eligible drivers were found for the selected race."

            )

        expected_features = (

            winner_model.numeric_features

            + winner_model.categorical_features

        )

        for column in expected_features:

            if column not in candidate_grid.columns:

                if column in winner_model.categorical_features:

                    candidate_grid[column] = "Unknown"

                else:

                    candidate_grid[column] = 0.0

        winner_probs = winner_model.predict_probabilities(

            candidate_grid

        )

        if winner_probs.empty:

            raise ValueError(

                "Winner model returned no predictions."

            )

        # --------------------------------------------------------

        # Try to load the existing lap-time model.

        # --------------------------------------------------------

        lap_model = None

        try:

            lap_model = LapTimePredictor.load(

                ARTIFACTS_DIR / "lap_model.pt"

            )

        except Exception:

            lap_model = None

        # --------------------------------------------------------

        # Create simulator

        # --------------------------------------------------------

        simulator = RaceSimulator(

            track_profile=track_profile,

            lap_model=lap_model,

            random_seed=request.seed,

        )

        # --------------------------------------------------------

        # Run simulation

        # --------------------------------------------------------

        result = simulator.simulate_race(

            participants=candidate_grid,

            winner_probabilities=winner_probs,

        )

        # --------------------------------------------------------

        # Build browser replay payload

        # --------------------------------------------------------

        return build_replay_payload(

            result=result,

            season=request.season,

            track=request.track,

            mode=request.mode,

        )
    
    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

# ============================================================
# STOP REPLAY
# ============================================================

@app.post("/api/replay/stop")

def stop_replay():

    global replay_process

    if replay_process is None:
        return {
            "status": "not_running",
            "message": "No replay is currently running.",
        }

    if replay_process.poll() is not None:
        replay_process = None

        return {
            "status": "not_running",
            "message": "Replay is already stopped.",
        }
    
    replay_process.terminate()

    try:
        replay_process.wait(timeout=3)

    except subprocess.TimeoutExpired:
        replay_process.kill()
    replay_process = None

    return {

        "status": "stopped",
        "message": "Replay stopped successfully.",
    }
