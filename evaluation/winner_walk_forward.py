"""
Walk-forward evaluation for the F1 winner prediction model.

Part 1:
- Load historical FastF1 data
- Prepare race-level features
- Build a chronological list of completed races

The evaluator is intentionally separate from main.py so the
working prediction/simulation pipeline is not affected.
"""
# this is my winner_walk_forward.py file.

from __future__ import annotations

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd

from data.collector import FastF1DataCollector
from data.preprocessor import DataPreprocessor
from models.winner_model import WinnerPredictor
from utils.logger import get_logger


LOGGER = get_logger("f1_prediction.walk_forward")


def parse_args() -> argparse.Namespace:
    """Parse evaluator command-line arguments."""

    parser = argparse.ArgumentParser(
        description="F1 Winner Model Walk-Forward Evaluation"
    )

    parser.add_argument(
        "--max-races",
        type=int,
        default=1,
        help="Maximum number of target races to evaluate.",
    )

    parser.add_argument(
        "--end-season",
        type=int,
        default=2025,
        help="Last season to collect for evaluation.",
    )

    parser.add_argument(
        "--seasons-back",
        type=int,
        default=5,
        help="Number of historical seasons to collect.",
    )

    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Use synthetic data instead of FastF1.",
    )

    parser.add_argument(
        "--min-training-races",
        type=int,
        default=10,
        help="Minimum number of completed races required before evaluation.",
    )

    return parser.parse_args()

def load_evaluation_data(
    end_season: int,
    seasons_back: int,
    synthetic_only: bool = False,
):
    """
    Collect and preprocess historical data for evaluation.

    Returns:
        PreparedDatasets containing engineered race data.
    """
    LOGGER.info(
        "Loading evaluation data: end_season=%s | seasons_back=%s",
        end_season,
        seasons_back,
    )

    collector = FastF1DataCollector(
        force_synthetic=synthetic_only
    )

    collected = collector.collect_historical_data(
        end_season=end_season,
        seasons_back=max(3, seasons_back),
        target_track=None,
    )

    LOGGER.info(
        "Historical data source: %s",
        collected.source,
    )

    if collected.race_df.empty:
        raise RuntimeError(
            "FastF1 returned an empty race dataset."
        )

    if collected.lap_df.empty:
        raise RuntimeError(
            "FastF1 returned an empty lap dataset."
        )

    LOGGER.info(
        "Raw data: %d race rows | %d lap rows",
        len(collected.race_df),
        len(collected.lap_df),
    )

    preprocessor = DataPreprocessor(
        window_size=6
    )

    prepared = preprocessor.prepare_datasets(
        collected.race_df,
        collected.lap_df,
    )

    if prepared.race_df.empty:
        raise RuntimeError(
            "Preprocessing produced an empty race dataset."
        )

    LOGGER.info(
        "Prepared race dataset: %d rows",
        len(prepared.race_df),
    )

    return prepared


def build_race_list(
    race_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one row per historical race.

    The races are sorted chronologically so the evaluator
    can later perform true walk-forward validation.
    """

    required_columns = [
        "season",
        "round",
        "event_name",
        "track_name",
    ]

    missing = [
        column
        for column in required_columns
        if column not in race_df.columns
    ]

    if missing:
        raise ValueError(
            f"Race dataframe is missing columns: {missing}"
        )

    races = (
        race_df[
            required_columns
        ]
        .drop_duplicates(
            subset=["season", "round"]
        )
        .sort_values(
            ["season", "round"]
        )
        .reset_index(drop=True)
    )

    return races

def chronological_split(
    race_df: pd.DataFrame,
    target_season: int,
    target_round: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split race-level data chronologically.

    Training data contains only races strictly before the
    target season/round.

    Target data contains only the requested target race.
    """

    if race_df.empty:
        raise ValueError("Race dataframe is empty.")

    train_mask = (
        (race_df["season"] < target_season)
        |
        (
            (race_df["season"] == target_season)
            & (race_df["round"] < target_round)
        )
    )

    target_mask = (
        (race_df["season"] == target_season)
        & (race_df["round"] == target_round)
    )

    train_df = (
        race_df.loc[train_mask]
        .copy()
        .reset_index(drop=True)
    )

    target_df = (
        race_df.loc[target_mask]
        .copy()
        .reset_index(drop=True)
    )

    if train_df.empty:
        raise ValueError(
            f"No historical training races exist before "
            f"{target_season} round {target_round}."
        )

    if target_df.empty:
        raise ValueError(
            f"Target race not found: "
            f"{target_season} round {target_round}."
        )

    return train_df, target_df
def calculate_race_metrics(
    predictions: pd.DataFrame,
    actual_winner: str,
) -> dict:
    """
    Calculate evaluation metrics for one race.

    Metrics:
        - Top-1 accuracy
        - Top-3 accuracy
        - Log loss
        - Brier score
    """

    if predictions.empty:
        raise ValueError("Predictions dataframe is empty.")

    required_columns = {"driver", "win_probability"}

    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"Predictions dataframe is missing columns: "
            f"{sorted(missing_columns)}"
        )

    result = predictions.copy()

    result = result.sort_values(
        "win_probability",
        ascending=False,
    ).reset_index(drop=True)

    # Make sure probabilities are numeric.
    result["win_probability"] = pd.to_numeric(
        result["win_probability"],
        errors="coerce",
    )

    result = result.dropna(
        subset=["win_probability"]
    ).reset_index(drop=True)

    if result.empty:
        raise ValueError(
            "No valid win probabilities available."
        )

    # Re-normalize probabilities so they sum to 1.
    probability_sum = result["win_probability"].sum()

    if probability_sum <= 0:
        raise ValueError(
            "Sum of win probabilities must be greater than zero."
        )

    result["probability"] = (
        result["win_probability"] / probability_sum
    )

    # ---------------------------------------------------------
    # Top-1
    # ---------------------------------------------------------
    predicted_winner = result.iloc[0]["driver"]

    top1_correct = int(
        predicted_winner == actual_winner
    )

    # ---------------------------------------------------------
    # Top-3
    # ---------------------------------------------------------
    top3_drivers = result.head(3)["driver"].tolist()

    top3_correct = int(
        actual_winner in top3_drivers
    )

    # ---------------------------------------------------------
    # Log Loss
    # ---------------------------------------------------------
    actual_row = result[
        result["driver"] == actual_winner
    ]

    if actual_row.empty:
        raise ValueError(
            f"Actual winner '{actual_winner}' "
            "was not found in predictions."
        )

    actual_probability = float(
        actual_row.iloc[0]["probability"]
    )

    # Avoid log(0).
    actual_probability = max(
        actual_probability,
        1e-15,
    )

    log_loss = -math.log(actual_probability)

    # ---------------------------------------------------------
    # Brier Score
    # ---------------------------------------------------------
    result["actual"] = (
        result["driver"] == actual_winner
    ).astype(float)

    brier_score = float(
        np.mean(
            (
                result["probability"]
                - result["actual"]
            ) ** 2
        )
    )

    return {
        "predicted_winner": predicted_winner,
        "actual_winner": actual_winner,
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "actual_probability": actual_probability,
        "log_loss": log_loss,
        "brier_score": brier_score,
    }

def test_chronological_split(
    race_df: pd.DataFrame,
    races: pd.DataFrame,
    min_training_races: int = 10,
) -> None:
    """Test that the chronological split never uses future races."""

    valid_targets = races.iloc[
        min_training_races:
    ].copy()

    if valid_targets.empty:
        raise RuntimeError(
            "Not enough races available for chronological testing."
        )

    target = valid_targets.iloc[0]

    target_season = int(target["season"])
    target_round = int(target["round"])

    train_df, target_df = chronological_split(
        race_df=race_df,
        target_season=target_season,
        target_round=target_round,
    )

    train_races = (
        train_df[
            ["season", "round"]
        ]
        .drop_duplicates()
    )

    target_races = (
        target_df[
            ["season", "round"]
        ]
        .drop_duplicates()
    )

    latest_train = (
        train_races
        .sort_values(["season", "round"])
        .iloc[-1]
    )

    actual_target = target_races.iloc[0]

    train_position = (
        int(latest_train["season"]),
        int(latest_train["round"]),
    )

    target_position = (
        int(actual_target["season"]),
        int(actual_target["round"]),
    )

    if train_position >= target_position:
        raise AssertionError(
            "Temporal leakage detected: "
            "training data contains the target race or a future race."
        )

    print("\nChronological split test: PASSED")
    print(
        f"Training races : {len(train_races)}"
    )
    print(
        f"Last training race: "
        f"{train_position[0]} R{train_position[1]}"
    )
    print(
        f"Target race: "
        f"{target_position[0]} R{target_position[1]}"
    )

def evaluate_single_race(
    race_df: pd.DataFrame,
    target_season: int,
    target_round: int,
) -> pd.DataFrame:
    """
    Train the winner model only on races before the target race,
    then predict the target race.

    This is the first real walk-forward evaluation step.
    """

    train_df, target_df = chronological_split(
        race_df=race_df,
        target_season=target_season,
        target_round=target_round,
    )

    train_races = (
        train_df[["season", "round"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
    )

    target_races = (
        target_df[["season", "round", "event_name", "track_name"]]
        .drop_duplicates()
    )

    print("\n" + "=" * 70)
    print("WALK-FORWARD SINGLE-RACE EVALUATION")
    print("=" * 70)

    print(
        f"Target race: "
        f"{target_season} R{target_round}"
    )

    print(
        f"Training races: "
        f"{len(train_races)}"
    )

    print(
        f"Training data rows: "
        f"{len(train_df)}"
    )

    print(
        f"Target data rows: "
        f"{len(target_df)}"
    )

    target_event = target_races.iloc[0]

    print(
        f"Event: "
        f"{target_event['event_name']}"
    )

    print(
        f"Track: "
        f"{target_event['track_name']}"
    )

    # ---------------------------------------------------------
    # Train a fresh model using historical races only.
    # ---------------------------------------------------------
    numeric_features = [
        column
        for column in train_df.columns
        if pd.api.types.is_numeric_dtype(train_df[column])
        and column not in {"season", "round", "is_winner"}
    ]

    categorical_features = [
        column
        for column in train_df.columns
        if column not in numeric_features
        and column not in {"is_winner"}
    ]

    model = WinnerPredictor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    model.fit_full(train_df)

    print("\nModel trained successfully on ALL historical training races.")
    print(f"Training races used: {len(train_races)}")
    print(f"Training rows used : {len(train_df)}")

    # ---------------------------------------------------------
    # Predict the target race.
    #
    # IMPORTANT:
    # We use the actual target race rows from FastF1 rather
    # than generating a synthetic candidate grid.
    # ---------------------------------------------------------
    predictions = model.predict_probabilities(target_df)

    if predictions.empty:
        raise RuntimeError(
            "Winner model returned no predictions for the target race."
        )

    # ---------------------------------------------------------
    # Determine the actual winner from the target race.
    # ---------------------------------------------------------
    if "is_winner" not in target_df.columns:
        raise ValueError(
            "Target race does not contain the 'is_winner' column."
        )

    actual_winners = target_df.loc[
        target_df["is_winner"] == 1,
        "driver"
    ].dropna().unique()

    if len(actual_winners) != 1:
        raise ValueError(
            "Expected exactly one actual winner, "
            f"found {len(actual_winners)}."
        )

    actual_winner = str(actual_winners[0])

    predictions = predictions.copy()

    predictions["actual_winner"] = actual_winner
    predictions["is_actual_winner"] = (
        predictions["driver"].astype(str) == actual_winner
    )

    print("\nPredictions:")
    print(
        predictions[
            [
                "driver",
                "team",
                "grid_position",
                "win_probability",
                "is_actual_winner",
            ]
        ].to_string(index=False)
    )

    # ---------------------------------------------------------
    # Calculate race-level evaluation metrics
    # ---------------------------------------------------------
    metrics = calculate_race_metrics(
        predictions=predictions,
        actual_winner=actual_winner,
    )

    print("\n" + "-" * 70)
    print("RACE EVALUATION METRICS")
    print("-" * 70)

    print(
        f"Predicted winner : {metrics['predicted_winner']}"
    )

    print(
        f"Actual winner    : {metrics['actual_winner']}"
    )

    print(
        f"Top-1 result     : "
        f"{'CORRECT' if metrics['top1_correct'] else 'WRONG'}"
    )

    print(
        f"Top-3 result     : "
        f"{'CORRECT' if metrics['top3_correct'] else 'WRONG'}"
    )

    print(
        f"Actual winner probability : "
        f"{metrics['actual_probability']:.6f}"
    )

    print(
        f"Log Loss         : "
        f"{metrics['log_loss']:.6f}"
    )

    print(
        f"Brier Score      : "
        f"{metrics['brier_score']:.6f}"
    )

    print("-" * 70)

    return metrics

    return predictions

def print_race_summary(
    races: pd.DataFrame,
) -> None:
    """Print a concise chronological race summary."""

    print("\n" + "=" * 70)
    print("F1 WALK-FORWARD EVALUATION DATASET")
    print("=" * 70)

    print(
        f"Total historical races: {len(races)}"
    )

    if races.empty:
        print("No races available.")
        return

    print(
        f"First race: "
        f"{int(races.iloc[0]['season'])} "
        f"- {races.iloc[0]['event_name']}"
    )

    print(
        f"Last race:  "
        f"{int(races.iloc[-1]['season'])} "
        f"- {races.iloc[-1]['event_name']}"
    )

    print("\nChronological races:")

    preview = races[
        ["season", "round", "event_name", "track_name"]
    ].copy()

    print(
        preview.to_string(index=False)
    )

    print("=" * 70)


def main() -> None:
    """Run walk-forward evaluation."""

    args = parse_args()

    prepared = load_evaluation_data(
        end_season=args.end_season,
        seasons_back=args.seasons_back,
        synthetic_only=args.synthetic_only,
    )

    races = build_race_list(
        prepared.race_df
    )

    print_race_summary(races)

    test_chronological_split(
        race_df=prepared.race_df,
        races=races,
        min_training_races=args.min_training_races,
    )

    results_df = run_walk_forward_evaluation(
        race_df=prepared.race_df,
        races=races,
        numeric_features=prepared.race_numeric_features,
        categorical_features=prepared.race_categorical_features,
        min_training_races=args.min_training_races,
        max_races=args.max_races,
    )

    if results_df.empty:
        print("\nNo evaluation results were generated.")
        return

    print("\n" + "=" * 70)
    print("WALK-FORWARD RESULTS")
    print("=" * 70)

    print(
        results_df[
            [
                "season",
                "round",
                "event_name",
                "predicted_winner",
                "actual_winner",
                "top1_correct",
                "top3_correct",
                "actual_probability",
                "log_loss",
                "brier_score",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("AGGREGATE METRICS")
    print("=" * 70)

    total_races = len(results_df)

    top1_accuracy = (
        results_df["top1_correct"].mean()
    )

    top3_accuracy = (
        results_df["top3_correct"].mean()
    )

    mean_log_loss = (
        results_df["log_loss"].mean()
    )

    mean_brier_score = (
        results_df["brier_score"].mean()
    )

    print(
        f"Races evaluated : {total_races}"
    )

    print(
        f"Top-1 Accuracy  : "
        f"{top1_accuracy:.4f} "
        f"({top1_accuracy * 100:.2f}%)"
    )

    print(
        f"Top-3 Accuracy  : "
        f"{top3_accuracy:.4f} "
        f"({top3_accuracy * 100:.2f}%)"
    )

    print(
        f"Mean Log Loss   : "
        f"{mean_log_loss:.6f}"
    )

    print(
        f"Mean Brier Score: "
        f"{mean_brier_score:.6f}"
    )

    print("=" * 70)

def run_walk_forward_evaluation(
    race_df: pd.DataFrame,
    races: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    min_training_races: int = 10,
    max_races: int = 5,
) -> pd.DataFrame:
    """
    Run chronological walk-forward evaluation across multiple races.

    For each target race:
        1. Use only races before the target for training.
        2. Fit the winner model on all available training races.
        3. Predict the target race.
        4. Calculate Top-1, Top-3, Log Loss and Brier Score.
    """

    results = []

    eligible_races = races.iloc[min_training_races:]

    if max_races > 0:
        eligible_races = eligible_races.head(max_races)

    print("\n" + "=" * 70)
    print("MULTI-RACE WALK-FORWARD EVALUATION")
    print("=" * 70)

    print(f"Minimum training races : {min_training_races}")
    print(f"Target races evaluated  : {len(eligible_races)}")
    print("=" * 70)

    for index, target_race in eligible_races.iterrows():

        target_season = int(target_race["season"])
        target_round = int(target_race["round"])

        print("\n" + "-" * 70)
        print(
            f"Evaluating target race "
            f"{target_season} R{target_round}"
        )
        print(
            f"Event: {target_race['event_name']}"
        )
        print("-" * 70)

        train_df, target_df = chronological_split(
        race_df=race_df,
        target_season=target_season,
        target_round=target_round,
        )

        train_races = (
            train_df[
                ["season", "round"]
            ]
            .drop_duplicates()
            .sort_values(["season", "round"])
            .reset_index(drop=True)
        )

        if train_df.empty or target_df.empty:
            print(
                "Skipping race because training or "
                "target data is empty."
            )
            continue

        print(
            f"Training races: {len(train_races)} | "
            f"Training rows: {len(train_df)} | "
            f"Target rows: {len(target_df)}"
        )

        

        model = WinnerPredictor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        model.fit_full(train_df)

        predictions = model.predict_probabilities(
            target_df
        )

        actual_winner_rows = target_df[
            target_df["is_winner"] == 1
        ]

        if actual_winner_rows.empty:
            print(
                "Skipping race because actual winner "
                "could not be determined."
            )
            continue

        actual_winner = str(
            actual_winner_rows.iloc[0]["driver"]
        )

        metrics = calculate_race_metrics(
            predictions=predictions,
            actual_winner=actual_winner,
        )

        result = {
            "season": target_season,
            "round": target_round,
            "event_name": target_race["event_name"],
            "training_races": len(train_races),
            "training_rows": len(train_df),
            **metrics,
        }

        results.append(result)

        print(
            f"Predicted: {metrics['predicted_winner']} | "
            f"Actual: {metrics['actual_winner']} | "
            f"Top-1: {metrics['top1_correct']} | "
            f"Top-3: {metrics['top3_correct']}"
        )

        print(
            f"Actual probability: "
            f"{metrics['actual_probability']:.6f}"
        )

        print(
            f"Log Loss: "
            f"{metrics['log_loss']:.6f} | "
            f"Brier: "
            f"{metrics['brier_score']:.6f}"
        )

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("MULTI-RACE EVALUATION COMPLETE")
    print("=" * 70)

    return results_df

if __name__ == "__main__":
    main()