"""
Small test for WinnerPredictor.fit_full().
"""

from data.collector import FastF1DataCollector
from data.preprocessor import DataPreprocessor
from models.winner_model import WinnerPredictor
import pandas as pd


def main() -> None:
    print("=" * 70)
    print("TESTING WinnerPredictor.fit_full()")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load historical data
    # ---------------------------------------------------------
    collector = FastF1DataCollector(force_synthetic=False)

    collected = collector.collect_historical_data(
        end_season=2025,
        seasons_back=5,
        target_track=None,
    )

    print(f"Race rows: {len(collected.race_df)}")
    print(f"Lap rows : {len(collected.lap_df)}")

    # ---------------------------------------------------------
    # 2. Prepare race-level data
    # ---------------------------------------------------------
    preprocessor = DataPreprocessor(window_size=6)

    prepared = preprocessor.prepare_datasets(
        collected.race_df,
        collected.lap_df,
    )

    race_df = prepared.race_df

    # ---------------------------------------------------------
    # 3. Select first 10 historical races
    # ---------------------------------------------------------
    races = (
        race_df[
            ["season", "round"]
        ]
        .drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )

    target = races.iloc[10]

    train_races = races.iloc[:10]

    train_df = race_df.merge(
        train_races,
        on=["season", "round"],
        how="inner",
    ).copy()

    print("\nTraining period:")
    print(
        f"First race: "
        f"{int(train_races.iloc[0]['season'])} "
        f"R{int(train_races.iloc[0]['round'])}"
    )
    print(
        f"Last race : "
        f"{int(train_races.iloc[-1]['season'])} "
        f"R{int(train_races.iloc[-1]['round'])}"
    )
    print(f"Training races: {len(train_races)}")
    print(f"Training rows : {len(train_df)}")

    # ---------------------------------------------------------
    # 4. Build feature lists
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

    print(f"\nNumeric features    : {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")

    # ---------------------------------------------------------
    # 5. Create model
    # ---------------------------------------------------------
    model = WinnerPredictor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    # ---------------------------------------------------------
    # 6. Fit on ALL historical training rows
    # ---------------------------------------------------------
    model.fit_full(train_df)

    # ---------------------------------------------------------
    # 7. Verify model state
    # ---------------------------------------------------------
    if not model.is_fitted:
        raise AssertionError(
            "fit_full() completed but model.is_fitted is False."
        )

    print("\nfit_full() test: PASSED")
    print(f"Model fitted on {len(train_df)} rows.")
    print(f"Model fitted on {len(train_races)} complete races.")

    print("\nTarget race:")
    print(
        f"{int(target['season'])} R{int(target['round'])}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()