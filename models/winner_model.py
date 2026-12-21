"""Winner prediction model using scikit-learn."""
# this is my winner_model.py file.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.logger import get_logger


@dataclass
class WinnerModelConfig:
    """Model hyperparameters and algorithm choice."""

    algorithm: str = "random_forest"
    random_state: int = 42
    n_estimators: int = 500
    max_depth: int = 12


class WinnerPredictor:
    """Driver winner-probability model."""

    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        config: Optional[WinnerModelConfig] = None,
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.config = config or WinnerModelConfig()
        self.logger = get_logger("f1_prediction.winner_model")
        self.pipeline = self._build_pipeline()
        self.is_fitted = False

    def _build_pipeline(self) -> Pipeline:
        """Build preprocessing + estimator pipeline."""
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ]
        )

        if self.config.algorithm == "gradient_boosting":
            estimator = GradientBoostingClassifier(
                random_state=self.config.random_state,
                n_estimators=max(150, self.config.n_estimators // 2),
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
            )
        else:
            estimator = RandomForestClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                min_samples_leaf=2,
                random_state=self.config.random_state,
                n_jobs=1,
                class_weight="balanced_subsample",
            )

        return Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])

    def fit(self, race_df: pd.DataFrame, label_col: str = "is_winner") -> dict[str, float]:
        """Fit model and return validation metrics."""
        if race_df.empty:
            raise ValueError("Cannot fit winner model with an empty dataframe.")

        train_df = race_df.dropna(subset=self.numeric_features + self.categorical_features + [label_col]).copy()
        if train_df[label_col].nunique() < 2:
            raise ValueError("Winner label has only one class; cannot train classifier.")

        x = train_df[self.numeric_features + self.categorical_features]
        y = train_df[label_col].astype(int)

        x_train, x_val, y_train, y_val, split_meta = self._train_val_split(train_df, x, y)

        self.pipeline.fit(x_train, y_train)
        self.is_fitted = True

        val_proba = self.pipeline.predict_proba(x_val)[:, 1]
        metrics = {
            "roc_auc": float(roc_auc_score(y_val, val_proba)),
            "avg_precision": float(average_precision_score(y_val, val_proba)),
            "validation_rows": float(len(y_val)),
            **split_meta,
        }
        self.logger.info(
            "Winner model fitted | split=%s | ROC-AUC=%.3f | AP=%.3f | validation_rows=%s",
            metrics.get("split_mode", "unknown"),
            metrics["roc_auc"],
            metrics["avg_precision"],
            int(metrics["validation_rows"]),
        )
        return metrics
    
    def fit_full(self, race_df: pd.DataFrame) -> None:
        """
        Fit the winner model using all supplied historical races.

        Unlike fit(), this method does not create an internal
        validation split. It is intended for chronological
        walk-forward evaluation where all races before the target
        race must be used for training.
        """
        if race_df.empty:
            raise ValueError("Training dataframe is empty.")

        missing_columns = [
            column
            for column in self.numeric_features + self.categorical_features
            if column not in race_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Training dataframe is missing required columns: "
                f"{missing_columns}"
            )

        if "is_winner" not in race_df.columns:
            raise ValueError(
                "Training dataframe must contain the 'is_winner' column."
            )

        x = race_df[
            self.numeric_features + self.categorical_features
        ].copy()

        y = race_df["is_winner"].astype(int)

        if y.nunique() < 2:
            raise ValueError(
                "Training data must contain both winner and non-winner classes."
            )

        self.pipeline.fit(x, y)
        self.is_fitted = True

        self.logger.info(
            "Winner model fitted on all historical training data | "
            "training_rows=%d | training_races=%d",
            len(race_df),
            race_df[["season", "round"]].drop_duplicates().shape[0],
        )

    def _train_val_split(
        self,
        train_df: pd.DataFrame,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, float | str]]:
        """Split train/validation with race-group holdout when possible."""
        race_cols = [col for col in ["season", "round", "track_name", "event_name"] if col in train_df.columns]
        if len(race_cols) >= 2:
            race_key = train_df[race_cols].astype(str).agg("|".join, axis=1)
            unique_races = race_key.drop_duplicates().to_numpy()
            if len(unique_races) >= 3:
                rng = np.random.default_rng(self.config.random_state)
                shuffled = unique_races.copy()
                rng.shuffle(shuffled)
                n_val_races = max(1, int(round(0.2 * len(shuffled))))
                val_races = set(shuffled[:n_val_races].tolist())
                val_mask = race_key.isin(val_races)
                train_mask = ~val_mask

                if (
                    bool(val_mask.any())
                    and bool(train_mask.any())
                    and y.loc[val_mask].nunique() >= 2
                    and y.loc[train_mask].nunique() >= 2
                ):
                    return (
                        x.loc[train_mask].copy(),
                        x.loc[val_mask].copy(),
                        y.loc[train_mask].copy(),
                        y.loc[val_mask].copy(),
                        {
                            "split_mode": "grouped_race_holdout",
                            "validation_races": float(len(val_races)),
                        },
                    )

        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=self.config.random_state,
            stratify=y,
        )
        return (
            x_train,
            x_val,
            y_train,
            y_val,
            {"split_mode": "row_stratified_holdout", "validation_races": 0.0},
        )

    def predict_probabilities(self, candidate_df: pd.DataFrame) -> pd.DataFrame:
        """Predict winner probabilities for candidate drivers in a target race."""
        if not self.is_fitted:
            raise RuntimeError("WinnerPredictor is not fitted.")
        if candidate_df.empty:
            raise ValueError("Candidate dataframe is empty.")

        x = candidate_df[self.numeric_features + self.categorical_features]
        raw_prob = self.pipeline.predict_proba(x)[:, 1]
        prob = np.clip(raw_prob, 1e-8, 1.0)
        prob = prob / prob.sum()

        result = candidate_df[["driver", "team", "grid_position"]].copy()
        result["win_probability"] = prob
        result = result.sort_values("win_probability", ascending=False).reset_index(drop=True)
        return result

    def save(self, path: Path | str) -> None:
        """Persist model and metadata."""
        payload = {
            "pipeline": self.pipeline,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "config": self.config,
        }
        joblib.dump(payload, Path(path))

    @classmethod
    def load(cls, path: Path | str) -> "WinnerPredictor":
        """Load model from disk."""
        payload = joblib.load(Path(path))
        model = cls(
            numeric_features=payload["numeric_features"],
            categorical_features=payload["categorical_features"],
            config=payload["config"],
        )
        model.pipeline = payload["pipeline"]
        model.is_fitted = True
        return model
