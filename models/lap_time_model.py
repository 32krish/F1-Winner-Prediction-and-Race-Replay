"""PyTorch LSTM model for lap-level dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from utils.logger import get_logger

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - informative runtime failure
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


@dataclass
class LapModelConfig:
    """Training and architecture configuration."""

    input_size: int
    hidden_size: int = 96
    num_layers: int = 2
    dropout: float = 0.20
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 18
    random_state: int = 42


class LapLSTM(nn.Module):
    """LSTM with multi-head outputs for lap dynamics."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        latent = self.norm(last_hidden)
        return self.head(latent)


class LapTimePredictor:
    """Wrapper for training and inference of lap-level LSTM."""

    def __init__(self, config: LapModelConfig, device: Optional[str] = None) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for LapTimePredictor but is not installed.")

        self.logger = get_logger("f1_prediction.lap_model")
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(config.random_state)
        np.random.seed(config.random_state)

        self.model = LapLSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(self.device)

        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.target_mean: Optional[np.ndarray] = None
        self.target_std: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Train LSTM on sequence windows."""
        if x.size == 0 or y.size == 0:
            raise ValueError("Lap model received an empty training dataset.")
        if x.ndim != 3:
            raise ValueError("Lap model input must be 3D: [samples, window, features].")

        x_scaled = self._fit_transform_features(x)
        y_scaled = self._fit_transform_targets(y)

        x_train, y_train, x_val, y_val = self._split_train_val(x_scaled, y_scaled, val_ratio=0.15)
        train_loader = self._build_loader(x_train, y_train, shuffle=True)
        val_loader = self._build_loader(x_val, y_val, shuffle=False)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=1e-4)
        mse_loss = nn.MSELoss()
        bce_loss = nn.BCEWithLogitsLoss()

        best_val = float("inf")
        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            train_losses = []
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                pred = self.model(batch_x)
                loss = self._combined_loss(pred, batch_y, mse_loss, bce_loss)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    pred = self.model(batch_x)
                    loss = self._combined_loss(pred, batch_y, mse_loss, bce_loss)
                    val_losses.append(loss.item())

            mean_train = float(np.mean(train_losses)) if train_losses else float("nan")
            mean_val = float(np.mean(val_losses)) if val_losses else float("nan")
            if mean_val < best_val:
                best_val = mean_val
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

            self.logger.info(
                "Lap model epoch %02d/%02d | train=%.4f | val=%.4f",
                epoch,
                self.config.epochs,
                mean_train,
                mean_val,
            )

        self.model.load_state_dict(best_state)
        self.is_fitted = True
        return {"best_val_loss": float(best_val), "epochs": float(self.config.epochs)}

    def predict_next(self, sequence: np.ndarray) -> dict[str, float]:
        """Predict next-lap quantities from one feature sequence."""
        if not self.is_fitted:
            raise RuntimeError("LapTimePredictor is not fitted.")

        if sequence.ndim == 2:
            sequence = np.expand_dims(sequence, axis=0)
        if sequence.ndim != 3:
            raise ValueError("Sequence must be shape [window, features] or [batch, window, features].")

        x_scaled = self._transform_features(sequence)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            raw = self.model(x_tensor).detach().cpu().numpy()

        output = self._inverse_targets(raw)[0]
        return {
            "lap_time_s": float(max(50.0, output[0])),
            "pit_probability": float(self._sigmoid(output[1])),
            "overtake_probability": float(self._sigmoid(output[2])),
            "degradation_impact": float(max(0.0, output[3])),
        }

    def save(self, path: Path | str) -> None:
        """Save model weights and preprocessing metadata."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted LapTimePredictor.")
        payload = {
            "state_dict": self.model.state_dict(),
            "config": self.config,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: Path | str, device: Optional[str] = None) -> "LapTimePredictor":
        """Load trained model from disk."""
        load_path = Path(path)
        try:
            payload = torch.load(load_path, map_location=device or "cpu", weights_only=False)
        except TypeError:
            payload = torch.load(load_path, map_location=device or "cpu")
        model = cls(config=payload["config"], device=device)
        model.model.load_state_dict(payload["state_dict"])
        model.feature_mean = payload["feature_mean"]
        model.feature_std = payload["feature_std"]
        model.target_mean = payload["target_mean"]
        model.target_std = payload["target_std"]
        model.is_fitted = True
        model.model.eval()
        return model

    def _combined_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mse_loss: nn.Module,
        bce_loss: nn.Module,
    ) -> torch.Tensor:
        """Compute weighted multitask loss."""
        lap_time_loss = mse_loss(pred[:, 0], target[:, 0])
        pit_loss = bce_loss(pred[:, 1], target[:, 1])
        overtake_loss = bce_loss(pred[:, 2], target[:, 2])
        degradation_loss = mse_loss(pred[:, 3], target[:, 3])
        return 0.52 * lap_time_loss + 0.20 * pit_loss + 0.16 * overtake_loss + 0.12 * degradation_loss

    def _build_loader(self, x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        """Create tensor dataloader."""
        tensor_x = torch.tensor(x, dtype=torch.float32)
        tensor_y = torch.tensor(y, dtype=torch.float32)
        dataset = TensorDataset(tensor_x, tensor_y)
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, drop_last=False)

    def _split_train_val(
        self, x: np.ndarray, y: np.ndarray, val_ratio: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create deterministic train/validation split."""
        idx = np.arange(len(x))
        rng = np.random.default_rng(self.config.random_state)
        rng.shuffle(idx)
        cut = int(len(x) * (1.0 - val_ratio))
        train_idx = idx[:cut]
        val_idx = idx[cut:]
        return x[train_idx], y[train_idx], x[val_idx], y[val_idx]

    def _fit_transform_features(self, x: np.ndarray) -> np.ndarray:
        """Fit feature scaler and transform."""
        self.feature_mean = x.mean(axis=(0, 1), keepdims=True)
        self.feature_std = x.std(axis=(0, 1), keepdims=True) + 1e-6
        return (x - self.feature_mean) / self.feature_std

    def _transform_features(self, x: np.ndarray) -> np.ndarray:
        """Transform with fitted feature statistics."""
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Feature scaler is not fitted.")
        return (x - self.feature_mean) / self.feature_std

    def _fit_transform_targets(self, y: np.ndarray) -> np.ndarray:
        """Fit target scaler for regression channels while keeping logits labels."""
        y = y.copy()
        regression_idx = [0, 3]
        self.target_mean = np.zeros((1, y.shape[1]), dtype=np.float32)
        self.target_std = np.ones((1, y.shape[1]), dtype=np.float32)

        for index in regression_idx:
            mean = y[:, index].mean()
            std = y[:, index].std() + 1e-6
            self.target_mean[0, index] = mean
            self.target_std[0, index] = std
            y[:, index] = (y[:, index] - mean) / std

        y[:, 1] = np.clip(y[:, 1], 0.0, 1.0)
        y[:, 2] = np.clip(y[:, 2], 0.0, 1.0)
        return y

    def _inverse_targets(self, y: np.ndarray) -> np.ndarray:
        """Inverse-transform regression outputs."""
        if self.target_mean is None or self.target_std is None:
            raise RuntimeError("Target scaler is not fitted.")
        out = y.copy()
        for index in [0, 3]:
            out[:, index] = out[:, index] * self.target_std[0, index] + self.target_mean[0, index]
        return out

    def _sigmoid(self, x: float) -> float:
        """Stable sigmoid."""
        return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))
