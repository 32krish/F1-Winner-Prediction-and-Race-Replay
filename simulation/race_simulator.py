"""Lap-by-lap race simulation engine."""
# this is my race_simulator.py file.

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from models.lap_time_model import LapTimePredictor
from simulation.entities import DriverState, LapSnapshot, RaceSimulationResult
from utils.config import (
    DRS_OVERTAKE_BONUS,
    PIT_STOP_BASE_SECONDS,
    SAFETY_CAR_LAP_MULTIPLIER,
    TIRE_DEGRADATION_PER_LAP,
    TrackProfile,
)
from utils.logger import get_logger


@dataclass
class _LapComputation:
    """Intermediate per-driver lap outputs."""

    lap_time_s: float
    predicted_overtake: float
    predicted_pit: float
    pit_stop: bool


class RaceSimulator:
    """Race simulator with stochastic overtakes, pit logic, and weather."""

    def __init__(
        self,
        track_profile: TrackProfile,
        lap_model: Optional[LapTimePredictor] = None,
        random_seed: Optional[int] = None,
        variability_scale: float = 1.0,
    ) -> None:
        self.track = track_profile
        self.lap_model = lap_model
        self.rng = np.random.default_rng(random_seed)
        self.variability_scale = float(np.clip(variability_scale, 0.05, 2.5))
        self.logger = get_logger("f1_prediction.simulator")

    def simulate_race(
        self,
        participants: pd.DataFrame,
        winner_probabilities: pd.DataFrame,
        total_laps: Optional[int] = None,
        enable_weather: bool = True,
        enable_safety_car: bool = True,
    ) -> RaceSimulationResult:
        """Run a complete race simulation and return rich outputs."""
        if participants.empty:
            raise ValueError("Cannot simulate race without participants.")
        laps = int(total_laps or self.track.laps)
        states = self._initialize_states(participants, winner_probabilities)
        events: list[str] = []

        weather_timeline = self._build_weather_timeline(
            laps,
            base_temp=float(participants["weather_temp_c"].median() if "weather_temp_c" in participants else 28.0),
            base_rain=float(
                participants["weather_rainfall_mm"].median() if "weather_rainfall_mm" in participants else 0.0
            ),
            enabled=enable_weather,
        )

        safety_car_remaining = 0
        for lap in range(1, laps + 1):
            weather = weather_timeline[lap - 1]
            if enable_safety_car:
                safety_car_remaining = self._update_safety_car(lap, safety_car_remaining, events)
            safety_car_active = safety_car_remaining > 0

            ordered = sorted(states, key=lambda state: state.current_position)
            calculations: dict[str, _LapComputation] = {}
            for state in ordered:
                calc = self._compute_driver_lap(
                    state=state,
                    lap=lap,
                    total_laps=laps,
                    weather=weather,
                    safety_car_active=safety_car_active,
                )
                calculations[state.driver] = calc

            if not safety_car_active:
                self._apply_overtake_logic(ordered, calculations, lap, events)

            for state in states:
                comp = calculations[state.driver]
                state.total_time_s += comp.lap_time_s

            states = sorted(states, key=lambda state: state.total_time_s)
            for position, state in enumerate(states, start=1):
                state.current_position = position
                comp = calculations[state.driver]
                speed = (self.track.length_km / (comp.lap_time_s / 3600.0)) if comp.lap_time_s > 0 else 0.0
                snapshot = LapSnapshot(
                    lap=lap,
                    lap_time_s=comp.lap_time_s,
                    cumulative_time_s=state.total_time_s,
                    position=position,
                    tire_compound=state.tire_compound,
                    tire_wear=float(np.clip(state.tire_wear, 0.0, 1.0)),
                    pit_stop=comp.pit_stop,
                    weather_temp_c=float(weather["temp"]),
                    rainfall_mm=float(weather["rain"]),
                    safety_car_active=safety_car_active,
                    speed_kmh=float(speed),
                )
                state.append_snapshot(snapshot)

        standings = self._build_final_standings(states)
        lap_records = {state.driver: state.history for state in states}
        result = RaceSimulationResult(
            track_name=self.track.name,
            total_laps=laps,
            standings=standings,
            lap_records=lap_records,
            events=events,
            winner_probabilities=winner_probabilities.copy(),
        )
        return result

    def _initialize_states(
        self,
        participants: pd.DataFrame,
        winner_probabilities: pd.DataFrame,
    ) -> list[DriverState]:
        """Initialize mutable driver state for simulation."""
        merged = participants.merge(
            winner_probabilities[["driver", "win_probability"]],
            on="driver",
            how="left",
        )
        merged["win_probability"] = merged["win_probability"].fillna(1.0 / max(len(merged), 1))

        states: list[DriverState] = []
        ordered = merged.sort_values("grid_position").reset_index(drop=True)
        for idx, row in ordered.iterrows():
            compound = self._select_starting_compound(rainfall=float(row.get("weather_rainfall_mm", 0.0)))
            states.append(
                DriverState(
                    driver=str(row["driver"]),
                    team=str(row["team"]),
                    grid_position=int(row["grid_position"]),
                    base_skill=float(row.get("driver_skill_prior", 0.72)),
                    team_performance=float(row.get("team_perf_prior", 0.72)),
                    winner_probability=float(row["win_probability"]),
                    current_position=idx + 1,
                    tire_compound=compound,
                    tire_wear=float(self.rng.uniform(0.04, 0.11)),
                    tire_age_laps=1,
                )
            )
        return states

    def _compute_driver_lap(
        self,
        state: DriverState,
        lap: int,
        total_laps: int,
        weather: dict[str, float],
        safety_car_active: bool,
    ) -> _LapComputation:
        """Compute lap time and decisions for a single driver."""
        fuel_effect = max(0.0, 1.0 - lap / max(total_laps, 1)) * 1.6
        tire_penalty = state.tire_wear * (4.2 + 2.6 * self.track.difficulty)
        driver_factor = (1.0 - state.base_skill) * 7.8
        team_factor = (1.0 - state.team_performance) * 4.3
        winner_bias = (1.0 - state.winner_probability) * 0.9
        weather_penalty = (
            weather["rain"] * (2.5 + self.track.difficulty * 4.0)
            + abs(weather["temp"] - 29.0) * 0.06
        )
        traffic_penalty = max(0, 5 - state.current_position) * 0.06 if lap <= 5 else 0.0

        base_lap = (
            self.track.base_lap_time
            + driver_factor
            + team_factor
            + tire_penalty
            + weather_penalty
            + traffic_penalty
            + winner_bias
            - fuel_effect
        )
        random_noise = self.rng.normal(0.0, (0.25 + 0.28 * self.track.difficulty) * self.variability_scale)
        lap_time = max(50.0, base_lap + random_noise)

        model_pred = None
        if self.lap_model is not None and self.lap_model.is_fitted:
            sequence = self._build_model_sequence(state, lap, total_laps, weather)
            try:
                model_pred = self.lap_model.predict_next(sequence)
                lap_time = 0.65 * lap_time + 0.35 * model_pred["lap_time_s"]
            except Exception:
                model_pred = None

        pit_probability = self._pit_probability(state, lap, total_laps, weather["rain"])
        overtake_signal = 0.15 + self.track.overtaking_score * 0.45
        degradation_impact = 0.0
        if model_pred:
            pit_probability = 0.55 * pit_probability + 0.45 * model_pred["pit_probability"]
            overtake_signal = 0.50 * overtake_signal + 0.50 * model_pred["overtake_probability"]
            degradation_impact = model_pred["degradation_impact"]

        pit_stop = False
        if (not safety_car_active and self.rng.random() < pit_probability) or state.tire_wear > 0.92:
            pit_stop = True
            lap_time += self.track.pit_loss_seconds + PIT_STOP_BASE_SECONDS + self.rng.normal(
                0.0, 0.45 * self.variability_scale
            )
            state.pit_stops += 1
            state.tire_compound = self._choose_next_compound(
                current_compound=state.tire_compound,
                laps_remaining=total_laps - lap,
                rainfall=weather["rain"],
            )
            state.tire_wear = 0.06 + self.rng.uniform(0.0, 0.04 * self.variability_scale)
            state.tire_age_laps = 1
        else:
            wear_gain = self._wear_gain(state.tire_compound, weather["rain"], safety_car_active)
            wear_gain += degradation_impact * 0.006
            state.tire_wear = float(np.clip(state.tire_wear + wear_gain, 0.0, 1.0))
            state.tire_age_laps += 1

        if safety_car_active:
            lap_time *= SAFETY_CAR_LAP_MULTIPLIER
            overtake_signal *= 0.25

        return _LapComputation(
            lap_time_s=float(lap_time),
            predicted_overtake=float(np.clip(overtake_signal, 0.0, 1.0)),
            predicted_pit=float(np.clip(pit_probability, 0.0, 1.0)),
            pit_stop=pit_stop,
        )

    def _apply_overtake_logic(
        self,
        ordered_states: list[DriverState],
        calculations: dict[str, _LapComputation],
        lap: int,
        events: list[str],
    ) -> None:
        """Inject overtake variability based on pace differences and stochasticity."""
        for idx in range(1, len(ordered_states)):
            leader = ordered_states[idx - 1]
            follower = ordered_states[idx]
            leader_calc = calculations[leader.driver]
            follower_calc = calculations[follower.driver]

            gap = follower.total_time_s - leader.total_time_s
            pace_delta = leader_calc.lap_time_s - follower_calc.lap_time_s
            drs_enabled = gap < 1.0
            drs_bonus = DRS_OVERTAKE_BONUS + 0.02 * self.track.drs_zones if drs_enabled else 0.0

            probability = self._sigmoid(
                1.2 * pace_delta
                + 0.65 * (1.4 - gap)
                + 1.1 * self.track.overtaking_score
                + 0.8 * follower_calc.predicted_overtake
                + drs_bonus
            )
            probability = 0.5 + (probability - 0.5) * self.variability_scale
            probability = float(np.clip(probability, 0.01, 0.85))

            if self.rng.random() < probability:
                base_gain = 0.55
                gain = float(np.clip(base_gain + self.rng.uniform(-0.37, 0.37) * self.variability_scale, 0.18, 0.92))
                follower_calc.lap_time_s = max(50.0, follower_calc.lap_time_s - gain)
                leader_calc.lap_time_s = leader_calc.lap_time_s + gain * 0.24
                events.append(f"Lap {lap}: {follower.driver} overtook {leader.driver}")

    def _build_final_standings(self, states: list[DriverState]) -> pd.DataFrame:
        """Create final standings dataframe."""
        if not states:
            return pd.DataFrame(
                columns=["position", "driver", "team", "total_time_s", "gap_to_leader_s", "pit_stops", "best_lap_s"]
            )

        leader_time = states[0].total_time_s
        rows = []
        for position, state in enumerate(states, start=1):
            best_lap = min((snap.lap_time_s for snap in state.history), default=np.nan)
            rows.append(
                {
                    "position": position,
                    "driver": state.driver,
                    "team": state.team,
                    "total_time_s": state.total_time_s,
                    "gap_to_leader_s": state.total_time_s - leader_time,
                    "pit_stops": state.pit_stops,
                    "best_lap_s": best_lap,
                }
            )
        return pd.DataFrame(rows)

    def _build_weather_timeline(
        self,
        laps: int,
        base_temp: float,
        base_rain: float,
        enabled: bool,
    ) -> list[dict[str, float]]:
        """Generate lap-by-lap weather timeline."""
        if not enabled:
            return [{"temp": base_temp, "rain": 0.0} for _ in range(laps)]

        timeline: list[dict[str, float]] = []
        temp = float(base_temp)
        rain = float(np.clip(base_rain, 0.0, 1.0))

        for _ in range(laps):
            shower_boost = 0.0
            if self.rng.random() < (0.035 * self.variability_scale):
                shower_boost = float(self.rng.uniform(0.12, 0.35) * self.variability_scale)
            rain = float(np.clip(rain + self.rng.normal(0.0, 0.045 * self.variability_scale) + shower_boost, 0.0, 1.0))
            temp = float(np.clip(temp + self.rng.normal(0.0, 0.22 * self.variability_scale) - rain * 0.15, 12.0, 42.0))
            timeline.append({"temp": temp, "rain": rain})
        return timeline

    def _update_safety_car(self, lap: int, remaining: int, events: list[str]) -> int:
        """Update safety car state for current lap."""
        if remaining > 0:
            return remaining - 1

        incident_prob = (0.0045 + 0.004 * self.track.difficulty) * self.variability_scale
        if lap > 3 and self.rng.random() < incident_prob:
            duration = int(self.rng.integers(2, 5))
            events.append(f"Lap {lap}: Safety Car deployed for {duration} laps")
            return duration
        return 0

    def _build_model_sequence(
        self,
        state: DriverState,
        lap: int,
        total_laps: int,
        weather: dict[str, float],
    ) -> np.ndarray:
        """Construct an input sequence compatible with the lap model."""
        window = self.lap_model.config.input_size  # type: ignore[union-attr]
        feature_rows = []
        history = state.history[-6:] if len(state.history) >= 1 else []
        for snap in history:
            feature_rows.append(
                [
                    np.clip(snap.lap / max(total_laps, 1), 0.0, 1.0),
                    snap.position / 20.0,
                    snap.tire_wear,
                    self._compound_code(snap.tire_compound),
                    state.winner_probability,
                    state.team_performance,
                    self.track.difficulty,
                    np.clip(snap.rainfall_mm, 0.0, 1.0),
                    np.clip((snap.weather_temp_c - 5.0) / 40.0, 0.0, 1.0),
                ]
            )

        while len(feature_rows) < 6:
            feature_rows.insert(
                0,
                [
                    np.clip((lap - 1) / max(total_laps, 1), 0.0, 1.0),
                    state.current_position / 20.0,
                    state.tire_wear,
                    self._compound_code(state.tire_compound),
                    state.winner_probability,
                    state.team_performance,
                    self.track.difficulty,
                    np.clip(weather["rain"], 0.0, 1.0),
                    np.clip((weather["temp"] - 5.0) / 40.0, 0.0, 1.0),
                ],
            )
        sequence = np.array(feature_rows[-6:], dtype=np.float32)
        if sequence.shape[1] != window:
            # Graceful fallback for any feature-size mismatch.
            sequence = sequence[:, :window] if sequence.shape[1] > window else np.pad(
                sequence, ((0, 0), (0, window - sequence.shape[1])), mode="edge"
            )
        return sequence

    def _compound_code(self, compound: str) -> float:
        """Map tire compound to numeric code used by the network."""
        mapping = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0, "INTERMEDIATE": 3.0, "WET": 4.0}
        return mapping.get(compound.upper(), 5.0)

    def _pit_probability(self, state: DriverState, lap: int, total_laps: int, rainfall: float) -> float:
        """Estimate pit stop probability for current lap."""
        threshold = {
            "SOFT": 0.74,
            "MEDIUM": 0.82,
            "HARD": 0.89,
            "INTERMEDIATE": 0.76,
            "WET": 0.80,
        }.get(state.tire_compound, 0.8)

        wear_term = (state.tire_wear - threshold) * 9.0
        race_phase = np.clip(lap / max(total_laps, 1), 0.0, 1.0)
        phase_term = 3.0 * max(0.0, race_phase - 0.12)
        rain_term = rainfall * 1.3
        return float(np.clip(self._sigmoid(wear_term + phase_term + rain_term), 0.01, 0.95))

    def _wear_gain(self, compound: str, rainfall: float, safety_car_active: bool) -> float:
        """Compute tire wear increase for one lap."""
        base = TIRE_DEGRADATION_PER_LAP.get(compound, TIRE_DEGRADATION_PER_LAP["UNKNOWN"])
        modifier = 1.0 + self.track.difficulty * 0.22 + rainfall * 0.35
        if safety_car_active:
            modifier *= 0.55
        noise = self.rng.normal(0.0, 0.0025 * self.variability_scale)
        return float(max(0.001, base * modifier + noise))

    def _select_starting_compound(self, rainfall: float) -> str:
        """Sample opening compound based on conditions."""
        if rainfall > 0.55:
            return "WET"
        if rainfall > 0.30:
            return "INTERMEDIATE"
        return str(self.rng.choice(["SOFT", "MEDIUM"], p=[0.43, 0.57]))

    def _choose_next_compound(self, current_compound: str, laps_remaining: int, rainfall: float) -> str:
        """Choose next stint tire compound."""
        if rainfall > 0.62:
            return "WET"
        if rainfall > 0.35:
            return "INTERMEDIATE"
        if laps_remaining < 14:
            return "SOFT"
        if current_compound == "SOFT":
            return str(self.rng.choice(["MEDIUM", "HARD"], p=[0.68, 0.32]))
        if current_compound == "MEDIUM":
            return str(self.rng.choice(["HARD", "SOFT"], p=[0.57, 0.43]))
        return "MEDIUM"

    def _sigmoid(self, value: float) -> float:
        """Numerically stable sigmoid helper."""
        return float(1.0 / (1.0 + np.exp(-np.clip(value, -20.0, 20.0))))
