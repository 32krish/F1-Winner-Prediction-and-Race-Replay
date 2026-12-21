# F1 Winner Prediction & Race Replay System

An end-to-end Python system for Formula 1 race analytics, winner prediction, lap-by-lap simulation, and real-time race replay. The project combines official FastF1 race data, machine learning models, a stochastic simulation engine, and an Arcade-based visualization window.

The system has two clear modes:

- Official historical mode: loads completed race classifications and lap records from FastF1 for accurate previous-race leaderboards.
- Prediction/simulation mode: predicts winner probabilities and simulates future or hypothetical races with lap-by-lap race dynamics.

## Highlights

- Built a modular Formula 1 analytics pipeline using `FastF1`, `pandas`, `scikit-learn`, `PyTorch`, `Arcade`, and `matplotlib`.
- Implemented official historical replay support so completed race leaderboards come from real FastF1 classification data instead of simulated output.
- Trained a race-level winner probability model with feature engineering for driver form, team performance, grid position, track profile, weather, and tire degradation.
- Developed a PyTorch LSTM lap dynamics model for lap time, pit stop, overtake, and tire degradation signals.
- Built a lap-by-lap simulation engine with tire wear, pit strategy, DRS-style overtake probability, weather, safety car logic, and stochastic race variation.
- Created a real-time Arcade replay window with telemetry-driven track geometry, moving cars, live leaderboard, lap counter, event feed, and team colors.
- Added strict FastF1 mode, deterministic/evaluation mode, and historical-only mode for reliable demos and validation.

## Tech Stack

- Python 3.11+
- FastF1
- pandas / numpy
- scikit-learn
- PyTorch
- Arcade
- matplotlib
- joblib

## Project Structure

```text
f1_prediction_project/
|-- main.py
|-- requirements.txt
|-- README.md
|-- RESUME_PROJECT_SUMMARY.md
|-- data/
|   |-- collector.py
|   |-- preprocessor.py
|   |-- cache/
|-- models/
|   |-- winner_model.py
|   |-- lap_time_model.py
|-- simulation/
|   |-- entities.py
|   |-- race_simulator.py
|   |-- real_race_builder.py
|-- visualization/
|   |-- arcade_replay.py
|   |-- arcade_replay_v3.py
|   |-- track_loader.py
|   |-- track_builder.py
|   |-- kerb_generator.py
|   |-- car_renderer.py
|-- utils/
|   |-- analytics.py
|   |-- config.py
|   |-- logger.py
|-- artifacts/
```

## Setup

Create and activate a virtual environment:

```powershell
cd "E:\SEM 6\PM\F1_WINNER_PREDICTION\f1_prediction_project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Clear broken proxy values before using FastF1 real-data mode:

```powershell
Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue
```

## Run Official Historical Results

Use this when you want the correct leaderboard for a completed race:

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1 --no-visual
```

Launch the official replay window:

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1
```

Historical mode uses real FastF1 race classification. It is the correct mode for previous matches.

## Run Prediction + Simulation

Use this for predictive modeling and simulated race output:

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --strict-fastf1 --deterministic-grid --eval-mode --seed 42 --no-visual
```

Launch the simulated replay window:

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --strict-fastf1 --deterministic-grid --eval-mode --seed 42
```

Offline fallback demo:

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --synthetic-only --deterministic-grid --eval-mode --seed 42 --no-visual
```

## Important Modes

- `--historical-only`: skips ML/simulation and prints official FastF1 race results.
- `--strict-fastf1`: fails if real FastF1 data is unavailable instead of silently using synthetic fallback.
- `--replay-mode real`: uses official race results for replay when available.
- `--synthetic-only`: runs an offline demo with generated data.
- `--deterministic-grid`: removes random qualifying noise for repeatable runs.
- `--eval-mode`: reduces simulation randomness and disables weather/safety car chaos for stable evaluation.
- `--seed 42`: makes stochastic simulation repeatable.
- `--no-visual`: disables Arcade window for faster CLI testing.

## Model Logic

### Winner Prediction Model

The winner model is a scikit-learn pipeline with:

- Median/mode imputation
- Numeric standardization
- One-hot encoding for driver/team/track categories
- RandomForest or GradientBoosting classifier
- Probability normalization across the race grid

Feature groups include:

- Driver history: wins, podium rate, average finish, prior points
- Team/car history: team points per race and win rate
- Track profile: type, difficulty, overtaking score, lap count
- Starting grid and qualifying importance
- Weather and tire degradation features

### Lap Dynamics Model

The lap model is a PyTorch LSTM trained on sliding windows of lap-level features. It predicts:

- Next lap time
- Pit stop probability
- Overtake probability
- Tire degradation impact

The simulator blends model output with physics-inspired race logic for tire wear, fuel load, weather, pit loss, DRS-style overtaking, and safety car behavior.

## Visualization

The Arcade replay system includes:

- Real FastF1 telemetry track geometry through fastest-lap positional data
- Track boundaries, asphalt, kerbs, and racing line rendering
- Rotated cars with team colors, glow, trails, and pit indicators
- Live leaderboard with gaps, lap count, status, and event feed
- Keyboard controls for pause, speed, restart, camera, and minimap

## Accuracy Notes

Historical leaderboards are accurate when FastF1 has the race data available and the project runs in `--historical-only` or `--replay-mode real`.

Future race prediction is probabilistic. No model can guarantee perfect future F1 race winners because outcomes depend on crashes, reliability, penalties, weather, strategy calls, upgrades, and race incidents. This project reports probabilities and simulated scenarios rather than claiming certainty.

## Known Operational Issues

- FastF1 requires internet access for uncached sessions.
- Broken proxy variables such as `HTTP_PROXY=http://127.0.0.1:9` can cause long hangs.
- Some very recent sessions may have incomplete timing/message data in FastF1.
- Arcade visualization requires a working desktop graphics environment.

## Verified Example

Command:

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1 --no-visual
```

Example top classification from FastF1 cache:

```text
1 RUS Mercedes
2 ANT Mercedes
3 LEC Ferrari
4 HAM Ferrari
5 NOR McLaren
6 VER Red Bull Racing
```
