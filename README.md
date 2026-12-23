<div align="center">

# 🏎️ GridLogic
### F1 Winner Prediction & Race Analytics Platform

**Turn Formula 1 race data into predictions, performance insights, and interactive race replays.**

<p>
  <a href="https://f1-winner-prediction-and-race-repla.vercel.app/">Live Demo</a> ·
  <a href="https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay">GitHub Repository</a> ·
  <a href="https://f1-winner-prediction-api.onrender.com/api/health">API Health</a>
</p>

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastF1](https://img.shields.io/badge/Data-FastF1-111111)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black)
![License](https://img.shields.io/badge/License-Add%20project%20license-lightgrey)

</div>

---

## Overview

**GridLogic** is an end-to-end Formula 1 analytics and race simulation project. It combines historical race and lap-level data, data preprocessing, machine learning, race simulation, and interactive visualisation in one platform.

The project is designed around two distinct workflows:

- **Historical race analysis and replay:** presents completed-race information from available FastF1 data or the project's verified precomputed fallback data.
- **Winner prediction and race simulation:** estimates driver win probabilities and generates lap-by-lap simulated race scenarios using trained models and stochastic race logic.

GridLogic also exposes analytics through a web application, with a React frontend and a FastAPI backend.

> **Important distinction:** Historical replay and future-race prediction are different modes. Historical results are data-driven records; predictions are estimates and simulated scenarios, not official results.

## Live Application

| Component | Link |
|---|---|
| Web application | [Open GridLogic](https://f1-winner-prediction-and-race-repla.vercel.app/) |
| Backend API health | [Check API status](https://f1-winner-prediction-api.onrender.com/api/health) |
| Source code | [GitHub repository](https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay) |

The deployed application uses **Vercel** for the frontend and **Render** for the backend API.


## Screenshots & Application Preview

### 1. Main Dashboard
![GridLogic Dashboard](screenshots/dashboard.png)

### 2. Prediction Dashboard
![Race Predictions](screenshots/dashboard-predictions.png)

### 3. Drivers Overview
![Drivers Overview](screenshots/drivers-overview.png)

### 4. Individual Driver Analytics
![Individual Driver Analytics](screenshots/individual-driver-analytics.png)

### 5. Race Analytics
![Lap Time Comparison](screenshots/lap-time-comparison.png)

![Tire Degradation](screenshots/tire-degradation-analysis.png)

![Position Changes](screenshots/position-changes-by-lap.png)

![Winner Probability](screenshots/predicted-winner-probability.png)

### 6. Race Replay Configuration
![Replay Configuration](screenshots/replay-configuration.png)

### 7. Race Simulation
![Race Simulation](screenshots/simulation-replay.png)

### 8. Race Events
![Race Events](screenshots/simulation-race-events.png)

---

## Key Features

### 1. Formula 1 data collection and preparation
- Collects race-session and lap-level information using FastF1.
- Uses pandas and NumPy for data preparation and feature engineering.
- Supports cached data and a precomputed Austrian Grand Prix dataset fallback in the backend workflow.
- Handles missing or incomplete timing data as part of the data pipeline.

### 2. Race winner probability prediction
- Trains a race-level classification model using historical driver, team, grid, track, weather, and performance features.
- Supports Random Forest and Gradient Boosting model choices in the Python pipeline.
- Produces driver-level probability estimates for a race candidate grid.
- Probabilities represent model estimates, not guaranteed outcomes.

### 3. Lap-time and race-dynamics modelling
- Uses a PyTorch LSTM model trained on sequential lap-level feature windows.
- Estimates lap-time and race-dynamics signals, including pit-stop and overtaking probabilities and tyre-degradation impact.
- Combines model output with simulation logic to create race scenarios.

### 4. Lap-by-lap race simulation
- Models tyre wear and degradation, pit strategy, weather variation, overtaking opportunities, and safety-car phases.
- Generates driver states, lap snapshots, race events, and final simulated standings.
- Supports seeded runs for repeatable simulation scenarios.

### 5. Historical race replay
- Reconstructs completed races from available historical lap and classification data.
- Displays driver positions, lap progression, leaderboard information, and final standings.
- Supports precomputed Austrian Grand Prix data for the deployed fallback workflow when live FastF1 access is unavailable.

### 6. Analytics and visualisation
- Analyses lap-time progression, driver positions, tyre degradation, and winner probabilities.
- Exports analytical plots and animations from the Python workflow.
- Includes an interactive web interface for exploring prediction and replay outputs.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Data acquisition | FastF1 |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Deep learning | PyTorch |
| Visualisation | Matplotlib, Arcade |
| Backend API | FastAPI |
| Frontend | React, Vite |
| Model/artifact storage | joblib, PyTorch model files |
| Deployment | Render, Vercel |

## System Architecture

```text
                 Formula 1 race data
                         |
                       FastF1
                         |
              Data collection / fallback
                         |
                Data preprocessing
                         |
              Feature engineering
                   /         \
                  /           \
       Winner prediction    Lap-time model
        (scikit-learn)       (PyTorch LSTM)
                  \           /
                   \         /
                 Race simulation
                         |
              Race states and analytics
                         |
              FastAPI backend service
                         |
                 React web frontend
                         |
          Prediction / Replay / Analytics
```

The repository also contains a Python command-line workflow and an Arcade-based desktop replay implementation.

## Repository Structure

The main Python project is organised into modular data, model, simulation, visualisation, and utility packages. The web client is maintained in the `frontend/` directory.

```text
F1-Winner-Prediction-and-Race-Replay/
├── api/
│   ├── server.py
│   └── replay_data.py
├── data/
│   ├── collector.py
│   ├── preprocessor.py
│   └── precomputed/
├── models/
│   ├── winner_model.py
│   └── lap_time_model.py
├── simulation/
│   ├── entities.py
│   ├── race_simulator.py
│   └── real_race_builder.py
├── visualization/
│   ├── arcade_replay.py
│   └── ...
├── utils/
│   ├── analytics.py
│   ├── config.py
│   └── logger.py
├── artifacts/
│   ├── plots/
│   ├── winner_model.joblib
│   └── lap_model.pt
├── frontend/
│   └── src/
├── main.py
├── requirements.txt
└── README.md
```

*The tree highlights key components; individual files may vary as the project evolves.*

## Run the Python Workflow Locally

### Prerequisites
- Python 3.11 or later
- Git
- Internet access for uncached FastF1 sessions
- A desktop graphics environment if launching the Arcade replay window

### 1. Clone the repository

```bash
git clone https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay.git
cd F1-Winner-Prediction-and-Race-Replay
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run a historical race workflow

For a completed race with strict FastF1 data requirements:

```bash
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1 --no-visual
```

To launch the Arcade replay window, omit `--no-visual`:

```bash
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1
```

### 5. Run winner prediction and race simulation

```bash
python main.py --season 2026 --track "Bahrain Grand Prix" --strict-fastf1 --deterministic-grid --eval-mode --seed 42 --no-visual
```

For an offline synthetic-data demonstration:

```bash
python main.py --season 2026 --track "Bahrain Grand Prix" --synthetic-only --deterministic-grid --eval-mode --seed 42 --no-visual
```

### Useful command-line options

| Option | Purpose |
|---|---|
| `--season` | Select the target season |
| `--track` | Select the Grand Prix |
| `--historical-only` | Load completed-race results and skip prediction/simulation |
| `--replay-mode` | Choose automatic, simulated, or real replay source |
| `--strict-fastf1` | Stop rather than silently use synthetic fallback data |
| `--synthetic-only` | Run with generated data without FastF1 collection |
| `--retrain` | Retrain saved models |
| `--winner-model` | Select `random_forest` or `gradient_boosting` |
| `--deterministic-grid` | Remove random qualifying noise from candidate-grid construction |
| `--eval-mode` | Reduce simulation randomness for more stable evaluation |
| `--seed` | Set a reproducible random seed |
| `--no-visual` | Run without opening the Arcade window |
| `--export-analytics` | Export static and animated analytics outputs |

## Model Approach

### Winner prediction

The winner prediction pipeline uses a scikit-learn classification workflow. Its documented feature groups include:

- Driver history, such as wins, podium rate, average finish, and prior points.
- Team performance, such as team points per race and win rate.
- Track characteristics, including track type, difficulty, overtaking score, and lap count.
- Grid position and qualifying-related information.
- Weather and tyre-degradation-related features.

The preprocessing pipeline includes missing-value imputation, numeric scaling, and categorical encoding. The selected classifier produces driver-level probability estimates, which are normalised across the race grid.

### Lap-time model

The lap dynamics model is a PyTorch LSTM trained on sliding windows of lap-level features. Its outputs are used as estimates for:

- Next-lap time.
- Pit-stop probability.
- Overtaking probability.
- Tyre-degradation impact.

The simulation engine combines model signals with race logic. The resulting replay is a model-driven scenario unless it is explicitly operating in historical mode.

## Analytics Outputs

The Python analytics workflow can generate visual outputs such as:

- Lap-time comparison.
- Lap-time progression.
- Driver position evolution.
- Position versus lap.
- Tyre degradation.
- Winner probability.

Generated plots and animations are stored under `artifacts/plots/` when analytics export is enabled.

## Validation and Interpretation

GridLogic separates **historical replay** from **prediction/simulation** to avoid presenting a simulated result as an official race result.

The deployed historical replay workflow has been tested with the 2026 Austrian Grand Prix precomputed dataset. The production API returned 22 drivers, 22 standings entries, 654 lap events, and 22 winner-probability entries; the replay interface loaded 71 laps and reached its final classification.

The displayed timing gaps in the precomputed replay are calculated from the available lap-time data. They should not be described as independently verified official FIA elapsed-time gaps.

No single prediction result establishes model accuracy. Before reporting performance, evaluate on held-out races or seasons and report suitable metrics, such as classification accuracy, log loss, Brier score, and lap-time MAE/RMSE. Avoid random row-level splits that could leak information across laps from the same race.

## Limitations

- FastF1 requires network access for sessions that are not already cached.
- Availability and completeness of timing, telemetry, and weather fields vary by session.
- Precomputed fallback coverage is limited to the datasets included in the repository.
- Future race outcomes are affected by incidents, reliability, penalties, weather, strategy, and other factors that cannot be known with certainty.
- Model probabilities are estimates and should not be interpreted as guarantees.
- Arcade replay requires a compatible desktop graphics environment.

## Future Improvements

- Expand verified precomputed coverage across more circuits and seasons.
- Add race-level backtesting and publish reproducible evaluation metrics.
- Add model explainability for driver-level winner probabilities.
- Improve API monitoring, automated tests, and deployment checks.
- Extend analytics with team comparisons, stint strategy analysis, and driver consistency metrics.

## Author

**Krish Sharma**

- GitHub: [@32krish](https://github.com/32krish)
- Project: [GridLogic – F1 Winner Prediction & Race Replay](https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay)
- Live application: [Open GridLogic](https://f1-winner-prediction-and-race-repla.vercel.app/)

---

<div align="center">

**Built with Python, data, machine learning, and a passion for Formula 1.**

If you find this project interesting, consider giving the repository a ⭐.

</div>
