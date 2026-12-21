# F1 Winner Prediction & Race Replay System

An end-to-end Formula 1 analytics and prediction platform combining machine learning, historical race data, lap-by-lap race simulation, and interactive race visualization.

The system integrates **FastF1, Python, scikit-learn, PyTorch, FastAPI, React, and Vite** to analyze Formula 1 performance, estimate race-winner probabilities, simulate race scenarios, and replay race progress.

## Project Overview

The project supports two primary workflows:

### 1. Official Historical Race Analysis
- Retrieves completed Formula 1 race data using FastF1.
- Uses official race classifications and lap records.
- Displays historical race standings, including finished, lapped, and retired drivers.
- Supports telemetry-driven historical race replay.

### 2. Winner Prediction & Race Simulation
- Estimates race-winner probabilities using a machine learning model.
- Analyzes driver, constructor, track, grid, and performance-related features.
- Simulates races lap by lap.
- Models tire degradation, pit strategies, overtaking, weather variation, and safety-car scenarios.
- Generates simulated race standings and analytics.

## Key Features

- **Machine Learning Winner Prediction:** Race-level winner probability estimation using scikit-learn.
- **Lap Dynamics Modeling:** PyTorch LSTM model for lap-time and race-event-related predictions.
- **Historical F1 Data:** Integration with FastF1 for official race classifications and telemetry.
- **Race Simulation Engine:** Stochastic race simulation with tire wear, pit stops, overtaking, weather, and safety-car logic.
- **Interactive Web Dashboard:** React-based frontend for accessing project functionality.
- **Browser-Based Race Replay:** Canvas-based visualization of race progress and driver positions.
- **FastAPI Backend:** REST API connecting the frontend with prediction, analytics, and replay functionality.
- **Race Analytics:** Visual reports covering lap times, tire degradation, positions, and winner probabilities.
- **Desktop Visualization:** Existing Python Arcade-based race visualization.

## System Architecture

```text
             Formula 1 Data
                   |
                FastF1
                   |
          Data Collection
                   |
           Data Preprocessing
                   |
          Machine Learning
             /       \
            /         \
   Winner Model    Lap-Time Model
            \         /
             \       /
           Race Simulator
                  |
          FastAPI Backend
                  |
          React + Vite UI
                  |
       Interactive Dashboard
                  |
          Browser Race Replay
```

The Python command-line application and desktop Arcade visualization are also available as separate execution workflows.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Data Collection | FastF1 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, LSTM |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Visualization | Matplotlib, Arcade, HTML Canvas |
| Model Storage | Joblib, PyTorch |
| Version Control | Git, GitHub |

## Project Structure

```text
f1_prediction_project/
│
├── api/
│   ├── server.py
│   └── replay_data.py
│
├── artifacts/
│   ├── winner_model.joblib
│   ├── lap_model.pt
│   └── plots/
│
├── data/
│   ├── collector.py
│   └── preprocessor.py
│
├── evaluation/
│   ├── test_fit_full.py
│   └── winner_walk_forward.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── services/
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   ├── winner_model.py
│   └── lap_time_model.py
│
├── simulation/
│   ├── entities.py
│   ├── race_simulator.py
│   └── real_race_builder.py
│
├── utils/
│   ├── analytics.py
│   ├── config.py
│   └── logger.py
│
├── visualization/
│   ├── arcade_replay.py
│   ├── arcade_replay_v3.py
│   ├── track_loader.py
│   └── track_builder_v2.py
│
├── main.py
├── requirements.txt
├── requirements-deploy.txt
├── README.md
└── RESUME_PROJECT_SUMMARY.md
```

## Installation and Setup

### Prerequisites

- Python 3.11 or later
- Node.js and npm
- Git
- Internet connection for retrieving uncached FastF1 data

### 1. Clone the Repository

```powershell
git clone https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay.git

cd F1-Winner-Prediction-and-Race-Replay
```

### 2. Set Up the Python Backend

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### 3. Start the FastAPI Backend

From the project root:

```powershell
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Set Up the React Frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

Keep both the backend and frontend running while using the local web application.

## Running the Python Prediction System

The command-line application supports historical analysis, prediction, and simulation independently of the web interface.

### Official Historical Race Results

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1 --no-visual
```

### Launch Historical Race Replay

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1
```

### Winner Prediction and Race Simulation

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --strict-fastf1 --deterministic-grid --eval-mode --seed 42 --no-visual
```

### Offline Demonstration

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --synthetic-only --deterministic-grid --eval-mode --seed 42 --no-visual
```

## Machine Learning Methodology

### Winner Prediction Model

The winner prediction pipeline uses a scikit-learn classification model to estimate the probability of each driver winning a race.

Feature groups include:

- Driver historical performance
- Constructor performance
- Starting grid position
- Track characteristics
- Weather conditions
- Tire degradation-related features

The preprocessing pipeline includes numerical imputation, categorical encoding, and numerical standardization.

Supported model algorithms include Random Forest and Gradient Boosting.

### Lap Dynamics Model

The lap dynamics model uses a PyTorch LSTM architecture trained on sequential lap-level feature windows.

Its prediction targets include:

- Next lap time
- Pit-stop probability
- Overtaking probability
- Tire degradation impact

The simulation engine combines model outputs with race-behavior logic to generate lap-by-lap scenarios.

## Race Simulation

The simulation engine models several aspects of Formula 1 racing:

- Tire wear and degradation
- Pit-stop strategy and pit loss
- DRS-style overtaking probability
- Weather variation
- Safety-car phases
- Race events and final standings

A stochastic simulation approach allows different race scenarios to be explored.

## Visualization and Analytics

The project contains multiple visualization components:

**Web interface**
- React-based dashboard.
- Browser-based Canvas race replay.
- Driver and race information components.
- Analytics pages.

**Python desktop interface**
- Arcade-based telemetry-driven track visualization.
- Moving race cars and team colors.
- Live leaderboard and lap counter.
- Event feed, minimap, and replay controls.

**Generated analytics**
- Lap-time comparison.
- Lap-time progression.
- Position evolution.
- Position versus lap.
- Tire degradation.
- Winner probability.

## API Endpoints

The FastAPI backend provides endpoints for health checks, predictions, analytics, and race replay.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/api/health` | Backend health check |
| GET | `/api/analytics` | Race analytics |
| POST | `/api/predict` | Winner prediction |
| POST | `/api/replay/start` | Start replay workflow |
| POST | `/api/replay/data` | Retrieve replay data |
| POST | `/api/replay/stop` | Stop replay workflow |

Interactive API documentation is available at `/docs`.

## Accuracy and Limitations

Historical race results are sourced from official FastF1 classification data when available.

Future race predictions are probabilistic estimates, not guaranteed outcomes. Formula 1 results can be affected by crashes, mechanical failures, penalties, weather, strategy decisions, and other unpredictable events.

The simulation represents possible race scenarios rather than official race results.

FastF1 requires internet access for uncached sessions. Desktop Arcade visualization requires a compatible graphics environment.

## Future Improvements

- Improve prediction performance through additional historical race features.
- Expand race strategy and pit-stop modeling.
- Enhance browser-based race replay and telemetry visualization.
- Improve model evaluation and validation.
- Deploy the web application for public access.

## Author

**Krish Sharma**

B.Tech – Computer Science and Engineering (Big Data Analytics)

GitHub: https://github.com/32krish

---

*Developed as a Formula 1 analytics, machine learning, and race simulation project.*
