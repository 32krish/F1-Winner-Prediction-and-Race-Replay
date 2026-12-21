# 🏎️ F1 Winner Prediction & Race Replay System

<div align="center">

### Predict. Simulate. Replay.

**An End-to-End Formula 1 Analytics, Machine Learning & Race Simulation Platform**

Combining historical F1 data, machine learning, lap-by-lap simulation, and interactive race visualization.

<br/>

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey?style=for-the-badge)

[Project Overview](#-project-overview) ·
[Features](#-key-features) ·
[Architecture](#-system-architecture) ·
[Analytics](#-race-analytics) ·
[Installation](#-installation--setup)

</div>

---

## 📌 Project Overview

Formula 1 is a sport where race outcomes depend on multiple interacting factors, including driver performance, constructor strength, qualifying position, tire degradation, pit-stop strategy, weather, and unpredictable race events.

This project explores these factors through an integrated **Formula 1 Winner Prediction & Race Replay System**.

It combines machine learning, deep learning, historical race data, stochastic simulation, and interactive visualization to analyze races and explore possible outcomes.

### Two Primary Workflows

<table>
<tr>
<td width="50%">

### 🏁 01. Official Historical Analysis

- Retrieves completed race data using FastF1.
- Uses official race classifications and lap records.
- Displays historical race standings.
- Supports telemetry-driven historical replay.
- Handles finished, lapped, and retired drivers.

</td>
<td width="50%">

### 🧠 02. Prediction & Simulation

- Estimates race-winner probabilities.
- Analyzes driver and constructor performance.
- Simulates races lap by lap.
- Models tire degradation and pit strategies.
- Explores different race scenarios.

</td>
</tr>
</table>

> **Important:** Historical race results come from official FastF1 classification data when available. Simulated results represent hypothetical scenarios, not official race outcomes.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Winner Prediction | Machine learning-based race-winner probability estimation. |
| 📈 Lap Dynamics | LSTM-based lap-time and race-event-related predictions. |
| 🏁 Historical Analysis | Official Formula 1 race classifications through FastF1. |
| 🏎️ Race Simulation | Lap-by-lap race simulation with stochastic variation. |
| 🛞 Tire Strategy | Tire wear, degradation and pit-stop behavior. |
| 🌦️ Race Conditions | Weather variation and safety-car scenarios. |
| 📊 Analytics | Race performance charts and probability visualizations. |
| 🌐 Web Dashboard | React-based application connected through FastAPI. |
| 🎮 Race Replay | Browser Canvas and Python Arcade visualization workflows. |

---

## 🏗️ System Architecture

The project follows a modular architecture that separates data collection, preprocessing, modeling, simulation, backend services, and visualization.

```mermaid
flowchart TD
    A["🏁 Formula 1 Data"] --> B["FastF1 Data Collection"]
    B --> C["Data Preprocessing"]
    C --> D["Feature Engineering"]

    D --> E["Winner Prediction Model"]
    D --> F["LSTM Lap Dynamics Model"]

    E --> G["Race Simulation Engine"]
    F --> G

    G --> H["Race Results & Analytics"]

    H --> I["FastAPI Backend"]
    I --> J["React + Vite Frontend"]

    J --> K["Interactive Dashboard"]
    J --> L["Browser Race Replay"]

    H --> M["Python Arcade Visualization"]
```

### Technology Stack

| Layer | Technologies |
|---|---|
| Data Collection | FastF1 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, LSTM |
| Simulation | Python, NumPy |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite, JavaScript |
| Visualization | Matplotlib, Arcade, HTML Canvas |
| Model Persistence | Joblib, PyTorch |
| Version Control | Git, GitHub |

---

## 🤖 Machine Learning Models

### 1. Race Winner Prediction

A scikit-learn classification pipeline estimates the probability of each driver winning a race.

**Feature groups:**

- Driver historical performance
- Constructor performance
- Starting grid position
- Track characteristics
- Weather conditions
- Tire degradation-related features

**Modeling pipeline:**

- Missing-value imputation
- Numerical feature standardization
- Categorical feature encoding
- Random Forest / Gradient Boosting classification
- Race-level winner probability estimation

### 2. Lap Dynamics Prediction

A PyTorch LSTM model analyzes sequential lap-level features.

**Prediction targets include:**

- Next lap time
- Pit-stop probability
- Overtaking probability
- Tire degradation impact

The race simulator combines model predictions with race-behavior logic to generate simulated lap-by-lap scenarios.

---

## 🏎️ Race Simulation Engine

The simulation engine explores how different race conditions influence race progression.

| Simulation Component | Purpose |
|---|---|
| Tire Degradation | Models tire wear over race distance. |
| Pit Strategy | Simulates pit-stop decisions and pit loss. |
| Overtaking | Models DRS-style overtaking probability. |
| Weather | Introduces weather variation into scenarios. |
| Safety Car | Simulates safety-car phases. |
| Race Events | Tracks important events during simulation. |
| Final Standings | Produces simulated race classifications. |

The simulator uses stochastic variation to explore different possible race outcomes.

---

## 📊 Race Analytics

The system generates visual analytics to examine race performance, lap progression, driver positions, tire behavior, and winner probabilities.

### Lap Time Comparison

![Lap Time Comparison](artifacts/plots/lap_time_comparison.png)

### Lap Time Progression

![Lap Time Progression](artifacts/plots/lap_time_progression.gif)

### Position Evolution

![Position Evolution](artifacts/plots/position_evolution.gif)

### Position vs Lap

![Position vs Lap](artifacts/plots/position_vs_lap.png)

### Tire Degradation

![Tire Degradation](artifacts/plots/tire_degradation.png)

### Winner Probability

![Winner Probability](artifacts/plots/winner_probability.png)

---

## 🎮 Race Visualization

The project contains two visualization workflows.

### Browser-Based Visualization

The React frontend provides:

- Interactive dashboard
- Driver information components
- Race analytics pages
- Canvas-based race replay

### Python Arcade Visualization

The desktop visualization includes:

- Telemetry-driven track geometry
- Moving cars with team colors
- Live leaderboard
- Lap counter and event feed
- Minimap and replay controls

The track-building workflow uses real FastF1 positional telemetry rather than manually drawn generic circuits.

---

## 📁 Project Structure

```text
F1-Winner-Prediction-and-Race-Replay/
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
│   └── src/
│       ├── components/
│       ├── pages/
│       └── services/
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
│   ├── arcade_replay_v2.py
│   ├── arcade_replay_v3.py
│   ├── track_loader.py
│   ├── track_builder.py
│   └── professional_replay.py
│
├── main.py
├── requirements.txt
├── requirements-deploy.txt
├── README.md
└── RESUME_PROJECT_SUMMARY.md
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11+
- Node.js and npm
- Git
- Internet connection for uncached FastF1 sessions

### 1. Clone the Repository

```bash
git clone https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay.git

cd F1-Winner-Prediction-and-Race-Replay
```

### 2. Configure Python Environment

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Start the FastAPI Backend

From the project root:

```powershell
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the React Frontend

Open another terminal:

```powershell
cd frontend

npm install

npm run dev
```

Frontend:

`http://localhost:5173`

Keep both services running to use the local web application.

---

## 🏁 Running the Prediction System

### Official Historical Race Results

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1 --no-visual
```

### Historical Race Replay

```powershell
python main.py --season 2026 --track "Australian Grand Prix" --historical-only --strict-fastf1
```

### Winner Prediction & Race Simulation

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --strict-fastf1 --deterministic-grid --eval-mode --seed 42 --no-visual
```

### Offline Demonstration

```powershell
python main.py --season 2026 --track "Bahrain Grand Prix" --synthetic-only --deterministic-grid --eval-mode --seed 42 --no-visual
```

---

## 🔌 API Reference

The FastAPI backend exposes endpoints for prediction, health monitoring, analytics, and replay operations.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/api/health` | Backend health status |
| GET | `/api/analytics` | Race analytics |
| POST | `/api/predict` | Winner prediction |
| POST | `/api/replay/start` | Start replay workflow |
| POST | `/api/replay/data` | Retrieve replay data |
| POST | `/api/replay/stop` | Stop replay workflow |

Explore and test endpoints using the interactive Swagger documentation at `/docs`.

---

## ⚠️ Accuracy & Limitations

- Historical results depend on official FastF1 data availability.
- Future race predictions are probability estimates, not guaranteed outcomes.
- Race simulation results are hypothetical.
- Real race outcomes can change due to incidents, mechanical failures, penalties, weather, and strategy decisions.
- FastF1 requires internet access for uncached sessions.
- Arcade visualization requires a compatible desktop graphics environment.

---

## 🚀 Future Improvements

- Expand historical race feature engineering.
- Improve winner prediction evaluation.
- Enhance tire and pit-stop strategy modeling.
- Add more interactive telemetry analytics.
- Improve browser-based race replay.
- Deploy the web application for public access.

---

## 👨‍💻 Author

<div align="center">

### Krish Sharma

B.Tech – Computer Science & Engineering  
Specialization: Big Data Analytics

[![GitHub](https://img.shields.io/badge/GitHub-32krish-181717?style=for-the-badge&logo=github)](https://github.com/32krish)

[View Repository](https://github.com/32krish/F1-Winner-Prediction-and-Race-Replay)

</div>

---

<div align="center">

**Built with Python, Machine Learning & a passion for Formula 1.** 🏎️

*Thank you for visiting this project!*

</div>
