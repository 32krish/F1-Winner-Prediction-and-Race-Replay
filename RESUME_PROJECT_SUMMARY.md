# Resume Project Summary

## Project Title

F1 Winner Prediction & Race Replay System

## One-Line Resume Version

Built a Python-based Formula 1 analytics platform using FastF1, scikit-learn, PyTorch, and Arcade to predict race winner probabilities, simulate lap-by-lap race dynamics, and replay official historical race leaderboards with real telemetry-driven visualization.

## Resume Bullets

- Developed an end-to-end F1 race analytics system in Python integrating FastF1 data collection, feature engineering, ML-based winner prediction, lap-by-lap simulation, and real-time Arcade visualization.
- Implemented official historical race replay mode using FastF1 classification and lap records to produce accurate previous-race leaderboards, including finished, lapped, retired, and did-not-start statuses.
- Engineered driver, team, track, tire, grid, weather, and performance-history features for a scikit-learn winner probability model using RandomForest/GradientBoosting pipelines.
- Built a PyTorch LSTM lap dynamics model to estimate lap time, pit stop probability, overtake probability, and tire degradation impact from sequential race windows.
- Designed a stochastic race simulator with tire wear, pit strategy, DRS-style overtaking, weather variation, safety car phases, lap records, and final standings generation.
- Created a real-time Arcade replay interface with telemetry-based track geometry, rotating car markers, team colors, live leaderboard, lap counter, event feed, and minimap controls.
- Added production-oriented CLI modes for strict FastF1 usage, deterministic evaluation, synthetic offline demos, official historical replay, and reproducible seeded simulations.

## Short Project Description

This project combines data science, simulation engineering, and game-style visualization for Formula 1 race analysis. It supports two workflows: official historical mode for accurate completed-race leaderboards from FastF1, and prediction/simulation mode for probabilistic winner prediction and lap-by-lap race scenarios. The architecture is modular across data collection, preprocessing, machine learning, race simulation, visualization, and analytics.

## Technologies

Python, FastF1, pandas, numpy, scikit-learn, PyTorch, Arcade, matplotlib, joblib

## Interview Talking Points

- Separated official historical data from probabilistic simulation to avoid presenting simulated results as real race outcomes.
- Built race-aware validation and deterministic evaluation flags to make model behavior easier to test and explain.
- Used FastF1 fastest-lap positional telemetry to render real circuit geometry instead of drawing placeholder tracks.
- Balanced realism and runtime by supporting strict real-data mode, cached FastF1 sessions, and synthetic fallback demos.
- Handled edge cases such as lapped cars, retired drivers, missing lap records, DNS entries, invalid timing values, and broken proxy settings.

## Honest Accuracy Statement

The system can produce accurate previous-race leaderboards when FastF1 has the official race data. Future race predictions are probabilistic and should be interpreted as model-based scenarios, not guaranteed outcomes.
