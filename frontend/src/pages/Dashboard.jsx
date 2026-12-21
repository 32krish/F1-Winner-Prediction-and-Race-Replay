import { useEffect, useState } from "react";
import { predictWinner } from "../services/api";
import DriverTable from "../components/DriverTable";

function Dashboard() {
  const [season, setSeason] = useState(() => {
    return localStorage.getItem("f1_selected_season") || "2026";
  });

  const [track, setTrack] = useState(() => {
    return (
      localStorage.getItem("f1_selected_track") ||
      "Austrian Grand Prix"
    );
  });

  const [syntheticOnly, setSyntheticOnly] = useState(() => {
    return localStorage.getItem("f1_synthetic_only") === "true";
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(() => {
    const savedResult = localStorage.getItem("f1_prediction_result");

    if (!savedResult) {
      return null;
    }

    try {
      return JSON.parse(savedResult);
    } catch {
      localStorage.removeItem("f1_prediction_result");
      return null;
    }
  });
  const [error, setError] = useState("");

  useEffect(() => {
    localStorage.setItem("f1_selected_season", season);
    localStorage.setItem("f1_selected_track", track);
    localStorage.setItem("f1_synthetic_only", syntheticOnly);
  }, [season, track, syntheticOnly]);

  const handlePredict = async () => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await predictWinner({
        season,
        track,
        syntheticOnly,
        seed: 42,
      });

      setResult(data);
      localStorage.setItem(
        "f1_prediction_result",
        JSON.stringify(data)
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="dashboard">
      {/* HEADER */}
      <header className="dashboard-header">
        <div className="brand">
          <span className="brand-icon">🏎️</span>
          <div>
            <h1>F1 Prediction</h1>
            <p>Winner Prediction & Race Analytics</p>
          </div>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          API Connected
        </div>
      </header>

      {/* MAIN CONTENT */}
      <main className="dashboard-content">
        {/* LEFT CONTROL PANEL */}
        <section className="control-panel">
          <div className="section-title">
            <span>🏁</span>
            <div>
              <h2>Race Configuration</h2>
              <p>Select the race to predict</p>
            </div>
          </div>

          <div className="form-group">
            <label>Season</label>
            <input
              type="number"
              min="2018"
              max="2100"
              value={season}
              onChange={(e) => setSeason(e.target.value)}
            />
          </div>

          <div className="form-group">
            <label>Track</label>
            <input
              type="text"
              value={track}
              onChange={(e) => setTrack(e.target.value)}
              placeholder="Enter Grand Prix"
            />
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={syntheticOnly}
              onChange={(e) => setSyntheticOnly(e.target.checked)}
            />
            <span>Use synthetic data</span>
          </label>

          <button
            className="predict-button"
            onClick={handlePredict}
            disabled={loading}
          >
            {loading ? (
              <>
                <span className="spinner"></span>
                Predicting...
              </>
            ) : (
              <>
                Predict Winner
                <span>→</span>
              </>
            )}
          </button>

          <div className="data-source">
            <span>●</span>
            {syntheticOnly
              ? "Synthetic data mode"
              : "FastF1 historical data"}
          </div>
        </section>

        {/* RIGHT PREDICTION AREA */}
        <section className="prediction-area">
          {/* EMPTY STATE */}
          {!result && !loading && !error && (
            <div className="empty-state">
              <div className="empty-icon">🏆</div>
              <h2>Ready to Predict</h2>
              <p>
                Select a season and Grand Prix, then run the
                prediction model.
              </p>
            </div>
          )}

          {/* LOADING STATE */}
          {loading && (
            <div className="empty-state">
              <div className="large-spinner"></div>
              <h2>Analyzing Race Data</h2>
              <p>
                Loading historical data and calculating
                driver probabilities...
              </p>
            </div>
          )}

          {/* ERROR STATE */}
          {error && (
            <div className="error-card">
              <div className="error-icon">⚠️</div>
              <h2>Prediction Failed</h2>
              <p>{error}</p>
            </div>
          )}

          {/* PREDICTION RESULT */}
          {result && !loading && (
            <>
              {/* WINNER CARD */}
              <div className="winner-card">
                <div className="winner-header">
                  <div>
                    <span className="eyebrow">
                      PREDICTED WINNER
                    </span>

                    <h2>
                      {result.prediction.predicted_winner}
                    </h2>

                    <p>
                      {result.prediction.team}
                    </p>
                  </div>

                  <div className="trophy">
                    🏆
                  </div>
                </div>

                <div className="winner-stats">
                  <div className="winner-stat">
                    <span>
                      Win Probability
                    </span>

                    <strong>
                      {result.prediction.win_probability_percent}%
                    </strong>
                  </div>

                  <div className="winner-stat">
                    <span>
                      Grid Position
                    </span>

                    <strong>
                      P{result.prediction.grid_position}
                    </strong>
                  </div>

                  <div className="winner-stat">
                    <span>
                      Season
                    </span>

                    <strong>
                      {result.race.season}
                    </strong>
                  </div>
                </div>
              </div>

              {/* PREDICTION VS ACTUAL */}
              {result.prediction_vs_actual && (
                <div className="prediction-actual-card">
                  <div className="prediction-actual-header">
                    <span className="eyebrow">
                      PREDICTION VS ACTUAL
                    </span>

                    <strong>
                      {result.prediction_vs_actual.correct
                        ? "✓ CORRECT PREDICTION"
                        : "✕ INCORRECT PREDICTION"}
                    </strong>
                  </div>

                  <div className="prediction-actual-grid">
                    <div>
                      <span>
                        Predicted Winner
                      </span>

                      <strong>
                        {result.prediction_vs_actual.predicted_winner}
                      </strong>

                      <small>
                        {result.prediction_vs_actual.predicted_team}
                      </small>
                    </div>

                    <div>
                      <span>
                        Actual Winner
                      </span>

                      <strong>
                        {result.prediction_vs_actual.actual_winner}
                      </strong>

                      <small>
                        {result.prediction_vs_actual.actual_team}
                      </small>
                    </div>
                  </div>
                </div>
              )}

              {/* DRIVER TABLE + CHART */}
              <DriverTable
                drivers={result.drivers}
              />
            </>
          )}
        </section>
      </main>
    </div>
  );
}

export default Dashboard;