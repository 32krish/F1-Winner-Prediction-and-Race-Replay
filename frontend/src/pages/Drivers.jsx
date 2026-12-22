import React, { useEffect, useState } from "react";
import { API_BASE_URL } from "../services/api";

import { Users, AlertTriangle, Flag, Trophy, ChartNoAxesCombined } from "lucide-react";
const driverNames = {
  VER: "Max Verstappen",
  NOR: "Lando Norris",
  LEC: "Charles Leclerc",
  HAM: "Lewis Hamilton",
  PIA: "Oscar Piastri",
  ALO: "Fernando Alonso",
  RUS: "George Russell",
  ANT: "Kimi Antonelli",
  SAI: "Carlos Sainz",
  GAS: "Pierre Gasly",
  ALB: "Alexander Albon",
  OCO: "Esteban Ocon",
  HUL: "Nico Hulkenberg",
  TSU: "Yuki Tsunoda",
  LAW: "Liam Lawson",
  LIN: "Arvid Lindblad",
  STR: "Lance Stroll",
  BEA: "Oliver Bearman",
  HAD: "Isack Hadjar",
  BOR: "Gabriel Bortoleto",
  COL: "Franco Colapinto",
  MSC: "Mick Schumacher",
  LAT: "Nicholas Latifi",
  MAG: "Kevin Magnussen",
  PER: "Sergio Perez",
  DEV: "Nyck de Vries",
  VET: "Sebastian Vettel",
};

function getPredictionTier(probability) {
  if (probability >= 15) {
    return "Elite Contender";
  }

  if (probability >= 7) {
    return "Strong Contender";
  }

  if (probability >= 2) {
    return "Competitive";
  }

  return "Long Shot";
}

function getFieldPercentile(rank, totalDrivers) {
  if (totalDrivers <= 1) {
    return 100;
  }

  return Math.max(
    0,
    Math.round(
      100 - ((rank - 1) / (totalDrivers - 1)) * 100
    )
  );
}

function getGridAdvantage(gridPosition) {
  if (gridPosition === 1) {
    return "Pole Position";
  }

  return `${gridPosition - 1} position${
    gridPosition - 1 === 1 ? "" : "s"
  } behind pole`;
}

function getRaceOutlook(rank, gridPosition) {
  const positionDifference = gridPosition - rank;

  if (positionDifference > 0) {
    return `Model expects a gain of approximately ${positionDifference} position${
      positionDifference === 1 ? "" : "s"
    } from the starting grid.`;
  }

  if (positionDifference < 0) {
    const positionsLost = Math.abs(positionDifference);

    return `Model places the driver approximately ${positionsLost} position${
      positionsLost === 1 ? "" : "s"
    } below the starting grid.`;
  }

  return "Model rank matches the driver's starting grid position.";
}

function Drivers({ active }) {
  const [drivers, setDrivers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedDriver, setSelectedDriver] = useState(null);
  const [predictionVsActual, setPredictionVsActual] = useState(null);

  useEffect(() => {
    if (!active) return;

    setLoading(true);
    setError("");
    setSelectedDriver(null);

    const savedResult = localStorage.getItem(
      "f1_prediction_result"
    );

    if (!savedResult) {
      setDrivers([]);
      setPredictionVsActual(null);
      setError(
        "No prediction available. Please predict a winner from the Dashboard first."
      );
      setLoading(false);
      return;
    }

    try {
      const data = JSON.parse(savedResult);

      if (!Array.isArray(data.drivers) || data.drivers.length === 0) {
        throw new Error("No driver prediction data found.");
      }

      setDrivers(data.drivers);
      setPredictionVsActual(
        data.prediction_vs_actual || null
      );
    } catch (err) {
      console.error("Drivers page loading error:", err);
      setDrivers([]);
      setPredictionVsActual(null);
      setError("Saved prediction data is invalid.");
    } finally {
      setLoading(false);
    }
  }, [active]);

  if (loading) {
    return (
      <div className="page-placeholder">
        <h1><Users size={25} aria-hidden="true" /> Drivers</h1>
        <p>Loading driver analytics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="page-placeholder">
        <h1><Users size={25} aria-hidden="true" /> Drivers</h1>
        <p><AlertTriangle size={16} aria-hidden="true" /> {error}</p>
      </div>
    );
  }

  return (
    <div className="drivers-page">

      {/* ================= PAGE HEADER ================= */}

      <section className="drivers-hero">

        <div>
          <span className="drivers-kicker">
            F1 DRIVER ANALYTICS
          </span>

          <h1>Driver Performance</h1>

          <p>
            Real model predictions, grid positions and win
            probabilities.
          </p>
        </div>

        <div className="drivers-live-status">
          <span></span>
          LIVE MODEL DATA
        </div>

      </section>

      {/* ================= SUMMARY ================= */}

      <div className="driver-summary-grid">

        <div className="driver-summary-card">
          <span><Flag size={22} aria-hidden="true" /></span>

          <div>
            <strong>{drivers.length}</strong>
            <small>Drivers</small>
          </div>
        </div>

        <div className="driver-summary-card">
          <span><Trophy size={22} aria-hidden="true" /></span>

          <div>
            <strong>
              {new Set(
                drivers.map((driver) => driver.team)
              ).size}
            </strong>

            <small>Teams</small>
          </div>
        </div>

        <div className="driver-summary-card">
          <span><ChartNoAxesCombined size={22} aria-hidden="true" /></span>

          <div>
            <strong>2026</strong>
            <small>Season</small>
          </div>
        </div>

        <div className="driver-summary-card">
          <span>⚡</span>

          <div>
            <strong>ML</strong>
            <small>Prediction Model</small>
          </div>
        </div>

      </div>

      {/* ================= DRIVER GRID ================= */}

      <section className="drivers-section">

        <div className="drivers-section-header">

          <div>
            <h2>Driver Grid</h2>

            <p>
              Current model predictions for the selected race.
            </p>
          </div>

          <div className="driver-filter">
            2026 • Austrian Grand Prix
          </div>

        </div>

        <div className="drivers-grid">

          {drivers.map((driver, index) => {

            const probability = Number(
              driver.win_probability_percent
            );

            const gridPosition = Number(
              driver.grid_position
            );

            const rank = index + 1;

            return (
              <React.Fragment key={driver.driver}>

                {/* ================= DRIVER CARD ================= */}

                <div className="driver-card">

                  <div className="driver-card-top">

                    <div className="driver-number">
                      {driver.driver}
                    </div>

                    <span className="driver-online"></span>

                  </div>

                  <div className="driver-info">

                    <h3>
                      {driverNames[driver.driver] ||
                        driver.driver}
                    </h3>

                    <p>
                      {driver.team}
                    </p>

                  </div>

                  <div className="driver-metrics">

                    <div>
                      <span>WIN PROB.</span>

                      <strong>
                        {probability.toFixed(2)}%
                      </strong>
                    </div>

                    <div>
                      <span>GRID</span>

                      <strong>
                        P{gridPosition}
                      </strong>
                    </div>

                    <div>
                      <span>RANK</span>

                      <strong>
                        #{rank}
                      </strong>
                    </div>

                  </div>

                  <button
                    type="button"
                    className="driver-view-button"
                    onClick={() => {
                      setSelectedDriver(
                        selectedDriver?.driver === driver.driver
                          ? null
                          : driver
                      );
                    }}
                  >
                    {selectedDriver?.driver === driver.driver
                      ? "Hide Analytics ↑"
                      : "View Analytics →"}
                  </button>

                </div>

                {/* ================= DRIVER ANALYTICS ================= */}

                {selectedDriver?.driver === driver.driver && (

                  <div className="driver-inline-analytics">

                    <div className="selected-driver-header">

                      <div>

                        <span className="drivers-kicker">
                          DRIVER ANALYTICS
                        </span>

                        <h2>
                          {driverNames[driver.driver] ||
                            driver.driver}
                        </h2>

                        <p>
                          {driver.team} • 2026 Austrian Grand Prix
                        </p>

                      </div>

                      <button
                        type="button"
                        className="close-driver-panel"
                        onClick={() => setSelectedDriver(null)}
                      >
                        ✕ Close
                      </button>

                    </div>

                    {/* ================= CORE METRICS ================= */}

                    <div className="selected-driver-metrics">

                      <div className="selected-metric">

                        <span>
                          WIN PROBABILITY
                        </span>

                        <strong>
                          {probability.toFixed(2)}%
                        </strong>

                        <div className="probability-bar">

                          <div
                            style={{
                              width: `${Math.min(
                                probability,
                                100
                              )}%`,
                            }}
                          ></div>

                        </div>

                      </div>

                      <div className="selected-metric">

                        <span>
                          GRID POSITION
                        </span>

                        <strong>
                          P{gridPosition}
                        </strong>

                      </div>

                      <div className="selected-metric">

                        <span>
                          MODEL RANK
                        </span>

                        <strong>
                          #{rank}
                        </strong>

                      </div>

                      <div className="selected-metric">

                        <span>
                          PREDICTION TIER
                        </span>

                        <strong>
                          {getPredictionTier(probability)}
                        </strong>

                      </div>

                    </div>

                    {/* ================= DRIVER INSIGHTS ================= */}

                    <div className="driver-insights-grid">

                      <div className="driver-insight-card">

                        <span>
                          GRID ADVANTAGE
                        </span>

                        <strong>
                          {getGridAdvantage(gridPosition)}
                        </strong>

                        <p>
                          Starting position relative to pole.
                        </p>

                      </div>

                      <div className="driver-insight-card">

                        <span>
                          FIELD PERCENTILE
                        </span>

                        <strong>
                          Top{" "}
                          {getFieldPercentile(
                            rank,
                            drivers.length
                          )}
                          %
                        </strong>

                        <p>
                          Relative model standing across the
                          full driver field.
                        </p>

                      </div>

                      <div className="driver-insight-card">

                        <span>
                          MODEL OUTLOOK
                        </span>

                        <strong>
                          {rank <= 3
                            ? "Podium Contender"
                            : rank <= 10
                            ? "Points Contender"
                            : "Outside Top 10"}
                        </strong>

                        <p>
                          Classification based on model ranking.
                        </p>

                      </div>

                      <div className="driver-insight-card">

                        <span>
                          GRID vs MODEL
                        </span>

                        <strong>
                          {gridPosition - rank > 0
                            ? `+${gridPosition - rank}`
                            : gridPosition - rank}
                        </strong>

                        <p>
                          Difference between starting grid and
                          model rank.
                        </p>

                      </div>

                    </div>

                    {/* ================= RACE OUTLOOK ================= */}

                    <div className="driver-outlook">

                      <div>

                        <span className="drivers-kicker">
                          MODEL INTERPRETATION
                        </span>

                        <h3>
                          Race Outlook
                        </h3>

                      </div>

                      <p>
                        {getRaceOutlook(
                          rank,
                          gridPosition
                        )}
                      </p>

                    </div>

                    {/* ================= PREDICTION VS ACTUAL ================= */}

                    {predictionVsActual && (
                      <div className="driver-race-result">

                        <div>

                          <span>
                            RACE RESULT CHECK
                          </span>

                          <strong>
                            {predictionVsActual.predicted_winner ===
                            driver.driver
                              ? "MODEL PREDICTED THIS DRIVER"
                              : "DRIVER WAS NOT MODEL WINNER"}
                          </strong>

                        </div>

                        <div>

                          <span>
                            ACTUAL WINNER
                          </span>

                          <strong>
                            {predictionVsActual.actual_winner}
                          </strong>

                        </div>

                      </div>
                    )}

                  </div>

                )}

              </React.Fragment>
            );
          })}

        </div>

      </section>

    </div>
  );
}

export default Drivers;
