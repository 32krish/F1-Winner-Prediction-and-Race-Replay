import { useEffect, useState } from "react";
import { API_BASE_URL } from "../services/api";

function Analytics() {
  const [analytics, setAnalytics] = useState(null);

  const [prediction, setPrediction] = useState(null);
  const [predictionLoading, setPredictionLoading] = useState(true);
  const [predictionError, setPredictionError] = useState("");

  const [selectedSeason, setSelectedSeason] = useState("2026");
  const [selectedTrack, setSelectedTrack] = useState("Austrian Grand Prix");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const loadAnalytics = async () => {
      try {
        setLoading(true);
        setPredictionLoading(true);
        setError("");
        setPredictionError("");

        // Read selected race from Dashboard
        const storedSeason =
          localStorage.getItem("f1_selected_season") || "2026";

        const storedTrack =
          localStorage.getItem("f1_selected_track") ||
          "Austrian Grand Prix";

        const storedSynthetic =
          localStorage.getItem("f1_synthetic_only") === "true";

        setSelectedSeason(storedSeason);
        setSelectedTrack(storedTrack);

        // Load analytics for the currently selected race
        const analyticsParams = new URLSearchParams({
          season: storedSeason,
          track: storedTrack,
        });

        const analyticsResponse = await fetch(
          `${API_BASE_URL}/api/analytics?${analyticsParams.toString()}`
        );

        if (!analyticsResponse.ok) {
          throw new Error("Failed to load analytics.");
        }

        const analyticsData = await analyticsResponse.json();
        setAnalytics(analyticsData.analytics);

        // Load current winner prediction
        const predictionResponse = await fetch(
          `${API_BASE_URL}/api/predict`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              season: Number(storedSeason),
              track: storedTrack,
              synthetic_only: storedSynthetic,
            }),
          }
        );

        if (!predictionResponse.ok) {
          throw new Error("Failed to load winner probabilities.");
        }

        const predictionData = await predictionResponse.json();

        setPrediction(predictionData);
        setPredictionLoading(false);
        setLoading(false);
      } catch (err) {
        setError(err.message);
        setPredictionError(err.message);
        setPredictionLoading(false);
        setLoading(false);
      }
    };

    loadAnalytics();
  }, []);

  if (loading) {
    return (
      <div className="page-placeholder">
        <h1>ðŸ“ˆ Analytics</h1>
        <p>Loading F1 analytics...</p>
      </div>
    );
  }

  if (error && !analytics) {
    return (
      <div className="page-placeholder">
        <h1>ðŸ“ˆ Analytics</h1>
        <p>âŒ {error}</p>
      </div>
    );
  }

  const getImageUrl = (key) => {
    const url = analytics?.[key]?.url;

    if (!url) {
      return null;
    }

    return `${API_BASE_URL}${url}?t=${Date.now()}`;
  };

  // Top 10 drivers for the winner probability chart
  const topDrivers = prediction?.drivers?.slice(0, 10) || [];

  return (
    <div className="analytics-page">

      {/* HEADER */}
      <div className="analytics-header">
        <h1>ðŸ“ˆ F1 Race Analytics</h1>

        <p>
          {selectedSeason} {selectedTrack} â€” lap-by-lap race performance,
          tire degradation, position changes, and winner probability analysis.
        </p>
      </div>

      <div className="analytics-grid">

        {/* LAP TIME COMPARISON */}
        {getImageUrl("lap_time_comparison") && (
          <div className="analytics-card">
            <h2>Lap Time Comparison</h2>

            <img
              src={getImageUrl("lap_time_comparison")}
              alt="Lap Time Comparison"
            />
          </div>
        )}

        {/* TIRE DEGRADATION */}
        {getImageUrl("tire_degradation") && (
          <div className="analytics-card">
            <h2>Tire Degradation</h2>

            <img
              src={getImageUrl("tire_degradation")}
              alt="Tire Degradation"
            />
          </div>
        )}

        {/* POSITION VS LAP */}
        {getImageUrl("position_vs_lap") && (
          <div className="analytics-card">
            <h2>Position Changes by Lap</h2>

            <img
              src={getImageUrl("position_vs_lap")}
              alt="Position Changes by Lap"
            />
          </div>
        )}

        {/* WINNER PROBABILITY GRAPH */}
        <div className="analytics-card">
          <h2>Predicted Winner Probability</h2>

          {predictionLoading && (
            <p>Loading current winner probabilities...</p>
          )}

          {predictionError && !predictionLoading && (
            <p>âŒ {predictionError}</p>
          )}

          {prediction && !predictionLoading && (
            <div
              style={{
                width: "100%",
                padding: "8px 4px 4px 4px",
                boxSizing: "border-box",
              }}
            >
              {/* GRAPH */}
              {topDrivers.map((driver, index) => {
                const probability =
                  Number(driver.win_probability) * 100;

                return (
                  <div
                    key={driver.driver}
                    style={{
                      display: "grid",
                      gridTemplateColumns:
                        "32px 42px minmax(0, 1fr) 58px",
                      alignItems: "center",
                      gap: "8px",
                      height: "31px",
                    }}
                  >
                    {/* RANK */}
                    <span
                      style={{
                        fontSize: "11px",
                        fontWeight: "700",
                        textAlign: "right",
                        opacity: 0.65,
                      }}
                    >
                      P{index + 1}
                    </span>

                    {/* DRIVER */}
                    <span
                      style={{
                        fontSize: "13px",
                        fontWeight: "700",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {driver.driver}
                    </span>

                    {/* BAR */}
                    <div
                      style={{
                        width: "100%",
                        height: "14px",
                        background: "rgba(255,255,255,0.08)",
                        borderRadius: "3px",
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.max(probability, 1)}%`,
                          height: "100%",
                          background:
                            index === 0
                              ? "#e10600"
                              : "rgba(225, 6, 0, 0.65)",
                          borderRadius: "3px",
                        }}
                      />
                    </div>

                    {/* PERCENTAGE */}
                    <span
                      style={{
                        fontSize: "12px",
                        fontWeight: "700",
                        textAlign: "right",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {probability.toFixed(2)}%
                    </span>
                  </div>
                );
              })}

              {/* GRAPH FOOTER */}
              <div
                style={{
                  marginTop: "8px",
                  paddingTop: "7px",
                  borderTop:
                    "1px solid rgba(255,255,255,0.08)",
                  fontSize: "11px",
                  opacity: 0.5,
                  textAlign: "right",
                }}
              >
                Top 10 predicted drivers
              </div>
            </div>
          )}
        </div>

        {/* POSITION ANIMATION */}
        {getImageUrl("position_animation") && (
          <div className="analytics-card">
            <h2>Position Evolution Animation</h2>

            <img
              src={getImageUrl("position_animation")}
              alt="Position Evolution Animation"
            />
          </div>
        )}

        {/* LAP TIME ANIMATION */}
        {getImageUrl("lap_time_animation") && (
          <div className="analytics-card">
            <h2>Lap Time Progression Animation</h2>

            <img
              src={getImageUrl("lap_time_animation")}
              alt="Lap Time Progression Animation"
            />
          </div>
        )}

      </div>
    </div>
  );
}

export default Analytics;
