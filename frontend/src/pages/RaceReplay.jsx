import { useState, useRef, useEffect } from "react";
import RaceCanvas from "../components/RaceCanvas";
import { API_BASE_URL } from "../services/api";

import { Flag, Settings2, Play, LoaderCircle, Square } from "lucide-react";
function RaceReplay() {
  const replayStartTimeRef = useRef(null);

  useEffect(() => {
    const savedData = sessionStorage.getItem("f1_replay_data");
    const savedStartTime = sessionStorage.getItem("f1_replay_start_time");

    if (savedData && savedStartTime) {
      try {
        const restoredData = JSON.parse(savedData);

        setReplayData(restoredData);
        replayStartTimeRef.current = Number(savedStartTime);
        setReplayStatus("RUNNING");

        setMessage(
          `Replay restored successfully. ${restoredData.race.total_laps} laps ready.`
        );
      } catch (error) {
        console.error("Failed to restore replay:", error);
      }
    }
  }, []);
    
  const [season, setSeason] = useState(2026);
  const [track, setTrack] = useState("Austrian Grand Prix");
  const [replayMode, setReplayMode] = useState("simulation");
  const [replayData, setReplayData] = useState(null);

  const [replayStatus, setReplayStatus] = useState("READY");
  const [message, setMessage] = useState("");
  const [isStarting, setIsStarting] = useState(false);
  const [isStopping, setIsStopping] = useState(false);

  const handleStartReplay = async () => {
    setIsStarting(true);

    replayStartTimeRef.current = Date.now();
    setReplayStatus("STARTING");
    setMessage("");

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/replay/data`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            season: Number(season),
            track: track,
            mode: replayMode,
            seed: 42,
          }),
        }
      );

      const data = await response.json();
      setReplayData(data);

      sessionStorage.setItem("f1_replay_data", JSON.stringify(data));
      sessionStorage.setItem(
        "f1_replay_start_time",
        String(replayStartTimeRef.current)
      );

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to start race replay."
        );
      }

      setReplayStatus("RUNNING");

      setMessage(
        `Replay data loaded successfully. ${data.race.total_laps} laps ready.`
      );
    } catch (error) {
      console.error("Replay error:", error);

      setReplayStatus("ERROR");

      setMessage(
        error.message ||
          "Unable to connect to the F1 replay server."
      );
    } finally {
      setIsStarting(false);
    }
  };

  const handleStopReplay = async () => {
    setIsStopping(true);
    setMessage("");

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/replay/stop`,
        {
          method: "POST",
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to stop race replay."
        );
      }

      setReplayStatus("READY");
      sessionStorage.removeItem("f1_replay_data");
      sessionStorage.removeItem("f1_replay_start_time");

      replayStartTimeRef.current = null;
      setReplayData(null);

      setMessage(
        data.message || "Replay stopped successfully."
      );
    } catch (error) {
      console.error("Stop replay error:", error);

      setReplayStatus("ERROR");

      setMessage(
        error.message ||
          "Unable to stop the F1 replay server."
      );
    } finally {
      setIsStopping(false);
    }
  };

  const getModeText = () => {
    if (replayMode === "simulation") {
      return "Simulation replay";
    }

    if (replayMode === "historical") {
      return "Historical race replay";
    }

    return "Telemetry-driven replay";
  };

  return (
    <div className="replay-page">

      {/* =====================================================
          PAGE HEADER
          ===================================================== */}

      <header className="page-header">

        <div className="page-title">

          <span className="page-icon">
            <Flag size={22} aria-hidden="true" />
          </span>

          <div>
            <h1>Race Replay</h1>

            <p>
              Interactive F1 race simulation and telemetry replay
            </p>
          </div>

        </div>

        <div className="replay-status">

          <span
            className={`status-dot ${
              replayStatus === "ERROR"
                ? "status-error"
                : replayStatus === "RUNNING"
                ? "status-running"
                : ""
            }`}
          ></span>

          {replayStatus === "STARTING"
            ? "Starting Replay..."
            : replayStatus === "RUNNING"
            ? "Replay Running"
            : replayStatus === "ERROR"
            ? "Replay Error"
            : "Replay Engine Ready"}

        </div>

      </header>


      {/* =====================================================
          MAIN CONTENT
          ===================================================== */}

      <main className="replay-content">


        {/* =====================================================
            REPLAY CONFIGURATION
            ===================================================== */}

        <section className="replay-config-card">

          <div className="section-title">

            <span><Settings2 size={20} aria-hidden="true" /></span>

            <div>
              <h2>Replay Configuration</h2>

              <p>
                Select the race and replay mode
              </p>
            </div>

          </div>


          <div className="replay-form">


            {/* SEASON */}

            <div className="form-group">

              <label>
                Season
              </label>

              <input
                type="number"
                min="2018"
                max="2100"
                value={season}
                onChange={(e) =>
                  setSeason(e.target.value)
                }
              />

            </div>


            {/* TRACK */}

            <div className="form-group">

              <label>
                Track
              </label>

              <input
                type="text"
                value={track}
                onChange={(e) =>
                  setTrack(e.target.value)
                }
                placeholder="Enter Grand Prix"
              />

            </div>


            {/* REPLAY MODE */}

            <div className="form-group">

              <label>
                Replay Mode
              </label>

              <select
                value={replayMode}
                onChange={(e) =>
                  setReplayMode(e.target.value)
                }
              >

                <option value="simulation">
                  Simulation Replay
                </option>

                <option value="historical">
                  Historical Replay
                </option>

                <option value="telemetry">
                  Telemetry Replay
                </option>

              </select>

            </div>


            {/* START / STOP BUTTONS */}

            <button
              className="predict-button replay-button"
              onClick={handleStartReplay}
              disabled={
                isStarting ||
                replayStatus === "RUNNING"
              }
            >

              {isStarting
                ? "Starting..."
                : "Start Replay"}

              <span className="button-icon">
                {isStarting ? (
                  <LoaderCircle size={16} className="animate-spin" />
                ) : (
                  <Play size={16} />
                )}
              </span>

            </button>


            {replayStatus === "RUNNING" && (

              <button
                className="predict-button replay-button"
                onClick={handleStopReplay}
                disabled={isStopping}
              >

                {isStopping
                  ? "Stopping..."
                  : "Stop Replay"}

                <span className="button-icon">
                  {isStopping ? (
                    <LoaderCircle size={16} className="animate-spin" />
                  ) : (
                    <Square size={14} />
                  )}
                </span>

              </button>

            )}

          </div>


          {/* API MESSAGE */}

          {message && (

            <div
              className={`replay-message ${
                replayStatus === "ERROR"
                  ? "replay-message-error"
                  : "replay-message-success"
              }`}
            >
              {message}
            </div>

          )}

        </section>


        {/* =====================================================
            REPLAY VIEWER
            ===================================================== */}

        <section className="replay-viewer">


          {/* VIEWER HEADER */}

          <div className="replay-viewer-header">

            <div>

              <span className="eyebrow">
                RACE REPLAY
              </span>

              <h2>
                {season} {track}
              </h2>

              <p>
                {getModeText()}
              </p>

            </div>


            <div className="replay-live">

              <span
                className={`status-dot ${
                  replayStatus === "ERROR"
                    ? "status-error"
                    : replayStatus === "RUNNING"
                    ? "status-running"
                    : ""
                }`}
              ></span>

              {replayStatus}

            </div>

          </div>


          {/* =================================================
              REACT CANVAS REPLAY
              ================================================= */}

          <div className="replay-stage">

            {replayData && (
              <RaceCanvas
                replayData={replayData}
                replayStartTime={replayStartTimeRef.current}
              />
            )}

          </div>


          {/* =================================================
              RUNNING MESSAGE
              ================================================= */}

          {replayStatus === "RUNNING" && (

            <div className="replay-running">

              <span className="status-dot status-running"></span>

              Replay engine is running.

            </div>

          )}

        </section>

      </main>

    </div>
  );
}

export default RaceReplay;
