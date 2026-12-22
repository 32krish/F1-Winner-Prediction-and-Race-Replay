import React, { useEffect, useMemo, useRef, useState } from "react";

function RaceCanvas({ replayData, replayStartTime }) {
  const canvasRef = useRef(null);

  const animationFrameRef = useRef(null);
  const animationTimeRef = useRef(0);
  const lastFrameTimeRef = useRef(null);

  // --------------------------------------------------
  // REPLAY SPEED
  // --------------------------------------------------

  const playbackSpeedRef = useRef(14);
  const [liveReplayTime, setLiveReplayTime] = useState(0);
  const [liveOvertakeRecords, setLiveOvertakeRecords] = useState([]);
  const uiUpdateAccumulatorRef = useRef(0);
  const overtakeRecordsRef = useRef([]);

  // --------------------------------------------------
  // REPLAY STATE
  // --------------------------------------------------

  const previousRanksRef = useRef({});
  const overtakeFlashRef = useRef([]);
  const tyreEventRef = useRef(null);
  const tyreEventUntilRef = useRef(0);

  const currentRaceStateRef = useRef({
    lap: 1,
    progress: 0,
    finished: false,
    safetyCar: false,
  });

  // --------------------------------------------------
  // HELPERS
  // --------------------------------------------------

  const safeNumber = (value, fallback = 0) => {
    const number = Number(value);
    return Number.isFinite(number) ? number : fallback;
  };

  const formatGap = (gap) => {
    if (!Number.isFinite(gap) || gap <= 0.001) {
      return "LEADER";
    }

    if (gap < 10) {
      return `+${gap.toFixed(2)}s`;
    }

    return `+${gap.toFixed(1)}s`;
  };

  const normalizeCompound = (compound) => {
    const value = String(compound || "UNKNOWN").toUpperCase();

    if (value.includes("SOFT")) return "SOFT";
    if (value.includes("MEDIUM")) return "MEDIUM";
    if (value.includes("HARD")) return "HARD";
    if (value.includes("INTER")) return "INTER";
    if (value.includes("WET")) return "WET";

    return value;
  };

  const compoundColor = (compound) => {
    const value = normalizeCompound(compound);

    if (value === "SOFT") return "#e10600";
    if (value === "MEDIUM") return "#ffd400";
    if (value === "HARD") return "#ffffff";
    if (value === "INTER") return "#39d353";
    if (value === "WET") return "#168cff";

    return "#9aa4af";
  };

  const getSnapshotState = (driverData, raceTime) => {
    const laps = Array.isArray(driverData?.laps)
      ? driverData.laps
      : [];

    if (!laps.length) {
      return {
        lap: 1,
        fraction: 0,
        progressLaps: 0,
        position: 99,
        cumulativeTime: 0,
        lapTime: 0,
        tyre: "UNKNOWN",
        wear: 0,
        pit: false,
        safetyCar: false,
        speed: 0,
        snapshot: null,
        previousSnapshot: null,
      };
    }

    const first = laps[0];

    const firstTime = safeNumber(
      first?.cumulative_time_s,
      0
    );

    if (raceTime <= firstTime) {
      return {
        lap: 1,
        fraction: 0,
        progressLaps: 0,
        position: safeNumber(first?.position, 99),
        cumulativeTime: firstTime,
        lapTime: safeNumber(first?.lap_time_s),
        tyre: normalizeCompound(first?.tire_compound),
        wear: safeNumber(first?.tire_wear),
        pit: Boolean(first?.pit_stop),
        safetyCar: Boolean(first?.safety_car_active),
        speed: safeNumber(first?.speed_kmh),
        snapshot: first,
        previousSnapshot: first,
      };
    }

    const last = laps[laps.length - 1];

    const lastTime = safeNumber(
      last?.cumulative_time_s,
      firstTime
    );

    if (raceTime >= lastTime) {
      return {
        lap: safeNumber(last?.lap, laps.length),
        fraction: 1,
        progressLaps: safeNumber(last?.lap, laps.length),
        position: safeNumber(last?.position, 99),
        cumulativeTime: lastTime,
        lapTime: safeNumber(last?.lap_time_s),
        tyre: normalizeCompound(last?.tire_compound),
        wear: safeNumber(last?.tire_wear),
        pit: Boolean(last?.pit_stop),
        safetyCar: Boolean(last?.safety_car_active),
        speed: safeNumber(last?.speed_kmh),
        snapshot: last,
        previousSnapshot:
          laps.length > 1 ? laps[laps.length - 2] : last,
      };
    }

    for (let i = 0; i < laps.length - 1; i++) {
      const current = laps[i];
      const next = laps[i + 1];

      const currentTime = safeNumber(
        current?.cumulative_time_s
      );

      const nextTime = safeNumber(
        next?.cumulative_time_s
      );

      if (
        raceTime >= currentTime &&
        raceTime <= nextTime
      ) {
        const duration = Math.max(
          nextTime - currentTime,
          0.001
        );

        const fraction = Math.min(
          1,
          Math.max(
            0,
            (raceTime - currentTime) / duration
          )
        );

        const lapNumber = safeNumber(
          current?.lap,
          i + 1
        );

        return {
          lap: lapNumber,
          fraction,
          progressLaps:
            Math.max(0, lapNumber - 1) + fraction,
          position: safeNumber(
            current?.position,
            99
          ),
          cumulativeTime: raceTime,
          lapTime: safeNumber(
            current?.lap_time_s
          ),
          tyre: normalizeCompound(
            current?.tire_compound
          ),
          wear: safeNumber(
            current?.tire_wear
          ),
          pit: Boolean(current?.pit_stop),
          safetyCar:
            Boolean(current?.safety_car_active) ||
            Boolean(next?.safety_car_active),
          speed: safeNumber(
            current?.speed_kmh
          ),
          snapshot: current,
          previousSnapshot:
            i > 0 ? laps[i - 1] : current,
        };
      }
    }

    return {
      lap: safeNumber(last?.lap, laps.length),
      fraction: 1,
      progressLaps: safeNumber(
        last?.lap,
        laps.length
      ),
      position: safeNumber(last?.position, 99),
      cumulativeTime: lastTime,
      lapTime: safeNumber(last?.lap_time_s),
      tyre: normalizeCompound(last?.tire_compound),
      wear: safeNumber(last?.tire_wear),
      pit: Boolean(last?.pit_stop),
      safetyCar: Boolean(last?.safety_car_active),
      speed: safeNumber(last?.speed_kmh),
      snapshot: last,
      previousSnapshot:
        laps.length > 1 ? laps[laps.length - 2] : last,
    };
  };

  // --------------------------------------------------
  // EVENT TABLE DATA
  // --------------------------------------------------

  const pitStopRecords = useMemo(() => {
    const records = [];

    (replayData?.drivers || []).forEach((driver) => {
      const laps = Array.isArray(driver?.laps)
        ? driver.laps
        : [];

      laps.forEach((lap) => {
        if (!lap?.pit_stop) return;

        const eventTime = safeNumber(
          lap?.cumulative_time_s,
          0
        );

        // Only show pit stops that have actually happened
        // in the current replay position.
        if (eventTime > liveReplayTime + 0.01) {
          return;
        }

        records.push({
          id: `${driver?.driver || "DRV"}-${lap?.lap ?? records.length}`,
          driver: driver?.driver || "DRV",
          lap: Number(lap?.lap) || 0,
          time: eventTime,
          tyre: normalizeCompound(lap?.tire_compound),
        });
      });
    });

    return records
      .sort((a, b) => b.time - a.time)
      .slice(0, 5);
  }, [replayData, liveReplayTime]);

  const tyreChangeRecords = useMemo(() => {
    const records = [];

    (replayData?.drivers || []).forEach((driver) => {
      const laps = Array.isArray(driver?.laps)
        ? driver.laps
        : [];

      for (let i = 1; i < laps.length; i += 1) {
        const from = normalizeCompound(laps[i - 1]?.tire_compound);
        const to = normalizeCompound(laps[i]?.tire_compound);

        if (from === to || from === "UNKNOWN" || to === "UNKNOWN") {
          continue;
        }

        const eventTime = safeNumber(
          laps[i]?.cumulative_time_s,
          0
        );

        // Only show tyre changes that have actually happened
        // in the current replay position.
        if (eventTime > liveReplayTime + 0.01) {
          continue;
        }

        records.push({
          id: `${driver?.driver || "DRV"}-${laps[i]?.lap ?? i}-${to}`,
          driver: driver?.driver || "DRV",
          lap: Number(laps[i]?.lap) || i,
          from,
          to,
          time: eventTime,
        });
      }
    });

    return records
      .sort((a, b) => b.time - a.time)
      .slice(0, 5);
  }, [replayData, liveReplayTime]);

  const overtakeRecords = useMemo(() => {
    return liveOvertakeRecords
      .filter((record) => record.time <= liveReplayTime + 0.01)
      .sort((a, b) => b.time - a.time)
      .slice(0, 5);
  }, [liveOvertakeRecords, liveReplayTime]);

  // Live leaderboard data for the scrollable DOM panel.
  // It follows the same replay clock as the event tables.
  const liveLeaderboard = useMemo(() => {
    const drivers = replayData?.drivers || [];

    return drivers
      .map((driver) => ({
        ...driver,
        state: getSnapshotState(
          driver,
          liveReplayTime
        ),
      }))
      .sort((a, b) => {
        const progressDifference =
          b.state.progressLaps -
          a.state.progressLaps;

        if (Math.abs(progressDifference) > 0.0001) {
          return progressDifference;
        }

        return (
          a.state.position -
          b.state.position
        );
      });
  }, [replayData, liveReplayTime]);

  // --------------------------------------------------
  // MAIN EFFECT
  // --------------------------------------------------

  useEffect(() => {
    const canvas = canvasRef.current;

    if (!canvas) {
      return;
    }

    const ctx = canvas.getContext("2d");

    if (!ctx) {
      return;
    }

    const totalLaps = safeNumber(
      replayData?.race?.total_laps,
      0
    );

    const drivers = replayData?.drivers || [];

    if (!drivers.length || !totalLaps) {
      return;
    }

    // --------------------------------------------------
    // RESET
    // --------------------------------------------------

    animationTimeRef.current = 0;
    lastFrameTimeRef.current = null;
    playbackSpeedRef.current = 14;
    uiUpdateAccumulatorRef.current = 0;
    setLiveReplayTime(0);

    previousRanksRef.current = {};
    overtakeFlashRef.current = [];
    overtakeRecordsRef.current = [];
    setLiveOvertakeRecords([]);
    tyreEventRef.current = null;
    tyreEventUntilRef.current = 0;

    // --------------------------------------------------
    // SPEED CONTROL
    // --------------------------------------------------

    const handleSpeedKey = (event) => {
      if (
        event.key === "ArrowRight" ||
        event.code === "ArrowRight"
      ) {
        playbackSpeedRef.current = Math.min(
          50,
          playbackSpeedRef.current + 4
        );
      }

      if (
        event.key === "ArrowLeft" ||
        event.code === "ArrowLeft"
      ) {
        playbackSpeedRef.current = Math.max(
          14,
          playbackSpeedRef.current - 4
        );
      }

      // SPACE = pause / resume
      if (
        event.code === "Space" ||
        event.key === " "
      ) {
        event.preventDefault();

        if (
          playbackSpeedRef.current > 0
        ) {
          playbackSpeedRef.current = 0;
        } else {
          playbackSpeedRef.current = 14;
        }
      }

      // R = restart
      if (
        event.key === "r" ||
        event.key === "R"
      ) {
        animationTimeRef.current = 0;
        lastFrameTimeRef.current = null;
        playbackSpeedRef.current = 14;

        previousRanksRef.current = {};
        overtakeFlashRef.current = [];
        overtakeRecordsRef.current = [];
        setLiveOvertakeRecords([]);
        tyreEventRef.current = null;
        tyreEventUntilRef.current = 0;
      }
    };

    window.addEventListener(
      "keydown",
      handleSpeedKey
    );

    // --------------------------------------------------
    // DRAW TRACK
    // --------------------------------------------------

    const drawTrack = () => {
      const rect =
        canvas.getBoundingClientRect();

      const dpr =
        window.devicePixelRatio || 1;

      const width = rect.width;
      const height = rect.height;

      if (
        width <= 0 ||
        height <= 0
      ) {
        return;
      }

      canvas.width = Math.floor(
        width * dpr
      );

      canvas.height = Math.floor(
        height * dpr
      );

      ctx.setTransform(
        dpr,
        0,
        0,
        dpr,
        0,
        0
      );

      // --------------------------------------------------
      // BACKGROUND
      // --------------------------------------------------

      ctx.fillStyle = "#06090d";

      ctx.fillRect(
        0,
        0,
        width,
        height
      );

      // --------------------------------------------------
      // REAL FASTF1 TRACK
      // --------------------------------------------------

      const track =
        replayData?.track;

      if (
        !track?.centerline?.length
      ) {
        return;
      }

      const centerline =
        track.centerline;

      const innerBoundary =
        track.inner_boundary || [];

      const outerBoundary =
        track.outer_boundary || [];

      const racingLine =
        track.racing_line?.length
          ? track.racing_line
          : centerline;

      const curvature =
        track.curvature || [];

      // --------------------------------------------------
      // SCALE
      // --------------------------------------------------

      const scale = Math.min(
        (width - 80) / 900,
        (height - 100) / 700
      );

      const offsetX =
        (width - 900 * scale) / 2;

      const offsetY =
        (height - 700 * scale) / 2;

      // --------------------------------------------------
      // TRANSFORM
      // --------------------------------------------------

      const transformPoints =
        (points) => {
          if (
            !Array.isArray(points)
          ) {
            return [];
          }

          return points.map(
            ([x, y]) => [
              offsetX + x * scale,
              offsetY + y * scale,
            ]
          );
        };

      const transformed =
        transformPoints(
          centerline
        );

      const transformedInner =
        transformPoints(
          innerBoundary
        );

      const transformedOuter =
        transformPoints(
          outerBoundary
        );

      const transformedRacingLine =
        transformPoints(
          racingLine
        );

      if (
        transformed.length < 3
      ) {
        return;
      }

      // --------------------------------------------------
      // CLOSED PATH
      // --------------------------------------------------

      const createClosedPath =
        (points) => {
          if (
            !points ||
            points.length < 2
          ) {
            return false;
          }

          ctx.beginPath();

          points.forEach(
            ([x, y], index) => {
              if (index === 0) {
                ctx.moveTo(
                  x,
                  y
                );
              } else {
                ctx.lineTo(
                  x,
                  y
                );
              }
            }
          );

          ctx.closePath();

          return true;
        };

      // --------------------------------------------------
      // TRACK ASPHALT
      // --------------------------------------------------

      if (
        transformedOuter.length >= 3 &&
        transformedInner.length >= 3
      ) {
        createClosedPath(
          transformedOuter
        );

        ctx.fillStyle = "#2d3239";
        ctx.fill();

        createClosedPath(
          transformedInner
        );

        ctx.fillStyle = "#06090d";
        ctx.fill();
      } else {
        ctx.beginPath();

        transformed.forEach(
          ([x, y], index) => {
            if (index === 0) {
              ctx.moveTo(x, y);
            } else {
              ctx.lineTo(x, y);
            }
          }
        );

        ctx.closePath();

        ctx.strokeStyle = "#30343b";
        ctx.lineWidth = 82 * scale;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.stroke();
      }

      // --------------------------------------------------
      // TRACK OUTER SHADOW
      // --------------------------------------------------

      if (
        transformedOuter.length
      ) {
        createClosedPath(
          transformedOuter
        );

        ctx.strokeStyle =
          "#12161b";

        ctx.lineWidth =
          18 * scale;

        ctx.lineJoin = "round";
        ctx.lineCap = "round";

        ctx.stroke();
      }

      // --------------------------------------------------
      // KERBS
      // --------------------------------------------------

      const drawKerbStrips = () => {
        if (
          transformedOuter.length < 3 ||
          transformedInner.length < 3 ||
          curvature.length < 3
        ) {
          return;
        }

        const count = Math.min(
          transformed.length,
          transformedOuter.length,
          transformedInner.length,
          curvature.length
        );

        const threshold = 0.018;

        const stripeWidth =
          Math.max(
            5,
            9 * scale
          );

        const minimumSegment = 2;

        for (
          let i = 0;
          i < count;
          i++
        ) {
          const curve =
            Math.abs(
              Number(
                curvature[i]
              ) || 0
            );

          if (
            curve < threshold
          ) {
            continue;
          }

          const previous =
            (i - 2 + count) %
            count;

          const next =
            (i + 2) % count;

          const outerA =
            transformedOuter[
              previous
            ];

          const outerB =
            transformedOuter[i];

          const outerC =
            transformedOuter[next];

          const innerA =
            transformedInner[
              previous
            ];

          const innerB =
            transformedInner[i];

          const innerC =
            transformedInner[next];

          if (
            !outerA ||
            !outerB ||
            !outerC ||
            !innerA ||
            !innerB ||
            !innerC
          ) {
            continue;
          }

          const outerDx =
            outerC[0] -
            outerA[0];

          const outerDy =
            outerC[1] -
            outerA[1];

          const outerLength =
            Math.sqrt(
              outerDx * outerDx +
              outerDy * outerDy
            );

          const innerDx =
            innerC[0] -
            innerA[0];

          const innerDy =
            innerC[1] -
            innerA[1];

          const innerLength =
            Math.sqrt(
              innerDx * innerDx +
              innerDy * innerDy
            );

          if (
            outerLength < 0.001 ||
            innerLength < 0.001
          ) {
            continue;
          }

          const segmentSize =
            Math.max(
              minimumSegment,
              Math.min(
                4,
                Math.floor(
                  outerLength / 3
                )
              )
            );

          // OUTER KERB
          ctx.beginPath();

          ctx.moveTo(
            outerA[0],
            outerA[1]
          );

          ctx.lineTo(
            outerB[0],
            outerB[1]
          );

          ctx.lineTo(
            outerC[0],
            outerC[1]
          );

          const stripeNumber =
            Math.floor(
              i / segmentSize
            );

          ctx.strokeStyle =
            stripeNumber % 2 === 0
              ? "#e10600"
              : "#f4f4f4";

          ctx.lineWidth =
            stripeWidth;

          ctx.lineCap = "butt";
          ctx.lineJoin = "round";
          ctx.stroke();

          // INNER KERB
          ctx.beginPath();

          ctx.moveTo(
            innerA[0],
            innerA[1]
          );

          ctx.lineTo(
            innerB[0],
            innerB[1]
          );

          ctx.lineTo(
            innerC[0],
            innerC[1]
          );

          ctx.strokeStyle =
            stripeNumber % 2 === 0
              ? "#e10600"
              : "#f4f4f4";

          ctx.lineWidth =
            stripeWidth;

          ctx.lineCap = "butt";
          ctx.lineJoin = "round";
          ctx.stroke();
        }
      };

      drawKerbStrips();

      // --------------------------------------------------
      // OUTER WHITE EDGE
      // --------------------------------------------------

      if (
        transformedOuter.length
      ) {
        createClosedPath(
          transformedOuter
        );

        ctx.strokeStyle =
          "#eeeeee";

        ctx.lineWidth =
          Math.max(
            2.5,
            4 * scale
          );

        ctx.lineJoin = "round";
        ctx.lineCap = "round";

        ctx.stroke();
      }

      // --------------------------------------------------
      // INNER WHITE EDGE
      // --------------------------------------------------

      if (
        transformedInner.length
      ) {
        createClosedPath(
          transformedInner
        );

        ctx.strokeStyle =
          "#eeeeee";

        ctx.lineWidth =
          Math.max(
            2,
            3 * scale
          );

        ctx.lineJoin = "round";
        ctx.lineCap = "round";

        ctx.stroke();
      }

      // --------------------------------------------------
      // RACING LINE
      // --------------------------------------------------

      if (
        transformedRacingLine.length
      ) {
        ctx.beginPath();

        transformedRacingLine.forEach(
          ([x, y], index) => {
            if (index === 0) {
              ctx.moveTo(
                x,
                y
              );
            } else {
              const [
                previousX,
                previousY,
              ] =
                transformedRacingLine[
                  index - 1
                ];

              const middleX =
                (previousX + x) / 2;

              const middleY =
                (previousY + y) / 2;

              ctx.quadraticCurveTo(
                previousX,
                previousY,
                middleX,
                middleY
              );
            }
          }
        );

        const first =
          transformedRacingLine[0];

        const last =
          transformedRacingLine[
            transformedRacingLine.length - 1
          ];

        if (first && last) {
          ctx.quadraticCurveTo(
            last[0],
            last[1],
            first[0],
            first[1]
          );
        }

        ctx.closePath();

        ctx.strokeStyle =
          "#16bde7";

        ctx.lineWidth =
          Math.max(
            1.5,
            2 * scale
          );

        ctx.globalAlpha = 0.9;

        ctx.stroke();

        ctx.globalAlpha = 1;
      }

      // --------------------------------------------------
      // START / FINISH CHECKER
      // --------------------------------------------------

      const start =
        transformed[0];

      if (start) {
        const squareSize =
          Math.max(
            4,
            7 * scale
          );

        const rows = 2;
        const columns = 8;

        for (
          let row = 0;
          row < rows;
          row++
        ) {
          for (
            let column = 0;
            column < columns;
            column++
          ) {
            ctx.fillStyle =
              (row + column) % 2 === 0
                ? "#ffffff"
                : "#111111";

            ctx.fillRect(
              start[0] -
                (columns *
                  squareSize) /
                  2 +
                column *
                  squareSize,

              start[1] -
                squareSize +
                row *
                  squareSize,

              squareSize,
              squareSize
            );
          }
        }
      }

      // --------------------------------------------------
      // TRACK LIGHT MARKERS
      // --------------------------------------------------

      const markerIndexes = [
        3,
        8,
        15,
        21,
      ];

      markerIndexes.forEach(
        (index) => {
          if (
            !transformed[index]
          ) {
            return;
          }

          const [
            x,
            y,
          ] =
            transformed[index];

          ctx.beginPath();

          ctx.arc(
            x,
            y,
            Math.max(
              2,
              3.5 * scale
            ),
            0,
            Math.PI * 2
          );

          ctx.fillStyle =
            "#00c8ff";

          ctx.shadowColor =
            "#00c8ff";

          ctx.shadowBlur = 8;

          ctx.fill();

          ctx.shadowBlur = 0;
        }
      );

      // --------------------------------------------------
      // TRACK POINT
      // --------------------------------------------------

      const getTrackPoint =
        (position) => {
          const total =
            transformed.length;

          if (total < 2) {
            return {
              x: 0,
              y: 0,
            };
          }

          const normalized =
            ((position % total) +
              total) %
            total;

          const index =
            Math.floor(
              normalized
            );

          const nextIndex =
            (index + 1) %
            total;

          const progress =
            normalized - index;

          const p1 =
            transformed[index];

          const p2 =
            transformed[nextIndex];

          return {
            x:
              p1[0] +
              (p2[0] -
                p1[0]) *
                progress,

            y:
              p1[1] +
              (p2[1] -
                p1[1]) *
                progress,
          };
        };

      // --------------------------------------------------
      // CAR DIRECTION
      // --------------------------------------------------

      const getTrackAngle =
        (position) => {
          const total =
            transformed.length;

          if (total < 3) {
            return 0;
          }

          const normalized =
            ((position % total) +
              total) %
            total;

          const index =
            Math.floor(
              normalized
            );

          const previous =
            transformed[
              (index - 2 + total) %
                total
            ];

          const next =
            transformed[
              (index + 2) % total
            ];

          if (
            !previous ||
            !next
          ) {
            return 0;
          }

          return Math.atan2(
            next[1] -
              previous[1],
            next[0] -
              previous[0]
          );
        };

      // --------------------------------------------------
      // DRIVER STATE
      // --------------------------------------------------

      const driverStates =
        drivers.map(
          (driver) => {
            const state =
              getSnapshotState(
                driver,
                animationTimeRef.current
              );

            return {
              ...driver,
              ...state,
              progress:
                state.progressLaps,
            };
          }
        );

      // --------------------------------------------------
      // LIVE ORDER
      // --------------------------------------------------

      const liveOrder =
        [...driverStates].sort(
          (a, b) => {
            if (
              a.progress !==
              b.progress
            ) {
              return (
                b.progress -
                a.progress
              );
            }

            return (
              a.cumulativeTime -
              b.cumulativeTime
            );
          }
        );

      const leader =
        liveOrder[0];

      const leaderTime =
        leader
          ? leader.cumulativeTime
          : 0;

      // --------------------------------------------------
      // POSITION + OVERTAKE DETECTION
      // --------------------------------------------------

      const currentRanks = {};

      liveOrder.forEach(
        (driver, index) => {
          const rank = index + 1;

          currentRanks[
            driver.driver
          ] = rank;

          const previousRank =
            previousRanksRef.current[
              driver.driver
            ];

          if (
            previousRank &&
            rank < previousRank
          ) {
            const overtakeTime =
              animationTimeRef.current;

            overtakeFlashRef.current.push(
              {
                driver:
                  driver.driver,
                time: overtakeTime,
                duration: 1.2,
              }
            );

            overtakeRecordsRef.current.push({
              id: `${driver.driver}-${overtakeTime.toFixed(3)}-${rank}`,
              driver: driver.driver || "DRV",
              lap: Number(driver.lap) || 0,
              from: previousRank,
              to: rank,
              time: overtakeTime,
            });

            // Keep a bounded history; the dashboard itself only shows the latest 5.
            if (overtakeRecordsRef.current.length > 100) {
              overtakeRecordsRef.current =
                overtakeRecordsRef.current.slice(-100);
            }
          }
        }
      );

      previousRanksRef.current =
        currentRanks;

      // Remove old flashes
      overtakeFlashRef.current =
        overtakeFlashRef.current.filter(
          (flash) =>
            animationTimeRef.current -
              flash.time <
            flash.duration
        );

      // --------------------------------------------------
      // TYRE CHANGE DETECTION
      // --------------------------------------------------

      drivers.forEach(
        (driver) => {
          const laps =
            Array.isArray(
              driver?.laps
            )
              ? driver.laps
              : [];

          if (!laps.length) {
            return;
          }

          for (
            let i = 1;
            i < laps.length;
            i++
          ) {
            const previous =
              normalizeCompound(
                laps[i - 1]
                  ?.tire_compound
              );

            const current =
              normalizeCompound(
                laps[i]
                  ?.tire_compound
              );

            if (
              previous !==
                current &&
              previous !==
                "UNKNOWN" &&
              current !==
                "UNKNOWN"
            ) {
              const changeTime =
                safeNumber(
                  laps[i]
                    ?.cumulative_time_s
                );

              if (
                animationTimeRef.current >=
                  changeTime &&
                animationTimeRef.current <
                  changeTime + 3
              ) {
                tyreEventRef.current =
                  {
                    driver:
                      driver.driver,
                    from:
                      previous,
                    to:
                      current,
                  };

                tyreEventUntilRef.current =
                  animationTimeRef.current +
                  3;
              }
            }
          }
        }
      );

      // --------------------------------------------------
      // SAFETY CAR / YELLOW FLAG
      // --------------------------------------------------

      const safetyCarActive =
        driverStates.some(
          (driver) =>
            driver.safetyCar
        );

      // --------------------------------------------------
      // CURRENT LAP
      // --------------------------------------------------

      let currentLap = 1;

      driverStates.forEach(
        (driver) => {
          currentLap =
            Math.max(
              currentLap,
              Math.min(
                totalLaps,
                Math.floor(
                  driver.progress
                ) + 1
              )
            );
        }
      );

      currentLap =
        Math.max(
          1,
          Math.min(
            totalLaps,
            currentLap
          )
        );

      // --------------------------------------------------
      // FINISH DETECTION
      // --------------------------------------------------

      const maxRaceTime =
        drivers.reduce(
          (max, driver) => {
            const laps =
              Array.isArray(
                driver?.laps
              )
                ? driver.laps
                : [];

            if (!laps.length) {
              return max;
            }

            const last =
              laps[laps.length - 1];

            return Math.max(
              max,
              safeNumber(
                last?.cumulative_time_s
              )
            );
          },
          0
        );

      const raceFinished =
        maxRaceTime > 0 &&
        animationTimeRef.current >=
          maxRaceTime;

      currentRaceStateRef.current = {
        lap: currentLap,
        progress:
          totalLaps > 0
            ? Math.min(
                1,
                Math.max(
                  0,
                  (currentLap - 1) /
                    totalLaps
                )
              )
            : 0,
        finished:
          raceFinished,
        safetyCar:
          safetyCarActive,
      };

      // --------------------------------------------------
      // HUD
      // --------------------------------------------------

      ctx.textAlign = "left";
      ctx.textBaseline =
        "alphabetic";

      ctx.fillStyle =
        "#ffffff";

      ctx.font =
        "700 24px Arial";

      ctx.fillText(
        `LAP ${currentLap} / ${totalLaps}`,
        30,
        40
      );

      ctx.fillStyle =
        "#16bde7";

      ctx.font =
        "700 16px Arial";

      ctx.fillText(
        `${playbackSpeedRef.current}x`,
        30,
        65
      );

      // --------------------------------------------------
      // RACE PROGRESS BAR
      // --------------------------------------------------

      const progress =
        Math.min(
          1,
          Math.max(
            0,
            animationTimeRef.current /
              Math.max(
                maxRaceTime,
                1
              )
          )
        );

      const barX = 30;
      const barY = 82;
      const barWidth =
        Math.min(
          330,
          width * 0.32
        );
      const barHeight = 6;

      ctx.fillStyle =
        "rgba(255,255,255,0.12)";

      ctx.fillRect(
        barX,
        barY,
        barWidth,
        barHeight
      );

      ctx.fillStyle =
        "#e10600";

      ctx.fillRect(
        barX,
        barY,
        barWidth * progress,
        barHeight
      );

      ctx.fillStyle =
        "#7f8b98";

      ctx.font =
        "600 9px Arial";

      ctx.fillText(
        `${Math.round(
          progress * 100
        )}% RACE`,
        barX,
        barY + 19
      );

      // --------------------------------------------------
      // LIVE INDICATOR
      // --------------------------------------------------

      ctx.beginPath();

      ctx.arc(
        width - 48,
        34,
        4,
        0,
        Math.PI * 2
      );

      ctx.fillStyle =
        raceFinished
          ? "#e10600"
          : "#21d978";

      ctx.shadowColor =
        ctx.fillStyle;

      ctx.shadowBlur = 10;

      ctx.fill();

      ctx.shadowBlur = 0;

      ctx.fillStyle =
        "#8f9ba8";

      ctx.font =
        "600 10px Arial";

      ctx.fillText(
        raceFinished
          ? "FINISHED"
          : "LIVE",
        width - 38,
        38
      );

      // --------------------------------------------------
      // YELLOW FLAG / SAFETY CAR
      // --------------------------------------------------

      if (safetyCarActive) {
        ctx.fillStyle =
          "rgba(255,196,0,0.12)";

        ctx.fillRect(
          20,
          height - 66,
          190,
          36
        );

        ctx.fillStyle =
          "#ffd000";

        ctx.font =
          "700 12px Arial";

        ctx.fillText(
          "⚠ YELLOW FLAG / SC",
          32,
          height - 43
        );
      }

      // --------------------------------------------------
      // DRS INDICATOR
      // --------------------------------------------------

      const drsDriver =
        liveOrder.find(
          (driver) => {
            const trackIndex =
              Math.floor(
                (driver.fraction || 0) *
                  transformed.length
              );

            const curve =
              Math.abs(
                Number(
                  curvature[
                    trackIndex %
                      Math.max(
                        curvature.length,
                        1
                      )
                  ]
                ) || 0
              );

            const gap =
              driver === leader
                ? 0
                : Math.max(
                    0,
                    driver.cumulativeTime -
                      leaderTime
                  );

            return (
              curve < 0.012 &&
              gap > 0 &&
              gap < 1.0
            );
          }
        );

      if (drsDriver) {
        ctx.fillStyle =
          "rgba(0,255,130,0.12)";

        ctx.fillRect(
          width - 180,
          55,
          145,
          30
        );

        ctx.fillStyle =
          "#21d978";

        ctx.font =
          "700 11px Arial";

        ctx.fillText(
          `DRS AVAILABLE • ${drsDriver.driver}`,
          width - 168,
          75
        );
      }

      // --------------------------------------------------
      // DRAW CARS
      // --------------------------------------------------

      driverStates.forEach(
        (driver) => {
          const trackPosition =
            (driver.fraction || 0) *
            transformed.length;

          const point =
            getTrackPoint(
              trackPosition
            );

          const angle =
            getTrackAngle(
              trackPosition
            );

          const rank =
            currentRanks[
              driver.driver
            ] || 99;

          const flash =
            overtakeFlashRef.current.some(
              (item) =>
                item.driver ===
                  driver.driver &&
                animationTimeRef.current -
                  item.time <
                  item.duration
            );

          drawCar(
            point.x,
            point.y,
            driver.color,
            driver.driver,
            angle,
            scale,
            driver.pit,
            flash
          );

          // DRS glow around car
          if (
            drsDriver &&
            drsDriver.driver ===
              driver.driver
          ) {
            ctx.save();

            ctx.beginPath();

            ctx.arc(
              point.x,
              point.y,
              13 * Math.max(
                scale,
                0.7
              ),
              0,
              Math.PI * 2
            );

            ctx.strokeStyle =
              "#21d978";

            ctx.lineWidth = 2;
            ctx.shadowColor =
              "#21d978";

            ctx.shadowBlur = 12;

            ctx.stroke();

            ctx.restore();
          }

          // Pit indicator
          if (driver.pit) {
            ctx.save();

            ctx.beginPath();

            ctx.arc(
              point.x,
              point.y,
              16 * Math.max(
                scale,
                0.7
              ),
              0,
              Math.PI * 2
            );

            ctx.strokeStyle =
              "#ffd000";

            ctx.lineWidth = 2;

            ctx.shadowColor =
              "#ffd000";

            ctx.shadowBlur = 10;

            ctx.stroke();

            ctx.restore();
          }

          // Overtake flash
          if (flash) {
            ctx.save();

            ctx.beginPath();

            ctx.arc(
              point.x,
              point.y,
              18 *
                Math.max(
                  scale,
                  0.7
                ),
              0,
              Math.PI * 2
            );

            ctx.strokeStyle =
              "#ffffff";

            ctx.globalAlpha =
              0.85;

            ctx.lineWidth = 3;

            ctx.shadowColor =
              "#ffffff";

            ctx.shadowBlur = 16;

            ctx.stroke();

            ctx.restore();
          }

          // Small position badge
          if (rank <= 3) {
            ctx.save();

            ctx.fillStyle =
              rank === 1
                ? "#ffd700"
                : rank === 2
                ? "#c7c7c7"
                : "#cd7f32";

            ctx.font =
              "700 9px Arial";

            ctx.textAlign =
              "center";

            ctx.fillText(
              `${rank}`,
              point.x,
              point.y +
                19 *
                  Math.max(
                    scale,
                    0.7
                  )
            );

            ctx.restore();
          }
        }
      );

      // --------------------------------------------------
      // OVERTAKE NOTIFICATION
      // --------------------------------------------------

      const activeFlash =
        overtakeFlashRef.current[
          overtakeFlashRef.current.length - 1
        ];

      if (activeFlash) {
        const age =
          animationTimeRef.current -
          activeFlash.time;

        if (
          age >= 0 &&
          age < 1.2
        ) {
          const alpha =
            1 -
            age / 1.2;

          ctx.save();

          ctx.globalAlpha =
            alpha;

          ctx.fillStyle =
            "rgba(225,6,0,0.92)";

          ctx.fillRect(
            width / 2 - 100,
            height - 72,
            200,
            38
          );

          ctx.fillStyle =
            "#ffffff";

          ctx.textAlign =
            "center";

          ctx.font =
            "700 12px Arial";

          ctx.fillText(
            `⚡ OVERTAKE • ${activeFlash.driver}`,
            width / 2,
            height - 48
          );

          ctx.restore();
        }
      }

      // --------------------------------------------------
      // TYRE CHANGE NOTIFICATION
      // --------------------------------------------------

      if (
        tyreEventRef.current &&
        animationTimeRef.current <
          tyreEventUntilRef.current
      ) {
        const tyre =
          tyreEventRef.current;

        ctx.save();

        const boxWidth = 230;
        const boxHeight = 58;

        const boxX =
          width / 2 -
          boxWidth / 2;

        const boxY =
          height - 138;

        ctx.fillStyle =
          "rgba(10,13,18,0.96)";

        ctx.strokeStyle =
          compoundColor(
            tyre.to
          );

        ctx.lineWidth = 2;

        ctx.beginPath();

        ctx.roundRect(
          boxX,
          boxY,
          boxWidth,
          boxHeight,
          10
        );

        ctx.fill();
        ctx.stroke();

        ctx.fillStyle =
          "#ffffff";

        ctx.textAlign =
          "center";

        ctx.font =
          "700 10px Arial";

        ctx.fillText(
          `🛞 ${tyre.driver} TYRE CHANGE`,
          width / 2,
          boxY + 19
        );

        ctx.fillStyle =
          compoundColor(
            tyre.from
          );

        ctx.font =
          "700 12px Arial";

        ctx.fillText(
          tyre.from,
          width / 2 - 48,
          boxY + 41
        );

        ctx.fillStyle =
          "#ffffff";

        ctx.fillText(
          "→",
          width / 2,
          boxY + 41
        );

        ctx.fillStyle =
          compoundColor(
            tyre.to
          );

        ctx.fillText(
          tyre.to,
          width / 2 + 48,
          boxY + 41
        );

        ctx.restore();
      }

      // --------------------------------------------------
      // PIT STOP NOTIFICATION
      // --------------------------------------------------

      const pitDriver =
        driverStates.find(
          (driver) =>
            driver.pit
        );

      if (pitDriver) {
        ctx.save();

        ctx.fillStyle =
          "rgba(255,208,0,0.13)";

        ctx.strokeStyle =
          "#ffd000";

        ctx.lineWidth = 1;

        ctx.beginPath();

        ctx.roundRect(
          20,
          112,
          150,
          36,
          8
        );

        ctx.fill();
        ctx.stroke();

        ctx.fillStyle =
          "#ffd000";

        ctx.font =
          "700 11px Arial";

        ctx.fillText(
          `🔧 PIT • ${pitDriver.driver}`,
          32,
          135
        );

        ctx.restore();
      }

      // --------------------------------------------------
      // RACE FINISHED
      // --------------------------------------------------

      if (raceFinished) {
        ctx.save();

        ctx.fillStyle =
          "rgba(4,6,10,0.84)";

        ctx.fillRect(
          0,
          0,
          width,
          height
        );

        const boxWidth =
          Math.min(
            520,
            width - 50
          );

        const boxHeight =
          Math.min(
            500,
            height - 50
          );

        const boxX =
          width / 2 -
          boxWidth / 2;

        const boxY =
          height / 2 -
          boxHeight / 2;

        ctx.fillStyle =
          "rgba(12,16,22,0.98)";

        ctx.strokeStyle =
          "#e10600";

        ctx.lineWidth = 2;

        ctx.beginPath();

        ctx.roundRect(
          boxX,
          boxY,
          boxWidth,
          boxHeight,
          16
        );

        ctx.fill();
        ctx.stroke();

        ctx.textAlign =
          "center";

        ctx.fillStyle =
          "#e10600";

        ctx.font =
          "700 13px Arial";

        ctx.fillText(
          "RACE FINISHED",
          width / 2,
          boxY + 34
        );

        ctx.fillStyle =
          "#ffffff";

        ctx.font =
          "700 25px Arial";

        ctx.fillText(
          "FINAL CLASSIFICATION",
          width / 2,
          boxY + 68
        );

        const finalDrivers =
          [...drivers]
            .sort(
              (a, b) =>
                safeNumber(
                  getSnapshotState(
                    a,
                    maxRaceTime
                  ).position,
                  99
                ) -
                safeNumber(
                  getSnapshotState(
                    b,
                    maxRaceTime
                  ).position,
                  99
                )
            )
            .slice(
              0,
              Math.min(
                10,
                drivers.length
              )
            );

        finalDrivers.forEach(
          (driver, index) => {
            const y =
              boxY +
              100 +
              index * 30;

            const finalState =
              getSnapshotState(
                driver,
                maxRaceTime
              );

            ctx.fillStyle =
              index === 0
                ? "#ffd000"
                : "#aab3bd";

            ctx.font =
              "700 12px Arial";

            ctx.fillText(
              `${index + 1}`,
              boxX + 45,
              y
            );

            ctx.fillStyle =
              driver.color ||
              "#ffffff";

            ctx.fillRect(
              boxX + 70,
              y - 10,
              4,
              12
            );

            ctx.fillStyle =
              "#ffffff";

            ctx.textAlign =
              "left";

            ctx.fillText(
              driver.driver,
              boxX + 85,
              y
            );

            ctx.fillStyle =
              "#8f9ba8";

            ctx.font =
              "600 10px Arial";

            ctx.textAlign =
              "right";

            const finalStanding = (replayData?.standings || []).find(
              (item) => item.driver === driver.driver
            );

            const completedLaps = safeNumber(
              finalStanding?.completed_laps,
              driver.completed_laps ?? driver.laps?.length ?? 0
            );

            const leaderCompletedLaps = Math.max(
              0,
              ...(replayData?.standings || []).map((item) =>
                safeNumber(item.completed_laps, 0)
              )
            );

            const finalGap = Number(finalStanding?.gap_to_leader_s);

            const finalGapLabel =
              index === 0
                ? "WINNER"
                : completedLaps < leaderCompletedLaps
                ? `+${leaderCompletedLaps - completedLaps} LAP${
                    leaderCompletedLaps - completedLaps === 1 ? "" : "S"
                  }`
                : Number.isFinite(finalGap) && finalGap > 0
                ? `+${finalGap.toFixed(3)}s`
                : "FINISHED";

            ctx.fillText(
              finalGapLabel,
              boxX +
                boxWidth -
                35,
              y
            );

            ctx.textAlign =
              "center";
          }
        );

        ctx.fillStyle =
          "#16bde7";

        ctx.font =
          "600 10px Arial";

        ctx.fillText(
          "Press R to restart replay",
          width / 2,
          boxY +
            boxHeight -
            24
        );

        ctx.restore();
      }

      // --------------------------------------------------
      // TRACK NAME
      // --------------------------------------------------

      ctx.textAlign =
        "center";

      ctx.fillStyle =
        "#e10600";

      ctx.font =
        `700 ${Math.max(
          12,
          15 * scale
        )}px Arial`;

      ctx.fillText(
        String(
          replayData?.race?.track ||
            "RED BULL RING"
        ).replace(
          "Grand Prix",
          ""
        ).trim()
          .toUpperCase(),
        width / 2,
        height - 30
      );
    };

    // --------------------------------------------------
    // DRAW CAR
    // --------------------------------------------------

    const drawCar = (
      x,
      y,
      color,
      code,
      angle,
      scale,
      inPit,
      overtake
    ) => {
      const carScale =
        Math.max(
          0.7,
          scale
        );

      ctx.save();

      ctx.translate(
        x,
        y
      );

      ctx.rotate(
        angle
      );

      // ------------------------------------------------
      // SHADOW
      // ------------------------------------------------

      ctx.beginPath();

      ctx.ellipse(
        0,
        5 * carScale,
        14 * carScale,
        5 * carScale,
        0,
        0,
        Math.PI * 2
      );

      ctx.fillStyle =
        "rgba(0,0,0,0.65)";

      ctx.fill();

      // ------------------------------------------------
      // SPEED GLOW
      // ------------------------------------------------

      ctx.save();

      ctx.globalAlpha =
        0.25;

      ctx.shadowColor =
        color ||
        "#ffffff";

      ctx.shadowBlur =
        10 * carScale;

      ctx.beginPath();

      ctx.ellipse(
        -8 * carScale,
        0,
        9 * carScale,
        3 * carScale,
        0,
        0,
        Math.PI * 2
      );

      ctx.fillStyle =
        color ||
        "#ffffff";

      ctx.fill();

      ctx.restore();

      // ------------------------------------------------
      // REAR TYRES
      // ------------------------------------------------

      ctx.fillStyle =
        "#050505";

      ctx.fillRect(
        -11 * carScale,
        -5 * carScale,
        5 * carScale,
        4 * carScale
      );

      ctx.fillRect(
        -11 * carScale,
        1 * carScale,
        5 * carScale,
        4 * carScale
      );

      // ------------------------------------------------
      // FRONT TYRES
      // ------------------------------------------------

      ctx.fillRect(
        8 * carScale,
        -4 * carScale,
        4 * carScale,
        3.5 * carScale
      );

      ctx.fillRect(
        8 * carScale,
        0.5 * carScale,
        4 * carScale,
        3.5 * carScale
      );

      // ------------------------------------------------
      // MAIN BODY
      // ------------------------------------------------

      ctx.beginPath();

      ctx.moveTo(
        -15 * carScale,
        0
      );

      ctx.lineTo(
        -8 * carScale,
        -4.5 * carScale
      );

      ctx.lineTo(
        -1 * carScale,
        -3.5 * carScale
      );

      ctx.lineTo(
        9 * carScale,
        -2 * carScale
      );

      ctx.lineTo(
        16 * carScale,
        0
      );

      ctx.lineTo(
        9 * carScale,
        2 * carScale
      );

      ctx.lineTo(
        -1 * carScale,
        3.5 * carScale
      );

      ctx.lineTo(
        -8 * carScale,
        4.5 * carScale
      );

      ctx.closePath();

      ctx.fillStyle =
        color ||
        "#ffffff";

      ctx.fill();

      // ------------------------------------------------
      // BODY HIGHLIGHT
      // ------------------------------------------------

      ctx.beginPath();

      ctx.moveTo(
        -7 * carScale,
        -2.5 * carScale
      );

      ctx.lineTo(
        8 * carScale,
        -1 * carScale
      );

      ctx.lineTo(
        13 * carScale,
        0
      );

      ctx.lineTo(
        8 * carScale,
        1 * carScale
      );

      ctx.lineTo(
        -7 * carScale,
        2.5 * carScale
      );

      ctx.closePath();

      ctx.fillStyle =
        "rgba(255,255,255,0.16)";

      ctx.fill();

      // ------------------------------------------------
      // COCKPIT
      // ------------------------------------------------

      ctx.beginPath();

      ctx.ellipse(
        -1 * carScale,
        0,
        4.5 * carScale,
        2.8 * carScale,
        0,
        0,
        Math.PI * 2
      );

      ctx.fillStyle =
        "#050608";

      ctx.fill();

      // ------------------------------------------------
      // HALO
      // ------------------------------------------------

      ctx.beginPath();

      ctx.arc(
        -1 * carScale,
        0,
        4.5 * carScale,
        Math.PI * 1.05,
        Math.PI * 1.95
      );

      ctx.strokeStyle =
        "#c8cbd0";

      ctx.lineWidth =
        1.2 * carScale;

      ctx.stroke();

      ctx.beginPath();

      ctx.moveTo(
        -1 * carScale,
        -3 * carScale
      );

      ctx.lineTo(
        -1 * carScale,
        2.5 * carScale
      );

      ctx.strokeStyle =
        "#8f949a";

      ctx.lineWidth =
        1 * carScale;

      ctx.stroke();

      // ------------------------------------------------
      // FRONT WING
      // ------------------------------------------------

      ctx.fillStyle =
        "#eeeeee";

      ctx.fillRect(
        13 * carScale,
        -4 * carScale,
        6 * carScale,
        2 * carScale
      );

      ctx.fillRect(
        13 * carScale,
        2 * carScale,
        6 * carScale,
        2 * carScale
      );

      ctx.fillStyle =
        "#777b80";

      ctx.fillRect(
        12 * carScale,
        -1 * carScale,
        6 * carScale,
        2 * carScale
      );

      // ------------------------------------------------
      // REAR WING
      // ------------------------------------------------

      ctx.fillStyle =
        "#16191d";

      ctx.fillRect(
        -15 * carScale,
        -5.5 * carScale,
        5 * carScale,
        2 * carScale
      );

      ctx.fillRect(
        -15 * carScale,
        3.5 * carScale,
        5 * carScale,
        2 * carScale
      );

      // ------------------------------------------------
      // HELMET
      // ------------------------------------------------

      ctx.beginPath();

      ctx.arc(
        -1 * carScale,
        0,
        1.8 * carScale,
        0,
        Math.PI * 2
      );

      ctx.fillStyle =
        "#ffffff";

      ctx.fill();

      // ------------------------------------------------
      // CENTER STRIPE
      // ------------------------------------------------

      ctx.fillStyle =
        "rgba(255,255,255,0.65)";

      ctx.fillRect(
        3 * carScale,
        -0.5 * carScale,
        6 * carScale,
        1 * carScale
      );

      // ------------------------------------------------
      // PIT RING
      // ------------------------------------------------

      if (inPit) {
        ctx.beginPath();

        ctx.arc(
          0,
          0,
          13 * carScale,
          0,
          Math.PI * 2
        );

        ctx.strokeStyle =
          "#ffd000";

        ctx.lineWidth =
          1.8 * carScale;

        ctx.shadowColor =
          "#ffd000";

        ctx.shadowBlur = 8;

        ctx.stroke();

        ctx.shadowBlur = 0;
      }

      // ------------------------------------------------
      // OVERTAKE FLASH
      // ------------------------------------------------

      if (overtake) {
        ctx.beginPath();

        ctx.arc(
          0,
          0,
          17 * carScale,
          0,
          Math.PI * 2
        );

        ctx.strokeStyle =
          "#ffffff";

        ctx.lineWidth =
          2.5 * carScale;

        ctx.shadowColor =
          "#ffffff";

        ctx.shadowBlur = 14;

        ctx.stroke();

        ctx.shadowBlur = 0;
      }

      // ------------------------------------------------
      // DRIVER LABEL
      // ------------------------------------------------

      ctx.save();

      ctx.rotate(
        -angle
      );

      ctx.font =
        `700 ${Math.max(
          8,
          10 * carScale
        )}px Arial`;

      ctx.textAlign =
        "center";

      ctx.textBaseline =
        "bottom";

      ctx.fillStyle =
        "rgba(0,0,0,0.8)";

      ctx.fillText(
        code || "DRV",
        1,
        -10 * carScale
      );

      ctx.fillStyle =
        "#ffffff";

      ctx.fillText(
        code || "DRV",
        0,
        -11 * carScale
      );

      ctx.restore();

      ctx.restore();
    };

    // --------------------------------------------------
    // ANIMATION
    // --------------------------------------------------

    const animate =
      (timestamp) => {
        if (
          lastFrameTimeRef.current ===
          null
        ) {
          lastFrameTimeRef.current =
            timestamp;
        }

        const deltaTime =
          Math.min(
            (
              timestamp -
              lastFrameTimeRef.current
            ) / 1000,
            0.1
          );

        lastFrameTimeRef.current =
          timestamp;

        // ------------------------------------------------
        // REPLAY TIME
        // ------------------------------------------------

        if (
          replayData?.drivers?.length
        ) {
          const speed =
            playbackSpeedRef.current;

          if (speed > 0) {
            animationTimeRef.current +=
              deltaTime * speed;
          }
        }

        // Refresh the event dashboard frequently while the replay runs.
        // This keeps Pit Stops and Tyre Changes synchronized with the
        // same replay clock used by the Canvas without forcing a React
        // render on every animation frame.
        uiUpdateAccumulatorRef.current += deltaTime;

        if (uiUpdateAccumulatorRef.current >= 0.10) {
          uiUpdateAccumulatorRef.current = 0;
          setLiveReplayTime(animationTimeRef.current);
          setLiveOvertakeRecords(
            overtakeRecordsRef.current.slice()
          );
        }

        drawTrack();

        animationFrameRef.current =
          requestAnimationFrame(
            animate
          );
      };

    // --------------------------------------------------
    // START
    // --------------------------------------------------

    animationFrameRef.current =
      requestAnimationFrame(
        animate
      );

    // --------------------------------------------------
    // RESIZE
    // --------------------------------------------------

    window.addEventListener(
      "resize",
      drawTrack
    );

    // --------------------------------------------------
    // CLEANUP
    // --------------------------------------------------

    return () => {
      if (
        animationFrameRef.current
      ) {
        cancelAnimationFrame(
          animationFrameRef.current
        );
      }

      animationFrameRef.current =
        null;

      lastFrameTimeRef.current =
        null;

      window.removeEventListener(
        "resize",
        drawTrack
      );

      window.removeEventListener(
        "keydown",
        handleSpeedKey
      );
    };
  }, [replayData]);

  // --------------------------------------------------
  // CANVAS + EVENT DASHBOARD
  // --------------------------------------------------

  return (
    <div className="race-replay-container">
      <div className="race-replay-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="race-replay-canvas"
        />

        <section className="live-timing-panel">
          <div className="live-timing-header">
            <div>
              <span className="live-timing-kicker">LIVE TIMING</span>
              <h3>Leaderboard</h3>
            </div>
            <span className="live-timing-count">
              {liveLeaderboard.length} DRIVERS
            </span>
          </div>

          <div className="live-timing-table">
            <div className="live-timing-row live-timing-head">
              <span>POS</span>
              <span>DRIVER</span>
              <span>TYRE</span>
              <span>GAP</span>
            </div>

            {liveLeaderboard.map((driver, index) => {
              const leader = liveLeaderboard[0];
              const progressGap =
                (leader?.state?.progressLaps || 0) -
                (driver?.state?.progressLaps || 0);

              const finalStanding = (replayData?.standings || []).find(
                (item) => item.driver === driver.driver
              );

              const leaderCompletedLaps = Math.max(
                0,
                ...(replayData?.standings || []).map((item) =>
                  safeNumber(item.completed_laps, 0)
                )
              );

              const driverCompletedLaps = safeNumber(
                finalStanding?.completed_laps,
                driver.completed_laps ?? driver.laps?.length ?? 0
              );

              const finalGap = Number(finalStanding?.gap_to_leader_s);

              return (
                <div
                  className={`live-timing-row ${
                    index === 0 ? "is-leader" : ""
                  }`}
                  key={
                    driver.driver ||
                    driver.id ||
                    index
                  }
                >
                  <span className="live-timing-position">
                    {index + 1}
                  </span>

                  <span className="live-timing-driver">
                    <span className="live-timing-driver-name">
                      {driver.driver || driver.name || "DRIVER"}
                    </span>
                    <small>
                      {driver.team || driver.constructor || ""}
                    </small>
                  </span>

                  <span
                    className="live-timing-tyre"
                    style={{
                      borderColor: compoundColor(
                        driver.state.tyre
                      ),
                      color: compoundColor(
                        driver.state.tyre
                      ),
                    }}
                  >
                    {driver.state.tyre}
                  </span>

                  <span className="live-timing-gap">
                    {index === 0
                      ? "LEADER"
                      : currentRaceStateRef.current.finished
                      ? driverCompletedLaps < leaderCompletedLaps
                        ? `+${leaderCompletedLaps - driverCompletedLaps} LAP${
                            leaderCompletedLaps - driverCompletedLaps === 1 ? "" : "S"
                          }`
                        : Number.isFinite(finalGap) && finalGap > 0
                        ? `+${finalGap.toFixed(3)}s`
                        : "FINISHED"
                      : progressGap >= 1
                      ? `+${progressGap.toFixed(1)}L`
                      : `+${Math.max(
                          0.01,
                          progressGap * Math.max(1, leader?.state?.lapTime || 60)
                        ).toFixed(2)}s`}
                  </span>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      <div className="race-event-dashboard">
        <section className="race-event-card">
          <div className="race-event-card-header">
            <div>
              <span className="race-event-kicker">STRATEGY</span>
              <h3>Pit Stops</h3>
            </div>
            <span className="race-event-count">LAST 5</span>
          </div>

          <div className="race-event-table">
            <div className="race-event-row race-event-head">
              <span>DRIVER</span>
              <span>LAP</span>
              <span>TIME</span>
              <span>TYRE</span>
            </div>

            {pitStopRecords.length ? (
              pitStopRecords.map((record) => (
                <div className="race-event-row" key={record.id}>
                  <strong>{record.driver}</strong>
                  <span>L{record.lap}</span>
                  <span>{record.time.toFixed(1)}s</span>
                  <span
                    className="race-compound-dot"
                    style={{ background: compoundColor(record.tyre) }}
                    title={record.tyre}
                  />
                </div>
              ))
            ) : (
              <div className="race-event-empty">No pit stops recorded</div>
            )}
          </div>
        </section>

        <section className="race-event-card">
          <div className="race-event-card-header">
            <div>
              <span className="race-event-kicker">RACE ACTION</span>
              <h3>Overtakes</h3>
            </div>
            <span className="race-event-count">LAST 5</span>
          </div>

          <div className="race-event-table">
            <div className="race-event-row race-event-head">
              <span>DRIVER</span>
              <span>LAP</span>
              <span>MOVE</span>
              <span>TIME</span>
            </div>

            {overtakeRecords.length ? (
              overtakeRecords.map((record) => (
                <div className="race-event-row" key={record.id}>
                  <strong>{record.driver}</strong>
                  <span>L{record.lap}</span>
                  <span className="race-overtake-move">
                    P{record.from} → P{record.to}
                  </span>
                  <span>{record.time.toFixed(1)}s</span>
                </div>
              ))
            ) : (
              <div className="race-event-empty">No overtakes yet</div>
            )}
          </div>
        </section>

        <section className="race-event-card">
          <div className="race-event-card-header">
            <div>
              <span className="race-event-kicker">STRATEGY</span>
              <h3>Tyre Changes</h3>
            </div>
            <span className="race-event-count">LAST 5</span>
          </div>

          <div className="race-event-table">
            <div className="race-event-row race-event-head">
              <span>DRIVER</span>
              <span>LAP</span>
              <span>FROM</span>
              <span>TO</span>
            </div>

            {tyreChangeRecords.length ? (
              tyreChangeRecords.map((record) => (
                <div className="race-event-row" key={record.id}>
                  <strong>{record.driver}</strong>
                  <span>L{record.lap}</span>
                  <span
                    className="race-compound-pill"
                    style={{
                      borderColor: compoundColor(record.from),
                      color: compoundColor(record.from),
                    }}
                  >
                    {record.from}
                  </span>
                  <span
                    className="race-compound-pill"
                    style={{
                      borderColor: compoundColor(record.to),
                      color: compoundColor(record.to),
                    }}
                  >
                    {record.to}
                  </span>
                </div>
              ))
            ) : (
              <div className="race-event-empty">No tyre changes recorded</div>
            )}
          </div>
        </section>
      </div>
      <style>{`
        .race-replay-container {
          width: 100%;
          background: #06090d;
          border: 1px solid #303640;
          border-radius: 16px;
          overflow: hidden;
          box-shadow: 0 18px 50px rgba(0,0,0,.28);
        }

        .race-replay-canvas-wrap {
          position: relative;
          width: 100%;
          height: 600px;
          background: #06090d;
          overflow: hidden;
        }

        .race-replay-canvas {
          width: 100%;
          height: 100%;
          display: block;
        }

        .live-timing-panel {
          position: absolute;
          top: 46px;
          right: 18px;
          width: min(290px, 24%);
          max-height: 475px;
          display: flex;
          flex-direction: column;
          background: rgba(8, 11, 16, 0.96);
          border: 1px solid #303640;
          border-radius: 11px;
          overflow: hidden;
          box-shadow: 0 16px 34px rgba(0,0,0,.35);
          backdrop-filter: blur(10px);
          z-index: 5;
        }

        .live-timing-header {
          flex: 0 0 auto;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: 10px 12px;
          border-bottom: 1px solid #252b33;
          background: rgba(255,255,255,.018);
        }

        .live-timing-kicker {
          display: block;
          margin-bottom: 3px;
          color: #e10600;
          font: 800 8px Arial, sans-serif;
          letter-spacing: .14em;
        }

        .live-timing-header h3 {
          margin: 0;
          color: #f5f7fa;
          font: 800 14px Arial, sans-serif;
        }

        .live-timing-count {
          flex: 0 0 auto;
          padding: 4px 6px;
          color: #7f8b98;
          border: 1px solid #303640;
          border-radius: 4px;
          font: 800 7px Arial, sans-serif;
          letter-spacing: .08em;
        }

        .live-timing-table {
          min-height: 0;
          overflow-y: auto;
          overflow-x: hidden;
          scrollbar-width: thin;
          scrollbar-color: #46505c #080b10;
        }

        .live-timing-table::-webkit-scrollbar {
          width: 7px;
        }

        .live-timing-table::-webkit-scrollbar-track {
          background: #080b10;
        }

        .live-timing-table::-webkit-scrollbar-thumb {
          background: #46505c;
          border-radius: 8px;
          border: 2px solid #080b10;
        }

        .live-timing-row {
          display: grid;
          grid-template-columns: 28px minmax(80px, 1fr) 58px 55px;
          align-items: center;
          min-height: 29px;
          padding: 0 9px;
          gap: 6px;
          color: #aab3bd;
          border-bottom: 1px solid rgba(116,128,143,.10);
          font: 700 9px Arial, sans-serif;
        }

        .live-timing-row:last-child {
          border-bottom: 0;
        }

        .live-timing-head {
          position: sticky;
          top: 0;
          z-index: 2;
          min-height: 25px;
          color: #687582;
          background: #080b10;
          font-size: 7px;
          font-weight: 800;
          letter-spacing: .10em;
        }

        .live-timing-row.is-leader {
          background: linear-gradient(90deg, rgba(225,6,0,.15), rgba(225,6,0,.025));
        }

        .live-timing-position {
          color: #9aa4af;
          text-align: center;
          font-weight: 800;
        }

        .live-timing-row.is-leader .live-timing-position {
          color: #ffd000;
        }

        .live-timing-driver {
          min-width: 0;
          overflow: hidden;
        }

        .live-timing-driver-name {
          display: block;
          overflow: hidden;
          color: #f3f5f7;
          font-weight: 800;
          white-space: nowrap;
          text-overflow: ellipsis;
        }

        .live-timing-driver small {
          display: block;
          margin-top: 1px;
          overflow: hidden;
          color: #687582;
          font-size: 6px;
          font-weight: 600;
          white-space: nowrap;
          text-overflow: ellipsis;
        }

        .live-timing-tyre {
          justify-self: center;
          min-width: 43px;
          padding: 3px 3px;
          border-left: 2px solid;
          border-radius: 2px;
          background: rgba(255,255,255,.035);
          font-size: 6px;
          font-weight: 800;
          text-align: center;
        }

        .live-timing-gap {
          color: #8e99a5;
          text-align: right;
          font-size: 7px;
          font-variant-numeric: tabular-nums;
          white-space: nowrap;
        }

        .race-event-dashboard {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 12px;
          padding: 12px;
          background: #080b10;
          border-top: 1px solid #252b33;
        }

        .race-event-card {
          min-width: 0;
          background: linear-gradient(180deg, #11161d, #0a0e13);
          border: 1px solid #303640;
          border-radius: 11px;
          overflow: hidden;
        }

        .race-event-card-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 11px 14px;
          border-bottom: 1px solid #252b33;
        }

        .race-event-kicker {
          display: block;
          margin-bottom: 3px;
          color: #e10600;
          font: 800 8px Arial, sans-serif;
          letter-spacing: .16em;
        }

        .race-event-card h3 {
          margin: 0;
          color: #f5f7fa;
          font: 800 14px Arial, sans-serif;
        }

        .race-event-count {
          padding: 5px 7px;
          color: #7f8b98;
          border: 1px solid #303640;
          border-radius: 5px;
          font: 800 7px Arial, sans-serif;
          letter-spacing: .1em;
        }

        .race-event-table {
          width: 100%;
        }

        .race-event-row {
          display: grid;
          grid-template-columns: minmax(80px,1fr) 48px 70px 58px;
          align-items: center;
          min-height: 29px;
          padding: 0 13px;
          gap: 8px;
          color: #9ba6b2;
          border-bottom: 1px solid rgba(116,128,143,.10);
          font: 600 8px Arial, sans-serif;
        }

        .race-event-row:last-child {
          border-bottom: 0;
        }

        .race-event-row > span:not(:first-child) {
          text-align: center;
        }

        .race-event-head {
          min-height: 26px;
          color: #687582;
          background: #080b10;
          font-size: 7px;
          font-weight: 800;
          letter-spacing: .11em;
        }

        .race-event-row strong {
          color: #f2f4f7;
          font-weight: 800;
        }

        .race-compound-dot {
          width: 8px;
          height: 8px;
          margin: auto;
          border-radius: 50%;
          box-shadow: 0 0 7px rgba(255,255,255,.12);
        }

        .race-compound-pill {
          justify-self: center;
          min-width: 34px;
          padding: 3px 4px;
          border-left: 2px solid;
          border-radius: 3px;
          background: rgba(255,255,255,.035);
          font-size: 6px;
          font-weight: 800;
        }

        .race-overtake-move {
          justify-self: center;
          color: #ffffff;
          font-weight: 800;
          white-space: nowrap;
        }

        .race-event-empty {
          min-height: 65px;
          display: flex;
          align-items: center;
          justify-content: center;
          color: #687582;
          font: 600 8px Arial, sans-serif;
        }

        @media (max-width: 1000px) {
          .live-timing-panel {
            width: 300px;
          }
        }

        @media (max-width: 800px) {
          .live-timing-panel {
            top: 42px;
            right: 10px;
            width: 280px;
            max-height: 420px;
          }

          .race-replay-canvas-wrap {
            height: 520px;
          }

          .race-event-dashboard {
            grid-template-columns: 1fr;
          }
        }
      `}</style>
    </div>
  );
}

export default RaceCanvas;