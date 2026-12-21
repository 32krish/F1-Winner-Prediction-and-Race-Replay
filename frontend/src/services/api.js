export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);

  if (!response.ok) {
    throw new Error("Backend health check failed");
  }

  return response.json();
}

export async function predictWinner({
  season,
  track,
  syntheticOnly = false,
  seed = 42,
}) {
  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      season: Number(season),
      track,
      synthetic_only: syntheticOnly,
      seed,
    }),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Prediction request failed");
  }

  return data;
}
