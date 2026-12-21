import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";

function DriverTable({ drivers }) {
  const chartData = drivers.slice(0, 10).map((driver) => ({
    driver: driver.driver,
    probability: driver.win_probability_percent,
  }));

  return (
    <div className="drivers-section drivers-dashboard-grid">
      {/* DRIVER TABLE */}
      <div className="drivers-card">
        <div className="card-header">
          <div>
            <h2>Driver Predictions</h2>
            <p>Win probability for each driver</p>
          </div>
        </div>

        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Pos</th>
                <th>Driver</th>
                <th>Team</th>
                <th>Grid</th>
                <th>Win Probability</th>
              </tr>
            </thead>

            <tbody>
              {drivers.map((driver, index) => (
                <tr
                  key={`${driver.driver}-${index}`}
                  className={index === 0 ? "top-driver" : ""}
                >
                  <td>
                    <span className="rank">{index + 1}</span>
                  </td>

                  <td>
                    <strong>{driver.driver}</strong>
                  </td>

                  <td>{driver.team}</td>

                  <td>P{driver.grid_position}</td>

                  <td>
                    <div className="probability-cell">
                      <div className="probability-bar">
                        <div
                          className="probability-fill"
                          style={{
                            width: `${Math.min(
                              driver.win_probability_percent,
                              100
                            )}%`,
                          }}
                        ></div>
                      </div>

                      <span>
                        {driver.win_probability_percent}%
                      </span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* WIN PROBABILITY CHART */}
      <div className="chart-card">
        <div className="card-header">
          <div>
            <h2>Win Probability</h2>
            <p>Top 10 predicted drivers</p>
          </div>
        </div>

        <div className="chart-container">
          <ResponsiveContainer width="100%" height={360}>
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{
                top: 10,
                right: 30,
                left: 20,
                bottom: 10,
              }}
            >
              <CartesianGrid
                stroke="#252a35"
                strokeDasharray="3 3"
                horizontal={false}
              />

              <XAxis
                type="number"
                domain={[0, "auto"]}
                tick={{
                  fill: "#8c94a4",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                type="category"
                dataKey="driver"
                width={45}
                tick={{
                  fill: "#f5f7fa",
                  fontSize: 12,
                  fontWeight: 700,
                }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                formatter={(value) => [
                  `${value}%`,
                  "Win Probability",
                ]}
                contentStyle={{
                  background: "#12151c",
                  border: "1px solid #303643",
                  borderRadius: "8px",
                  color: "#f5f7fa",
                }}
              />

              <Bar
                dataKey="probability"
                fill="#e10600"
                radius={[0, 5, 5, 0]}
                barSize={20}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

export default DriverTable;