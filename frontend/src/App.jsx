import { useEffect, useState } from "react";
import "./App.css";

import Navbar from "./components/Navbar";

import Dashboard from "./pages/Dashboard";
import RaceReplay from "./pages/RaceReplay";
import Analytics from "./pages/Analytics";
import Drivers from "./pages/Drivers";

function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [visitedPages, setVisitedPages] = useState(["dashboard"]);

  useEffect(() => {
    setVisitedPages((previous) =>
      previous.includes(activePage)
        ? previous
        : [...previous, activePage]
    );
  }, [activePage]);

  return (
    <div className="app">
      <Navbar
        activePage={activePage}
        setActivePage={setActivePage}
      />

      {visitedPages.includes("dashboard") && (
        <div style={{ display: activePage === "dashboard" ? "block" : "none" }}>
          <Dashboard />
        </div>
      )}

      {visitedPages.includes("replay") && (
        <div style={{ display: activePage === "replay" ? "block" : "none" }}>
          <RaceReplay />
        </div>
      )}

      {visitedPages.includes("analytics") && (
        <div style={{ display: activePage === "analytics" ? "block" : "none" }}>
          <Analytics />
        </div>
      )}

      {visitedPages.includes("drivers") && (
        <div style={{ display: activePage === "drivers" ? "block" : "none" }}>
          <Drivers active={activePage === "drivers"} />
        </div>
      )}
    </div>
  );
}

export default App;
