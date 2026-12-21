import { useState } from "react";
import "./App.css";

import Navbar from "./components/Navbar";

import Dashboard from "./pages/Dashboard";
import RaceReplay from "./pages/RaceReplay";
import Analytics from "./pages/Analytics";
import Drivers from "./pages/Drivers";


function App() {
  const [activePage, setActivePage] = useState("dashboard");

  const renderPage = () => {
    switch (activePage) {
      case "replay":
        return <RaceReplay />;

      case "analytics":
        return <Analytics />;

      case "drivers":
        return <Drivers />;

      case "dashboard":
      default:
        return <Dashboard />;
    }
  };

  return (
    <div className="app">
      <Navbar
        activePage={activePage}
        setActivePage={setActivePage}
      />

      {renderPage()}
    </div>
  );
}

export default App;