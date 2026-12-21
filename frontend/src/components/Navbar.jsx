function Navbar({ activePage, setActivePage }) {
  const navigation = [
    {
      id: "dashboard",
      label: "Dashboard",
      icon: "📊",
    },
    {
      id: "replay",
      label: "Race Replay",
      icon: "🏎️",
    },
    {
      id: "analytics",
      label: "Analytics",
      icon: "📈",
    },
    {
      id: "drivers",
      label: "Drivers",
      icon: "👤",
    },
  ];

  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <span className="navbar-logo">🏁</span>

        <div>
          <h2>F1 Analytics</h2>
          <span>Prediction System</span>
        </div>
      </div>

      <div className="navbar-links">
        {navigation.map((item) => (
          <button
            key={item.id}
            className={`nav-link ${
              activePage === item.id ? "active" : ""
            }`}
            onClick={() => setActivePage(item.id)}
          >
            <span>{item.icon}</span>
            {item.label}
          </button>
        ))}
      </div>

      <div className="navbar-status">
        <span className="navbar-status-dot"></span>
        <span>Online</span>
      </div>
    </nav>
  );
}

export default Navbar;