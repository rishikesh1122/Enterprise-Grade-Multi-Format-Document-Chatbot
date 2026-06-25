import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { HealthResponse } from "../types";

export function Header() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const check = () => {
      api.health()
        .then((data) => {
          setHealth(data);
          setError(false);
        })
        .catch(() => setError(true));
    };
    check();
    const interval = setInterval(check, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <header className="header">
      <div className="brand">
        <div className="logo">RAG</div>
        <div>
          <div className="title">Document Chatbot</div>
          <div className="subtitle">Multi-format RAG · PDF · DOCX · XLSX</div>
        </div>
      </div>
      <div className="status-group">
        <div className="status-badge">
          <span
            className={`status-dot ${error ? "error" : health ? "healthy" : ""}`}
          />
          {error ? "API offline" : health?.status ?? "Connecting…"}
        </div>
        {health && <span className="version">v{health.version}</span>}
      </div>
    </header>
  );
}
