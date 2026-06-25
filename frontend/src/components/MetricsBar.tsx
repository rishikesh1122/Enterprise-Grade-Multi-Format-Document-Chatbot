import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { MetricsResponse } from "../types";

export function MetricsBar() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);

  const load = useCallback(() => {
    api.metrics()
      .then(setMetrics)
      .catch(() => setMetrics(null));
  }, []);

  useEffect(() => {
    load();
    const interval = setInterval(load, 30000);
    return () => clearInterval(interval);
  }, [load]);

  if (!metrics) return null;

  return (
    <div className="metrics-bar">
      <span>
        Queries: <strong>{metrics.total_queries}</strong>
      </span>
      <span>
        Docs: <strong>{metrics.total_documents}</strong>
      </span>
      <span>
        Avg latency: <strong>{metrics.avg_latency_ms.toFixed(0)}ms</strong>
      </span>
      <span>
        Cache hit: <strong>{(metrics.cache_hit_rate * 100).toFixed(0)}%</strong>
      </span>
      <span>
        Est. cost: <strong>${metrics.estimated_cost_usd.toFixed(4)}</strong>
      </span>
      <button className="refresh-btn" onClick={load}>↻ refresh</button>
    </div>
  );
}
