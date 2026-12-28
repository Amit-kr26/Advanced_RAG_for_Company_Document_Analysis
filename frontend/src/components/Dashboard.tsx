import { useEffect, useState } from "react";
import { getMetrics } from "../api";
import { compact, duration } from "../format";
import type { Metrics } from "../types";
import BarChart from "./BarChart";

const toBars = (values: Record<string, number>) =>
  Object.entries(values)
    .map(([label, value]) => ({ label: label.replaceAll("_", " "), value }))
    .sort((a, b) => b.value - a.value);

export default function Dashboard() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getMetrics().then(setMetrics).catch((err: Error) => setError(err.message));
  }, []);

  if (error) return <p className="error">{error}</p>;
  if (!metrics) return <p className="note">Loading</p>;
  if (!metrics.total) {
    return <div className="empty"><h2>No answers yet</h2><p>Ask a question and its timing and token use appear here.</p></div>;
  }
  const figures = [
    ["Questions answered", metrics.total.toLocaleString()],
    ["Passed verification", `${Math.round(metrics.verified_rate * 100)}%`],
    ["Typical response", duration(metrics.p50_latency_ms)],
    ["Slowest 5% over", duration(metrics.p95_latency_ms)],
    ["Tokens used", compact(metrics.input_tokens + metrics.output_tokens)],
    ["From cache", `${Math.round(metrics.cache_rate * 100)}%`],
  ];
  return (
    <div className="dashboard">
      <dl>{figures.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
      <h2>Outcomes</h2>
      <BarChart bars={toBars(metrics.by_status)} label="Answers by outcome" />
      <h2>Answering route</h2>
      <BarChart bars={toBars(metrics.by_path)} label="Answers by route" />
      {Object.keys(metrics.stage_ms).length > 0 && (
        <>
          <h2>Average time per step</h2>
          <BarChart bars={toBars(metrics.stage_ms)} label="Average time per step" format={duration} />
        </>
      )}
    </div>
  );
}
