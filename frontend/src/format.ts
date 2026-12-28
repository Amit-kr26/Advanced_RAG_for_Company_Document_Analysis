import type { Answer, Stage } from "./types";

export function formatValue(value: Answer["final_answer"] | string | null | undefined): string {
  if (value === null || value === undefined || value === "N/A") return "No verified answer";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "number") return value.toLocaleString("en-US", { maximumFractionDigits: 6 });
  return value;
}

/** "96.9 billion" under a long figure, so it can be read at a glance. */
/** A quoted table row without its Markdown pipes. */
export function readable(quote: string): string {
  return quote.replace(/^[ \t]*\||\|[ \t]*$/gm, "").replace(/[ \t]*\|[ \t]*/g, "   ").trim();
}

export function magnitude(value: unknown): string {
  if (typeof value !== "number" || Math.abs(value) < 1e6) return "";
  return new Intl.NumberFormat("en-US", { notation: "compact", compactDisplay: "long", maximumFractionDigits: 1 }).format(value);
}

export function compact(value: number): string {
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

export function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

const STAGE_LABELS: Record<string, string> = {
  plan: "Breaking the question down",
  retrieve: "Searching the filings",
  rerank: "Ranking passages",
  hop: "Following a lead",
  facts: "Read directly from a table",
  extract: "Reading the evidence",
  verify: "Checking the quote and figures",
  retry: "Trying a different search",
};

export function stageLabel({ stage, detail }: Stage): string {
  const label = STAGE_LABELS[stage] ?? stage;
  return detail ? `${label}: ${detail}` : label;
}
