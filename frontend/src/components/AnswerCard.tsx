import { formatValue, magnitude, readable, stageLabel } from "../format";
import type { Turn } from "../types";
import BarChart from "./BarChart";
import type { Source } from "./SourcePanel";

const VERDICTS = {
  answered: ["good", "Verified against source"],
  partial: ["warn", "Partly verified"],
  not_found: ["muted", "Not found in these filings"],
  invalid_evidence: ["bad", "Evidence did not check out"],
} as const;

export default function AnswerCard({ turn, corpusId, onCite }: { turn: Turn; corpusId: string; onCite: (s: Source) => void }) {
  const answer = turn.answer!;
  const [tone, verdict] = VERDICTS[answer.status] ?? ["muted", answer.status];
  const companies = answer.comparative?.companies ?? [];
  // Two figures can come from the same table row; show that row once.
  const citations = [...new Map(answer.citations.map((c) => [`${c.document_id} ${c.page} ${c.quote}`, c])).values()];
  const bars = companies
    .filter((c) => c.status === "answered" && c.value !== null)
    .map((c) => ({ label: c.company, value: Number(c.value), highlight: c.company === answer.comparative?.winner }));

  return (
    <>
      {answer.interpreted_as && <p className="note">Read as: {answer.interpreted_as}</p>}
      <p className="value">{formatValue(answer.final_answer)}{answer.calculation?.unit === "percent" && "%"}</p>
      {magnitude(answer.final_answer) && <p className="magnitude">{magnitude(answer.final_answer)}</p>}
      <p className={`verdict ${tone}`}>{verdict}</p>
      {answer.reasoning_summary && <p className="reasoning">{answer.reasoning_summary}</p>}
      {answer.calculation && (
        <div className="scroll">
          <table>
            <tbody>
              {answer.calculation.operands.map((o) => (
                <tr key={o.question}><td>{o.question}</td><td className="num">{formatValue(o.value)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {bars.length > 1 && <BarChart bars={bars} label="Compared values" />}
      {companies.length > 0 && (
        <div className="scroll">
          <table>
            <thead><tr><th>Company</th><th>Value</th><th>Currency</th><th>Period</th><th>Note</th></tr></thead>
            <tbody>
              {companies.map((c) => (
                <tr key={c.company}>
                  <td>{c.company}</td>
                  <td className="num">{c.value === null ? "none" : formatValue(Number(c.value))}</td>
                  <td>{c.currency ?? ""}</td>
                  <td>{c.fiscal_period ?? ""}</td>
                  <td>{c.reason?.replaceAll("_", " ") ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {citations.length > 0 && (
        <ul className="citations">
          {citations.map((c, i) => (
            <li key={i}>
              <button
                disabled={c.page === null}
                onClick={() => onCite({ corpusId, version: answer.corpus_version, citation: c })}
              >
                <blockquote><mark>{readable(c.quote)}</mark></blockquote>
                <span>{c.filename ?? c.document_id}, page {c.page ?? "unknown"}</span>
                {c.page !== null && <b>Open the page</b>}
              </button>
            </li>
          ))}
        </ul>
      )}
      {answer.verification && !answer.verification.passed && answer.verification.issues.length > 0 && (
        <p className="error">{answer.verification.issues.join("; ").replaceAll("_", " ")}</p>
      )}
      <details className="how">
        <summary>How this was answered</summary>
        <ol className="trail">{turn.stages.map((s, i) => <li key={i}>{stageLabel(s)}</li>)}</ol>
        <p>
          {[
            turn.seconds !== undefined && `${turn.seconds.toFixed(1)} seconds`,
            answer.usage?.total_tokens ? `${answer.usage.total_tokens.toLocaleString()} tokens` : "no model tokens",
            answer.cached && "served from cache",
            answer.corrected && "found on the second search",
          ].filter(Boolean).join(", ")}
        </p>
      </details>
    </>
  );
}
