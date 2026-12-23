import { useState, type FormEvent } from "react";
import { ask } from "../api";
import { stageLabel } from "../format";
import type { Corpus, Turn } from "../types";
import AnswerCard from "./AnswerCard";
import type { Source } from "./SourcePanel";

const TYPES = [
  ["auto", "Detect automatically"],
  ["number", "A figure"],
  ["name", "A name"],
  ["names", "A list of names"],
  ["boolean", "Yes or no"],
  ["comparative", "Compare companies"],
  ["agent", "Multi-step research"],
];

function examples(corpus: Corpus): string[] {
  const names = [...new Set(corpus.documents.map((d) => d.company).filter(Boolean))] as string[];
  const year = corpus.documents[0]?.year ?? 2023;
  const list = [`What was total net sales in ${year}?`, "Who is the Chief Executive Officer?"];
  if (names.length > 1) list.push(`Which company had higher revenue in ${year}, "${names[0]}" or "${names[1]}"?`);
  return list;
}

export default function Ask({ corpus, onCite }: { corpus?: Corpus; onCite: (source: Source) => void }) {
  const storageKey = `turns:${corpus?.corpus_id}`;
  const [turns, setTurns] = useState<Turn[]>(() => JSON.parse(sessionStorage.getItem(storageKey) ?? "[]"));
  const [question, setQuestion] = useState("");
  const [schema, setSchema] = useState("auto");
  const [busy, setBusy] = useState(false);

  if (!corpus) {
    return (
      <div className="empty">
        <h2>Add a filing to begin</h2>
        <p>Drop an annual report in the panel on the left. Every answer comes with the page it was read from.</p>
      </div>
    );
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    const turn: Turn = { id: Date.now(), question: text, stages: [] };
    const update = (patch: (t: Turn) => Turn) =>
      setTurns((all) => {
        const next = all.map((t) => (t.id === turn.id ? patch(t) : t));
        sessionStorage.setItem(storageKey, JSON.stringify(next.filter((t) => t.answer || t.error).slice(0, 20)));
        return next;
      });
    setTurns((all) => [turn, ...all]);
    setQuestion("");
    setBusy(true);
    const started = performance.now();
    try {
      const answer = await ask(corpus.corpus_id, text, schema, (stage) => update((t) => ({ ...t, stages: [...t.stages, stage] })));
      update((t) => ({ ...t, answer, seconds: (performance.now() - started) / 1000 }));
    } catch (err) {
      update((t) => ({ ...t, error: (err as Error).message }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="ask">
      <form onSubmit={submit}>
        <label htmlFor="question" className="visually-hidden">Question</label>
        <textarea
          id="question"
          rows={2}
          maxLength={4000}
          placeholder="Ask about these filings"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <div className="controls">
          <label htmlFor="schema">Answer as</label>
          <select id="schema" value={schema} onChange={(e) => setSchema(e.target.value)}>
            {TYPES.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
          <button className="primary" type="submit" disabled={busy || !question.trim()}>Ask</button>
        </div>
      </form>

      {!turns.length && (
        <ul className="examples">
          {examples(corpus).map((text) => <li key={text}><button onClick={() => setQuestion(text)}>{text}</button></li>)}
        </ul>
      )}

      {turns.map((turn) => (
        <article key={turn.id} className="turn" aria-live="polite">
          <h2>{turn.question}</h2>
          {!turn.answer && !turn.error && (
            <ol className="trail">
              {(turn.stages.length ? turn.stages : [{ stage: "retrieve", detail: "" }]).map((s, i) => (
                <li key={i}>{stageLabel(s)}</li>
              ))}
            </ol>
          )}
          {turn.error && <p className="error">{turn.error}</p>}
          {turn.answer && <AnswerCard turn={turn} corpusId={corpus.corpus_id} onCite={onCite} />}
        </article>
      ))}
    </div>
  );
}
