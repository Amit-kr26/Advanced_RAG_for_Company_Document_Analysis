import { useState, type FormEvent } from "react";
import { ask } from "../api";
import { stageLabel } from "../format";
import type { Corpus, Example, Turn } from "../types";
import AnswerCard from "./AnswerCard";
import Overview from "./Overview";
import type { Source } from "./SourcePanel";

const TYPES = [
  ["auto", "Detect automatically"],
  ["number", "A figure"],
  ["name", "A name"],
  ["names", "A list of names"],
  ["boolean", "Yes or no"],
  ["comparative", "Compare companies"],
  ["calculation", "Growth or ratio"],
  ["agent", "Multi-step research"],
];

// Collections built in the browser have no curated examples, so offer generic ones.
function examplesFor(corpus: Corpus): Example[] {
  if (corpus.examples?.length) return corpus.examples;
  const first = corpus.documents[0];
  const about = first?.company ? ` of ${first.company}` : "";
  return [`What was the total revenue${about}?`, `Who is the auditor${about}?`].map((question) => ({ question, instant: false }));
}

function heading({ documents }: Corpus): string {
  const pages = documents.reduce((total, d) => total + (d.pages ?? 1), 0);
  return `${documents.length} ${documents.length === 1 ? "document" : "documents"}, ${pages.toLocaleString("en-US")} pages`;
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

  const run = async (text: string, kind: string) => {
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
      // Oldest first; a follow-up such as "and in 2022?" is read against these.
      const history = turns.filter((t) => t.answer).slice(0, 3).map((t) => t.answer!.interpreted_as ?? t.question).reverse();
      const answer = await ask(corpus.corpus_id, text, kind, history, (stage) => update((t) => ({ ...t, stages: [...t.stages, stage] })));
      update((t) => ({ ...t, answer, seconds: (performance.now() - started) / 1000 }));
    } catch (err) {
      update((t) => ({ ...t, error: (err as Error).message }));
    } finally {
      setBusy(false);
    }
  };

  const others = examplesFor(corpus).filter((e) => !e.instant && !turns.some((t) => t.question === e.question));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void run(question.trim(), schema);
  };

  return (
    <div className="ask">
      {!turns.length && (
        <div className="intro">
          <h2>{heading(corpus)}</h2>
          <p>Ask a question in plain words. Every answer links to the page it was read from.</p>
        </div>
      )}
      <form onSubmit={submit}>
        <label htmlFor="question" className="visually-hidden">Question</label>
        <textarea
          id="question"
          rows={2}
          maxLength={4000}
          placeholder="Ask about these documents"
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

      {!turns.length && <Overview corpus={corpus} disabled={busy} onAsk={(text) => void run(text, "auto")} />}
      {others.length > 0 && (
        <section className="examples" aria-label="Example questions">
          <h3>Questions to try <span>these use the language model, so they take longer</span></h3>
          <ul>
            {others.map((e) => (
              <li key={e.question}>
                <button disabled={busy} onClick={() => void run(e.question, "auto")}>{e.question}</button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
