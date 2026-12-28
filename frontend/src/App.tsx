import { useCallback, useEffect, useState } from "react";
import { apiKey, listCorpora } from "./api";
import Ask from "./components/Ask";
import Dashboard from "./components/Dashboard";
import Library from "./components/Library";
import SourcePanel, { type Source } from "./components/SourcePanel";
import type { Corpus } from "./types";

export default function App() {
  const [corpora, setCorpora] = useState<Corpus[]>([]);
  const [selected, setSelected] = useState("");
  const [view, setView] = useState<"ask" | "metrics">("ask");
  const [source, setSource] = useState<Source | null>(null);
  const [error, setError] = useState("");
  const [readOnly, setReadOnly] = useState(false);
  // The key field only appears once the server asks for one.
  const [needsKey, setNeedsKey] = useState(() => apiKey() !== "");

  const refresh = useCallback(async (preferred?: string) => {
    try {
      const { corpora: next, read_only } = await listCorpora();
      setCorpora(next);
      setReadOnly(read_only);
      setError("");
      setSelected((current) => {
        const wanted = preferred ?? current;
        return next.some((c) => c.corpus_id === wanted) ? wanted : (next.at(-1)?.corpus_id ?? "");
      });
    } catch (err) {
      const { message } = err as Error;
      setError(message);
      if (message.includes("API key")) setNeedsKey(true);
    }
  }, []);

  useEffect(() => void refresh(), [refresh]);
  useEffect(() => setSource(null), [selected, view]);

  const toggleTheme = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
  };

  const corpus = corpora.find((c) => c.corpus_id === selected);

  return (
    <div className={source ? "shell with-source" : "shell"}>
      <header className="brand">
        <h1>Company Document Analysis</h1>
        <nav aria-label="Views">
          <button aria-current={view === "ask" ? "page" : undefined} onClick={() => setView("ask")}>Ask</button>
          <button aria-current={view === "metrics" ? "page" : undefined} onClick={() => setView("metrics")}>Performance</button>
        </nav>
      </header>
      <Library corpora={corpora} selected={selected} readOnly={readOnly} onSelect={setSelected} onChanged={refresh} />
      <footer className="foot">
        <a href="https://github.com/Amit-kr26/Advanced_RAG_for_Company_Document_Analysis">Source code</a>
        <button onClick={toggleTheme}>Switch theme</button>
        {needsKey && (
          <details className="key">
            <summary>API key</summary>
            <input
              type="password"
              autoComplete="off"
              aria-label="API key"
              placeholder="Only if the server requires one"
              defaultValue={apiKey()}
              onChange={(e) => sessionStorage.setItem("apiKey", e.target.value.trim())}
              onBlur={() => void refresh()}
            />
          </details>
        )}
      </footer>
      <main>
        {error && <p className="banner" role="alert">{error}</p>}
        {view === "metrics" ? <Dashboard /> : <Ask key={selected} corpus={corpus} onCite={setSource} />}
      </main>
      {source && <SourcePanel source={source} onClose={() => setSource(null)} />}
    </div>
  );
}
