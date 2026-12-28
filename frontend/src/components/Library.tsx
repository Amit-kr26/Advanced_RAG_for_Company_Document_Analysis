import { useState, type DragEvent } from "react";
import { deleteCorpus, getJob, upload } from "../api";
import type { Corpus } from "../types";

const STAGES = ["queued", "parsing", "merging", "chunking", "embedding", "ready"];
const ACCEPT = [".pdf", ".csv", ".docx", ".html", ".htm"];

interface Props {
  corpora: Corpus[];
  selected: string;
  readOnly: boolean;
  onSelect: (id: string) => void;
  onChanged: (preferred?: string) => Promise<void>;
}

export default function Library({ corpora, selected, readOnly, onSelect, onChanged }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [stage, setStage] = useState("");
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const corpus = corpora.find((c) => c.corpus_id === selected);
  const busy = stage !== "";

  const pick = (list: FileList | null) => {
    const all = Array.from(list ?? []);
    const ok = all.filter((f) => ACCEPT.some((ext) => f.name.toLowerCase().endsWith(ext)));
    setError(ok.length === all.length ? "" : "Only PDF, CSV, DOCX and HTML files can be added.");
    setFiles(ok);
  };

  const submit = async (corpusId?: string) => {
    setError("");
    setStage("queued");
    try {
      const created = await upload(files, corpusId);
      for (;;) {
        const job = await getJob(created.job_id);
        if (job.status === "failed") throw new Error(job.error ?? "Processing failed");
        if (job.status === "ready") break;
        setStage(job.stage);
        await new Promise((resolve) => setTimeout(resolve, 2000));
      }
      setFiles([]);
      await onChanged(created.corpus_id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStage("");
    }
  };

  const remove = async () => {
    if (!corpus || !confirm("Delete this collection and all of its versions?")) return;
    try {
      await deleteCorpus(corpus.corpus_id);
      await onChanged();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const drop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    pick(event.dataTransfer.files);
  };

  return (
    <aside className="library" aria-label="Documents">
      <label htmlFor="corpus">Collection</label>
      <select id="corpus" value={selected} onChange={(e) => onSelect(e.target.value)} disabled={!corpora.length}>
        {!corpora.length && <option value="">None yet</option>}
        {corpora.map((c) => (
          <option key={c.corpus_id} value={c.corpus_id}>
            {c.documents.length > 2
              ? `${c.documents.length} filings`
              : c.documents.map((d) => d.company ?? d.filename).join(", ")}
            {c.version > 1 ? ` (v${c.version})` : ""}
          </option>
        ))}
      </select>
      {corpus && (
        <ul className="docs">
          {corpus.documents.map((d) => (
            <li key={d.document_id}>
              <strong>{d.company ?? d.filename}</strong>
              <span title={d.filename}>
                {d.year ? `FY${d.year} annual report, ` : ""}
                {d.pages ?? 1} {d.pages === 1 ? "page" : "pages"}
              </span>
            </li>
          ))}
        </ul>
      )}

      {readOnly ? (
        <p className="note">
          This is a read-only demo. The filings are public annual reports; run the project yourself to add your own.
        </p>
      ) : (
        <details className="add" open={busy || !corpora.length || undefined}>
          <summary>Add or remove filings</summary>
          <label
            className={dragging ? "drop dragging" : "drop"}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={drop}
          >
            <span>Drop filings here, or choose files</span>
            <input type="file" multiple accept={ACCEPT.join(",")} onChange={(e) => pick(e.target.files)} />
          </label>
          {files.length > 0 && (
            <ul className="pending">{files.map((f) => <li key={f.name}>{f.name}</li>)}</ul>
          )}
          <button className="primary" disabled={busy || !files.length} onClick={() => void submit()}>Create collection</button>
          {corpus && (
            <button disabled={busy || !files.length} onClick={() => void submit(corpus.corpus_id)}>Add to this collection</button>
          )}
          {busy && (
            <ol className="progress" aria-live="polite">
              {STAGES.slice(1).map((name, index) => {
                const current = STAGES.indexOf(stage) - 1;
                return (
                  <li key={name} className={index < current ? "done" : index === current ? "active" : ""}>{name}</li>
                );
              })}
            </ol>
          )}
          {error && <p className="error" role="alert">{error}</p>}
          {corpus && <button className="danger" disabled={busy} onClick={() => void remove()}>Delete collection</button>}
        </details>
      )}
    </aside>
  );
}
