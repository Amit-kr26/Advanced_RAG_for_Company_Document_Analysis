import { useEffect, useState } from "react";
import { pageImage } from "../api";
import type { Citation } from "../types";

export interface Source { corpusId: string; version?: number; citation: Citation }

export default function SourcePanel({ source, onClose }: { source: Source; onClose: () => void }) {
  const [image, setImage] = useState<{ url: string; highlighted: boolean } | null>(null);
  const [problem, setProblem] = useState("");
  const { citation, corpusId, version } = source;

  useEffect(() => {
    let url = "";
    let stale = false;
    setImage(null);
    setProblem("");
    pageImage(corpusId, citation.document_id, citation.page ?? 1, citation.quote, version)
      .then((result) => {
        url = result.url;
        if (stale) URL.revokeObjectURL(url);
        else setImage(result);
      })
      .catch((err: Error) => !stale && setProblem(err.message));
    return () => {
      stale = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [citation, corpusId, version]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="source" aria-label="Source page">
      <header>
        <h2>{citation.filename ?? citation.document_id}, page {citation.page}</h2>
        <button onClick={onClose}>Close</button>
      </header>
      {image && !image.highlighted && <p className="note">The quoted text could not be located on the page image.</p>}
      {image && <img src={image.url} alt={`Page ${citation.page} of ${citation.filename}`} />}
      {!image && !problem && <p className="note">Loading page</p>}
      {problem && (
        <>
          <p className="note">{problem}</p>
          <blockquote>{citation.quote}</blockquote>
        </>
      )}
    </aside>
  );
}
