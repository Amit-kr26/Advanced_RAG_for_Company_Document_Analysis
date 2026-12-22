RRF_K = 60


def fuse(runs, top_n):
    """Reciprocal rank fusion of ranked chunk lists; keeps each chunk's best relevance signals."""
    scores = {}
    best = {}
    for run in runs:
        for rank, chunk in enumerate(run):
            key = (chunk.get("document_id"), chunk.get("chunk_id"))
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
            if key not in best:
                best[key] = dict(chunk)
                continue
            for signal in ("distance", "bm25_score"):
                values = [value for value in (best[key].get(signal), chunk.get(signal)) if value is not None]
                best[key][signal] = max(values) if values else None
    ordered = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [{**best[key], "score": scores[key]} for key in ordered]
