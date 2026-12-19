class RecordingLLM:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def extract(self, system, user, response_model):
        self.calls.append({"system": system, "user": user, "model": response_model})
        return self.responder(system, user, response_model), {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}


class FakeRetriever:
    def __init__(self, documents, chunk_texts, distances=None, bm25_scores=None):
        self.documents = documents
        self.chunk_texts = chunk_texts
        self.distances = distances or {}
        self.bm25_scores = bm25_scores or {}
        self.calls = []

    def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50):
        self.calls.append({"query": query, "document_ids": document_ids})
        results = []
        for document in self.documents:
            if document_ids is not None and document["document_id"] not in document_ids:
                continue
            text = self.chunk_texts.get(document["document_id"])
            if text is None:
                continue
            results.append(
                {
                    "text": text,
                    "page": 5,
                    "chunk_id": f"{document['document_id']}-c1",
                    "document_id": document["document_id"],
                    "filename": document.get("filename"),
                    "company": document.get("company"),
                    "year": document.get("year"),
                    "type": "content",
                    "context_prefix": "",
                    "distance": self.distances.get(document["document_id"], 0.9),
                    "bm25_score": self.bm25_scores.get(document["document_id"], 20.0),
                    "score": 0.5,
                }
            )
        return results[:top_n]
