from typing import Protocol, runtime_checkable


@runtime_checkable
class Retriever(Protocol):
    documents: list

    def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50) -> list: ...
