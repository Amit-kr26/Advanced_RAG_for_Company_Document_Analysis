from typing import Literal

from pydantic import BaseModel, Field

PLANNER_SYSTEM = """You plan retrieval for a multi-hop question over company documents.
Decide whether you already have enough evidence to answer, or which new search queries to run.
Choose action "retrieve" with at most two specific queries when more evidence is needed.
Choose action "answer" when the gathered evidence covers every part of the question.
Queries must target concrete facts (metric, company, year, page), not restate the whole question."""


class AgentStep(BaseModel):
    action: Literal["retrieve", "answer"]
    queries: list[str] = Field(default_factory=list, description="Search queries to run when action is retrieve")
    reasoning: str = Field(description="One sentence on why this step")


class MultiHopAgent:
    def __init__(self, llm, retriever, max_steps=3, per_query_top_n=5, on_query=None):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.llm = llm
        self.retriever = retriever
        self.max_steps = max_steps
        self.per_query_top_n = per_query_top_n
        self.usage = {}
        self.on_query = on_query

    def gather(self, question):
        collected = []
        seen = set()
        executed = []
        for step_index in range(self.max_steps):
            history = "\n".join(executed) if executed else "nothing yet"
            prompt = f"Question: {question}\n\nGathered so far:\n{history}"
            decision, usage = self.llm.extract(PLANNER_SYSTEM, prompt, AgentStep)
            for key, value in (usage or {}).items():
                self.usage[key] = self.usage.get(key, 0) + int(value or 0)
            if decision.action == "answer" or not decision.queries:
                break
            for query in decision.queries[:2]:
                if not isinstance(query, str) or not query.strip():
                    continue
                if self.on_query is not None:
                    self.on_query(query)
                added = []
                for chunk in self.retriever.retrieve(query, top_n=self.per_query_top_n):
                    key = (chunk.get("document_id"), chunk.get("chunk_id"))
                    if key in seen:
                        continue
                    seen.add(key)
                    collected.append(chunk)
                    added.append(chunk)
                preview = "; ".join(str(chunk.get("text", ""))[:200] for chunk in added[:2]) or "no results"
                executed.append(f"step {step_index}: {query} -> {preview}")
        return collected
