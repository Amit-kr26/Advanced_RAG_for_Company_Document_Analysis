"""LLM query planning: decomposition for multi-query retrieval, and rewriting for corrective retry."""

from pydantic import BaseModel, Field

from src.retrieval.fusion import fuse

DECOMPOSE_SYSTEM = (
    "You write search queries for a financial document index. Split the question into at most three "
    "short queries, one per distinct fact, metric, company or year. Use the wording filings use "
    "(for example 'net sales' for revenue). Do not answer the question."
)
REWRITE_SYSTEM = (
    "A search over company filings did not produce verifiable evidence. Rewrite the question as one "
    "better search query using synonyms and the line-item wording found in financial statements. "
    "Keep company names and years. Do not answer the question."
)


class QueryPlan(BaseModel):
    queries: list[str] = Field(description="At most three search queries")


class RewrittenQuery(BaseModel):
    query: str = Field(description="One improved search query")


def decompose(llm, question):
    plan, usage = llm.extract(DECOMPOSE_SYSTEM, f"Question: {question}", QueryPlan)
    queries = [query.strip() for query in plan.queries[:3] if query.strip()]
    return queries, usage


def rewrite(llm, question):
    rewritten, usage = llm.extract(REWRITE_SYSTEM, f"Question: {question}", RewrittenQuery)
    return rewritten.query.strip(), usage


def multi_query_retrieve(retriever, queries, top_n, document_ids=None):
    runs = [retriever.retrieve(query, top_n=top_n, document_ids=document_ids) for query in queries]
    return fuse(runs, top_n)
