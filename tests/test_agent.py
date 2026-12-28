from src.agent import AgentStep, MultiHopAgent
from src.schemas import NumberExtraction


class ScriptedLLM:
    def __init__(self, steps, extractions=None):
        self.steps = list(steps)
        self.extractions = list(extractions or [])
        self.calls = []

    def extract(self, system, user, response_model):
        self.calls.append({"system": system, "user": user, "model": response_model})
        if response_model is AgentStep:
            return self.steps.pop(0), {}
        return self.extractions.pop(0), {}


class FakeRetriever:
    def __init__(self, documents, chunk_texts):
        self.documents = documents
        self.chunk_texts = chunk_texts
        self.calls = []

    def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50):
        self.calls.append(query)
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
                    "context_prefix": "",
                    "distance": 0.9,
                    "bm25_score": 20.0,
                    "score": 0.5,
                }
            )
        return results[:top_n]


def test_gather_runs_queries_and_dedupes(documents):
    llm = ScriptedLLM(
        [
            AgentStep(action="retrieve", queries=["apple revenue", "msft revenue"], reasoning="need both"),
            AgentStep(action="answer", queries=[], reasoning="enough"),
        ]
    )
    retriever = FakeRetriever(documents, {"apple1": "Apple revenue 100", "msft1": "Microsoft revenue 200"})
    agent = MultiHopAgent(llm, retriever)
    chunks = agent.gather("Which company had more revenue?")
    assert retriever.calls == ["apple revenue", "msft revenue"]
    assert [chunk["document_id"] for chunk in chunks] == ["apple1", "msft1"]
    assert len(llm.calls) == 2


def test_gather_respects_max_steps(documents):
    llm = ScriptedLLM([AgentStep(action="retrieve", queries=[f"q{i}"], reasoning="more") for i in range(5)])
    retriever = FakeRetriever(documents, {"apple1": "Apple revenue 100"})
    agent = MultiHopAgent(llm, retriever, max_steps=2)
    agent.gather("question")
    assert len(llm.calls) == 2


def test_gather_dedupes_across_steps(documents):
    llm = ScriptedLLM(
        [
            AgentStep(action="retrieve", queries=["q1"], reasoning="a"),
            AgentStep(action="retrieve", queries=["q2"], reasoning="b"),
            AgentStep(action="answer", queries=[], reasoning="done"),
        ]
    )
    retriever = FakeRetriever(documents, {"apple1": "Apple revenue 100"})
    chunks = MultiHopAgent(llm, retriever).gather("question")
    assert len(chunks) == 1


def test_invalid_max_steps():
    try:
        MultiHopAgent(object(), object(), max_steps=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_agentic_answer_path(settings, documents):
    from src.questions_processing import QuestionsProcessor

    extraction = NumberExtraction(
        status="answered",
        document_id="apple1",
        chunk_id="apple1-c1",
        page=5,
        quote="Apple revenue 100",
        reasoning_summary="found",
        company="Apple",
        metric="revenue",
        value_raw="100",
        value_normalized="100",
        scale=None,
        currency=None,
        fiscal_period=None,
        final_answer=100,
    )
    llm = ScriptedLLM(
        [
            AgentStep(action="retrieve", queries=["apple revenue"], reasoning="search"),
            AgentStep(action="answer", queries=[], reasoning="enough"),
        ],
        [extraction],
    )
    retriever = FakeRetriever(documents, {"apple1": "Apple revenue 100"})
    processor = QuestionsProcessor(settings, retriever, llm)
    result = processor.process_question("What was Apple revenue?", "agent")
    assert result["path"] == "agent"
    assert result["status"] == "answered"
    assert result["final_answer"] == 100
    assert retriever.calls == ["apple revenue"]


def test_agentic_no_evidence(settings, documents):
    from src.questions_processing import QuestionsProcessor

    llm = ScriptedLLM([AgentStep(action="retrieve", queries=["nothing"], reasoning="search") for _ in range(3)])
    retriever = FakeRetriever(documents, {})
    processor = QuestionsProcessor(settings, retriever, llm)
    result = processor.process_question("What was Apple revenue?", "agent")
    assert result["path"] == "agent"
    assert result["status"] == "not_found"
    assert result["final_answer"] == "N/A"


def test_agentic_comparative_delegates_to_comparative(settings, documents):
    from src.questions_processing import QuestionsProcessor

    def extraction(document_id, company, value, quote):
        return NumberExtraction(
            status="answered",
            document_id=document_id,
            chunk_id=f"{document_id}-c1",
            page=5,
            quote=quote,
            reasoning_summary="found",
            company=company,
            metric="revenue",
            value_raw=str(value),
            value_normalized=str(value),
            scale=None,
            currency=None,
            fiscal_period=None,
            final_answer=value,
        )

    llm = ScriptedLLM(
        [
            AgentStep(action="retrieve", queries=["revenue"], reasoning="search"),
            AgentStep(action="answer", queries=[], reasoning="done"),
        ],
        [
            extraction("apple1", "Apple", 100, "Apple revenue 100"),
            extraction("msft1", "Microsoft", 200, "Microsoft revenue 200"),
        ],
    )
    retriever = FakeRetriever(documents, {"apple1": "Apple revenue 100", "msft1": "Microsoft revenue 200"})
    processor = QuestionsProcessor(settings, retriever, llm)
    result = processor.process_question('Which company had higher revenue, "Apple" or "Microsoft"?', "agent")
    assert result["schema"] == "comparative"
    assert result["final_answer"] == "Microsoft"
    assert result["comparative"]["comparison_complete"] is True
