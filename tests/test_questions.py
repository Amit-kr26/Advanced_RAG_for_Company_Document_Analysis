import pytest
from fakes import FakeRetriever, RecordingLLM

from src.question_rules import named_documents
from src.questions_processing import QuestionsProcessor, infer_schema
from src.schemas import NumberExtraction


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What was Apple's revenue in 2022?", "number"),
        ('Which company had higher revenue in 2022, "Apple" or "Microsoft"?', "comparative"),
        ("Which company had the lowest total assets?", "comparative"),
        ("Compare revenue of Apple and Microsoft", "comparative"),
        ("Is Apple profitable?", "boolean"),
        ("Who was CEO of Apple in 2022?", "name"),
        ("List the names of Apple's executives", "names"),
        ("Can you list the names of Acme directors?", "names"),
        ("How many products did Apple list in 2022?", "number"),
        ("Where is Acme headquartered?", "name"),
    ],
)
def test_infer_schema(question, expected):
    assert infer_schema(question) == expected


def make_processor(settings, documents, llm, **retriever_kwargs):
    chunk_texts = {
        doc["document_id"]: f"{doc['company']} revenue was ${100 if doc['company'] == 'Apple' else 200} million in 2022."
        for doc in documents
    }
    retriever = FakeRetriever(documents, chunk_texts, **retriever_kwargs)
    return QuestionsProcessor(settings, retriever, llm), retriever


def number_responder(system, user, response_model):
    is_apple = "apple1" in user
    document_id = "apple1" if is_apple else "msft1"
    quote = "Apple revenue was $100 million in 2022." if is_apple else "Microsoft revenue was $200 million in 2022."
    return NumberExtraction(
        status="answered",
        document_id=document_id,
        chunk_id=f"{document_id}-c1",
        page=5,
        quote=quote,
        reasoning_summary="found",
        company="Apple" if is_apple else "Microsoft",
        metric="revenue",
        value_raw="$100 million" if is_apple else "$200 million",
        value_normalized="100000000" if is_apple else "200000000",
        scale="millions",
        currency="USD",
        fiscal_period="FY2022",
        final_answer=100000000 if is_apple else 200000000,
    )


def test_comparative_returns_verified_winner(settings, documents):
    processor, retriever = make_processor(settings, documents, RecordingLLM(number_responder))
    result = processor.process_question('Which company had higher revenue in 2022, "Apple" or "Microsoft"?', "comparative")
    assert result["status"] == "answered"
    assert result["final_answer"] == "Microsoft"
    assert result["comparative"]["winner"] == "Microsoft"
    assert result["comparative"]["comparison_complete"] is True
    values = {entry["company"]: entry["value"] for entry in result["comparative"]["companies"]}
    assert values == {"Apple": "100000000", "Microsoft": "200000000"}
    assert all(call["document_ids"] for call in retriever.calls)


def test_comparative_lowest_direction(settings, documents):
    processor, _ = make_processor(settings, documents, RecordingLLM(number_responder))
    result = processor.process_question('Which company had lower revenue in 2022, "Apple" or "Microsoft"?', "comparative")
    assert result["final_answer"] == "Apple"


def test_comparative_ambiguous_direction(settings, documents):
    processor, _ = make_processor(settings, documents, RecordingLLM(number_responder))
    result = processor.process_question('Compare revenue of "Apple" and "Microsoft"', "comparative")
    assert result["status"] == "invalid_evidence"
    assert "ambiguous_direction" in result["verification"]["issues"]


def test_comparative_tie_is_not_forced(settings, documents):
    texts = {doc["document_id"]: f"{doc['company']} revenue was $100 million in 2022." for doc in documents}

    def tie_responder(system, user, response_model):
        is_apple = "apple1" in user
        document_id = "apple1" if is_apple else "msft1"
        company = "Apple" if is_apple else "Microsoft"
        return NumberExtraction(
            status="answered",
            document_id=document_id,
            chunk_id=f"{document_id}-c1",
            page=5,
            quote=f"{company} revenue was $100 million in 2022.",
            reasoning_summary="found",
            company=company,
            metric="revenue",
            value_raw="$100 million",
            value_normalized="100000000",
            scale="millions",
            currency="USD",
            fiscal_period="FY2022",
            final_answer=100000000,
        )

    retriever = FakeRetriever(documents, texts)
    processor = QuestionsProcessor(settings, retriever, RecordingLLM(tie_responder))
    result = processor.process_question('Which company had higher revenue in 2022, "Apple" or "Microsoft"?', "comparative")
    assert result["status"] == "invalid_evidence"
    assert "tied_values" in result["verification"]["issues"]


def test_comparative_partial_when_one_company_missing(settings, documents):
    def partial_responder(system, user, response_model):
        extraction = number_responder(system, user, response_model)
        if "msft1" in user:
            return extraction.model_copy(update={"status": "not_found", "final_answer": "N/A"})
        return extraction

    processor, _ = make_processor(settings, documents, RecordingLLM(partial_responder))
    result = processor.process_question('Which company had higher revenue in 2022, "Apple" or "Microsoft"?', "comparative")
    assert result["status"] == "partial"
    assert result["final_answer"] == "Apple"


def test_comparative_currency_mismatch_is_rejected(settings, documents):
    def mixed_currency(system, user, response_model):
        extraction = number_responder(system, user, response_model)
        if "msft1" in user:
            return extraction.model_copy(update={"currency": "EUR"})
        return extraction

    processor, _ = make_processor(settings, documents, RecordingLLM(mixed_currency))
    result = processor.process_question('Which company had higher revenue in 2022, "Apple" or "Microsoft"?', "comparative")
    assert result["status"] == "invalid_evidence"
    assert "currency_mismatch_across_companies" in result["verification"]["issues"]


def test_single_number_answer(settings, documents):
    processor, _ = make_processor(settings, documents, RecordingLLM(number_responder))
    result = processor.process_question("What was Apple's revenue in 2022?", "number")
    assert result["status"] == "answered"
    assert result["final_answer"] == 100000000


def test_single_answer_gate_rejects_weak_evidence(settings, documents):
    llm = RecordingLLM(number_responder)
    processor, _ = make_processor(settings, documents, llm, distances={"apple1": 0.01, "msft1": 0.01}, bm25_scores={"apple1": 0.0, "msft1": 0.0})
    result = processor.process_question("What was Apple's revenue in 2022?", "number")
    assert result["status"] == "not_found"
    assert llm.calls == []


def test_unknown_schema_rejected(settings, documents):
    processor, _ = make_processor(settings, documents, RecordingLLM(number_responder))
    with pytest.raises(ValueError):
        processor.process_question("Anything?", "bogus")


def test_questions_naming_a_company_search_only_its_documents():
    documents = [{"document_id": "a", "company": "Apple"}, {"document_id": "t", "company": "Tesla"}]
    assert named_documents("What was Apple's net income?", documents) == ["a"]
    assert named_documents("Compare Apple and Tesla revenue", documents) == ["a", "t"]
    assert named_documents("How big is the pineapple market?", documents) is None
