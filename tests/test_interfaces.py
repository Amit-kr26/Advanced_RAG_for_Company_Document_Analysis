import inspect

from src.parsing.base import Parser
from src.parsing.pdf import PdfParser
from src.retrieval import VectorRetriever
from src.retrieval.base import Retriever


def test_pdf_parser_conforms_to_parser_protocol():
    assert isinstance(PdfParser(), Parser)


def test_dummy_retriever_conforms_to_protocol():
    class Dummy:
        documents = []

        def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50):
            return []

    assert isinstance(Dummy(), Retriever)


def test_vector_retriever_signature_matches_protocol():
    expected = inspect.signature(Retriever.retrieve)
    actual = inspect.signature(VectorRetriever.retrieve)
    assert list(expected.parameters) == list(actual.parameters)
