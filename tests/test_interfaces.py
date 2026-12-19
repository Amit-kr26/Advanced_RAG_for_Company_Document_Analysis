import inspect

from src.parsing.base import Parser
from src.parsing.pdf import PdfParser
from src.retrieval import VectorRetriever
from src.retrieval.base import Retriever


def test_pdf_parser_conforms_to_parser_protocol():
    assert isinstance(PdfParser(), Parser)


def test_object_without_parse_is_not_parser():
    class Incomplete:
        name = "x"

    assert not isinstance(Incomplete(), Parser)


def test_vector_retriever_signature_matches_protocol():
    expected = inspect.signature(Retriever.retrieve)
    actual = inspect.signature(VectorRetriever.retrieve)
    assert list(expected.parameters) == list(actual.parameters)
    for name, parameter in expected.parameters.items():
        assert actual.parameters[name].kind == parameter.kind
        assert actual.parameters[name].default == parameter.default
