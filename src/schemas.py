from typing import Literal

from pydantic import BaseModel, Field


class EvidenceFields(BaseModel):
    document_id: str = Field(description="Document ID of the cited chunk, exactly as given in the context")
    chunk_id: str = Field(description="Chunk ID of the cited chunk, exactly as given in the context")
    page: int = Field(description="Page number of the cited chunk, exactly as given in the context")
    quote: str = Field(description="Verbatim quote from the cited chunk supporting the answer")
    reasoning_summary: str = Field(description="Brief explanation of why the quoted evidence answers the question")
    currency: str | None = Field(default=None, description="Currency stated in the evidence, such as USD or EUR")
    fiscal_period: str | None = Field(default=None, description="Fiscal period the evidence refers to, such as FY2022")


class NumberExtraction(EvidenceFields):
    status: Literal["answered", "not_found"]
    company: str | None = Field(default=None, description="Company the value belongs to, as stated in the evidence")
    metric: str = Field(description="Metric name exactly as it appears in the evidence")
    value_raw: str | None = Field(default=None, description="Value exactly as written in the evidence")
    value_normalized: str | None = Field(default=None, description="Value converted to a plain number string using the stated scale")
    scale: str | None = Field(default=None, description="Unit scale stated in the evidence, such as units, thousands, millions or billions")
    currency: str | None = Field(default=None, description="Currency stated in the evidence, such as USD or EUR")
    fiscal_period: str | None = Field(default=None, description="Fiscal period the value refers to, such as FY2022")
    final_answer: float | int | Literal["N/A"]


class NameExtraction(EvidenceFields):
    status: Literal["answered", "not_found"]
    final_answer: str


class NamesExtraction(EvidenceFields):
    status: Literal["answered", "not_found"]
    final_answer: list[str] | Literal["N/A"]


class BooleanExtraction(EvidenceFields):
    status: Literal["answered", "not_found"]
    final_answer: bool | Literal["N/A"]
