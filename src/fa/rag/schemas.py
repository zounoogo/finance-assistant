"""Data exchanged by the RAG pipeline: what the model must return and what the caller gets."""

from pydantic import BaseModel, ConfigDict, Field


class LLMAnswer(BaseModel):
    """The JSON asked to the generator."""

    answer: str
    citations: list[int]
    refused: bool


class Passage(BaseModel):
    """One retrieved passage, without its context header. `page` is 1-based (for display)."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    text: str
    score: float = 0.0
    doc: str | None = None
    company: str | None = None
    page: int | None = None
    url: str | None = None


class Citation(BaseModel):
    n: int
    doc: str | None
    page: int | None
    url: str | None
    excerpt: str


class RagResult(BaseModel):
    answer: str
    refused: bool
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)  # numbers outside 1..n
    grounded: bool = True
    ungrounded_numbers: list[str] = Field(default_factory=list)
    parse_error: bool = False
    passages: list[Passage] = Field(default_factory=list)  # in the order given to the model
    latency_ms: dict[str, float] = Field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    llm_calls: int = 0
    cached: bool = False
