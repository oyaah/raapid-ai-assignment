from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Status = Literal["answered", "partial", "refused"]


class LLMCitation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    quote: str = Field(min_length=1, max_length=600)


class LLMCode(BaseModel):
    model_config = ConfigDict(extra="ignore")
    code: str = Field(pattern=r"^[A-Z][0-9][0-9A-Z](\.?[0-9A-Z]{1,4})?$")
    supporting_chunk_ids: list[str] = Field(min_length=1)

    @field_validator("code", mode="before")
    @classmethod
    def _upper(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


class LLMAnswer(BaseModel):
    """What the model must return. Server-owned facts (code descriptions, HCCs, tool status) are not in it."""

    model_config = ConfigDict(extra="forbid")
    status: Status
    answer: str = Field(min_length=1)
    citations: list[LLMCitation] = Field(default_factory=list)
    codes: list[LLMCode] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _consistent(self):
        if self.status != "refused" and not self.citations and "[tool:" not in self.answer:
            raise ValueError(f"status '{self.status}' requires at least one citation")
        if self.status == "refused" and self.codes:
            raise ValueError("a refused answer must not contain codes")
        if self.status != "answered" and not self.missing_information:
            raise ValueError(f"status '{self.status}' requires missing_information")
        return self


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=2000)
    member_id: str | None = Field(default=None, pattern=r"^MOCK-\d{4}$")
    top_k: int | None = Field(default=None, ge=1, le=10)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    quote: str
    verification: Literal["exact", "fuzzy", "unsupported"]


class CodeSuggestion(BaseModel):
    code: str
    description: str
    hcc_v28: int | None
    hcc_v28_label: str | None
    supporting_chunk_ids: list[str]
    evidence_verified: bool


class ToolCallOut(BaseModel):
    name: str
    arguments: dict
    status: Literal["ok", "error", "timeout"]
    error: str | None = None
    latency_ms: float
    initiated_by: Literal["model", "server"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float


class Meta(BaseModel):
    backend: str
    model: str
    prompt_version: str
    retrieved: list[RetrievedChunk]
    context_chunk_ids: list[str]
    context_truncated: bool
    llm_calls: int
    repair_attempts: int
    tokens_in: int
    tokens_out: int
    est_cost_usd: float
    latency_ms: dict[str, float]


class QueryResponse(BaseModel):
    request_id: str
    status: Status
    answer: str
    citations: list[Citation]
    codes: list[CodeSuggestion]
    tool_calls: list[ToolCallOut]
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["high", "medium", "low"]
    missing_information: list[str]
    needs_human_review: bool
    review_reasons: list[str]
    meta: Meta
