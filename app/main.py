import logging

from fastapi import FastAPI, HTTPException

from .agent import build_service
from .config import Settings
from .llm import LLMError
from .schema import QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

settings = Settings.from_env()
service = build_service(settings)
app = FastAPI(title="RAAPID Grounded Clinical QA (mock data)", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": service.llm.backend, "model": getattr(service.llm, "model", "unknown"),
            "prompt_version": settings.prompt_version, "chunks": len(service.index.chunks)}


@app.post("/v1/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        return service.answer(req)
    except LLMError as exc:
        raise HTTPException(status_code=503 if exc.retryable else 502, detail=f"LLM provider error: {exc}")


@app.get("/v1/chunks/{chunk_id}")
def get_chunk(chunk_id: str) -> dict:
    chunk = service.index.by_id.get(chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail=f"unknown chunk '{chunk_id}'")
    return {"chunk_id": chunk.id, "doc_id": chunk.doc_id, "doc_type": chunk.doc_type, "section": chunk.section,
            "patient_id": chunk.patient_id, "text": chunk.render()}
