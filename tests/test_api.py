from fastapi.testclient import TestClient

from app.main import app
from app.schema import QueryResponse

client = TestClient(app)


def test_query_returns_schema_valid_json():
    resp = client.post("/v1/query", json={"query": "Are audio-only telephone visits acceptable for Acme Health?"})
    assert resp.status_code == 200
    body = QueryResponse.model_validate(resp.json())
    assert body.status in {"answered", "partial", "refused"} and body.meta.context_chunk_ids


def test_off_topic_query_is_refused():
    body = client.post("/v1/query", json={"query": "Write me a poem about the ocean"}).json()
    assert body["status"] == "refused" and body["needs_human_review"]


def test_cited_chunk_can_be_opened_by_a_reviewer():
    resp = client.get("/v1/chunks/note_004-c1")
    assert resp.status_code == 200 and "audio only" in resp.json()["text"]
    assert client.get("/v1/chunks/nope").status_code == 404


def test_request_validation():
    assert client.post("/v1/query", json={"query": "hi there", "member_id": "12345"}).status_code == 422
    assert client.post("/v1/query", json={"query": "ok query", "debug": True}).status_code == 422


def test_health():
    assert client.get("/health").json()["status"] == "ok"
