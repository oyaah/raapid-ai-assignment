import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.agent import build_service
from app.config import Settings
from app.llm import LLMError, OpenAICompatLLM
from app.schema import QueryRequest

from .conftest import DIABETES_QUERY


class StubHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        status, payload, headers = self.server.script.pop(0)
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def stub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    server.script, server.requests = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def completion(content=None, tool_calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}


def client(server, sleeps=None, **kwargs):
    return OpenAICompatLLM(f"http://127.0.0.1:{server.server_port}", "test-key", "stub-model",
                           timeout_s=5, sleep=(sleeps.append if sleeps is not None else lambda s: None), **kwargs)


def test_rate_limit_is_retried_honouring_retry_after(stub):
    stub.script = [(429, {"error": "rate limited"}, {"Retry-After": "0"}), (200, completion("hi"), {})]
    sleeps = []
    reply = client(stub, sleeps).chat([{"role": "user", "content": "x"}])
    assert reply.content == "hi" and len(stub.requests) == 2 and sleeps == [0.0]


def test_auth_error_is_not_retried(stub):
    stub.script = [(401, {"error": "bad key"}, {})]
    with pytest.raises(LLMError) as err:
        client(stub).chat([{"role": "user", "content": "x"}])
    assert not err.value.retryable and len(stub.requests) == 1


def test_gives_up_after_max_retries(stub):
    stub.script = [(503, {"error": "overloaded"}, {})] * 4
    with pytest.raises(LLMError) as err:
        client(stub, max_retries=3).chat([{"role": "user", "content": "x"}])
    assert err.value.retryable and len(stub.requests) == 4


def test_full_tool_loop_over_http(stub):
    tool_call = {"id": "", "type": "function", "extra_content": {"google": {"thought_signature": "sig"}}, "function": {
        "name": "icd10_lookup",
        "arguments": json.dumps({"search": "type 2 diabetes chronic kidney disease", "codes": ["E11.22", "N18.32"]})}}
    final = {
        "status": "answered",
        "answer": "Type 2 diabetes with diabetic CKD stage 3b is documented [note_001-c4]. "
                  "E11.22 maps to HCC 37 and N18.32 to HCC 328 [tool:icd10_lookup].",
        "citations": [{"chunk_id": "note_001-c4", "quote": "Chronic kidney disease stage 3b, progressing"}],
        "codes": [{"code": "E11.22", "supporting_chunk_ids": ["note_001-c4"]},
                  {"code": "N18.32", "supporting_chunk_ids": ["note_001-c4"]}],
        "missing_information": [],
        "confidence": 0.9,
    }
    stub.script = [(200, completion(None, [tool_call], "tool_calls"), {}),
                   (200, completion("```json\n" + json.dumps(final) + "\n```"), {})]
    settings = dataclasses.replace(Settings(), llm_backend="openai", price_in_per_m=1.0, price_out_per_m=5.0)
    service = build_service(settings, llm=client(stub))
    resp = service.answer(QueryRequest(query=DIABETES_QUERY))
    assert resp.status == "answered" and resp.confidence_label == "high"
    assert resp.review_reasons == ["code suggestions need certified coder sign-off before any chart or payer use"]
    assert {(c.code, c.hcc_v28) for c in resp.codes} == {("E11.22", 37), ("N18.32", 328)}
    assert resp.tool_calls[0].initiated_by == "model" and resp.tool_calls[0].status == "ok"
    assert stub.requests[0]["tools"] and stub.requests[0]["temperature"] == 0
    echoed_call, tool_msg = stub.requests[1]["messages"][-2]["tool_calls"][0], stub.requests[1]["messages"][-1]
    assert echoed_call["extra_content"] == {"google": {"thought_signature": "sig"}}
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == echoed_call["id"] == "call_0"
    assert resp.meta.tokens_in == 2000 and resp.meta.est_cost_usd == pytest.approx(0.003)


def test_groq_rejected_json_tool_call_is_salvaged(stub):
    answer = {"status": "answered", "answer": "Diabetes with CKD is documented [note_001-c4].",
              "citations": [{"chunk_id": "note_001-c4", "quote": "Chronic kidney disease stage 3b, progressing"}],
              "codes": [], "missing_information": [], "confidence": 0.9}
    rejected = {"error": {"message": "attempted to call tool 'json' which was not in request.tools",
                          "type": "invalid_request_error", "code": "tool_use_failed",
                          "failed_generation": json.dumps({"name": "json", "arguments": answer})}}
    stub.script = [(400, rejected, {})]
    service = build_service(dataclasses.replace(Settings(), llm_backend="openai"), llm=client(stub))
    resp = service.answer(QueryRequest(query=DIABETES_QUERY))
    assert resp.status == "answered" and resp.citations[0].verification == "exact"
    assert len(stub.requests) == 1


def test_groq_rejected_call_to_a_real_tool_becomes_a_tool_call(stub):
    rejected = {"error": {"code": "tool_use_failed", "message": "bad args",
                          "failed_generation": json.dumps({"name": "icd10_lookup", "arguments": {"search": "copd"}})}}
    stub.script = [(400, rejected, {})]
    reply = client(stub).chat([{"role": "user", "content": "x"}], tools=[
        {"type": "function", "function": {"name": "icd10_lookup", "parameters": {}}}])
    assert reply.tool_calls[0].name == "icd10_lookup" and json.loads(reply.tool_calls[0].arguments) == {"search": "copd"}
