import dataclasses
import json
import os

os.environ["LLM_BACKEND"] = "offline"

import pytest

from app.agent import build_service
from app.config import Settings
from app.llm import LLMResponse

DIABETES_QUERY = "What ICD-10 codes are supported for MOCK-1001's diabetes and kidney disease?"


class ScriptedLLM:
    backend = "scripted"
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None, max_tokens=2048):
        self.calls.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice,
                           "max_tokens": max_tokens})
        reply = self.replies.pop(0)
        return reply if isinstance(reply, LLMResponse) else LLMResponse(reply)


def answer_json(**overrides) -> str:
    body = {
        "status": "answered",
        "answer": "Type 2 diabetes with diabetic CKD is documented [note_001-c4].",
        "citations": [{"chunk_id": "note_001-c4",
                       "quote": "Type 2 diabetes mellitus with diabetic chronic kidney disease."}],
        "codes": [],
        "missing_information": [],
        "confidence": 0.9,
    }
    body.update(overrides)
    return json.dumps(body)


@pytest.fixture
def make_service():
    def _make(replies, **overrides):
        llm = ScriptedLLM(replies)
        return build_service(dataclasses.replace(Settings(), **overrides), llm=llm), llm
    return _make
