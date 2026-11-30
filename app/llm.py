import json
import random
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    tokens_in: int = 0
    tokens_out: int = 0
    assistant_message: dict | None = None


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


def _retry_after(headers) -> float | None:
    try:
        return min(float(headers.get("Retry-After")), 30.0)
    except (TypeError, ValueError):
        return None


class OpenAICompatLLM:
    """Chat Completions client over plain HTTP. Works with OpenAI, Gemini, Groq, Ollama, vLLM."""

    backend = "openai"

    def __init__(self, base_url, api_key, model, timeout_s=60.0, max_retries=3, token_param="max_tokens",
                 temperature="0", reasoning_effort="", sleep=time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.token_param = token_param
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.sleep = sleep

    def chat(self, messages, tools=None, tool_choice=None, max_tokens=2048) -> LLMResponse:
        body = {"model": self.model, "messages": messages, self.token_param: max_tokens}
        if self.temperature != "":
            body["temperature"] = float(self.temperature)
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        data = self._post(body)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(data)[:200]}", retryable=False) from exc
        calls, raw_calls = [], []
        for i, tc in enumerate(message.get("tool_calls") or []):
            args = tc["function"].get("arguments") or "{}"
            args = args if isinstance(args, str) else json.dumps(args)
            call = ToolCall(tc.get("id") or f"call_{i}", tc["function"]["name"], args)
            calls.append(call)
            raw_calls.append({**tc, "id": call.id, "type": "function",
                              "function": {**tc["function"], "arguments": args}})
        # Echo the provider's tool-call message back as received: Gemini 3 rejects follow-up turns
        # whose tool calls lose their extra_content (thought signatures).
        echo = {k: v for k, v in message.items() if k in ("role", "content", "extra_content")}
        echo = {**echo, "role": "assistant", "tool_calls": raw_calls} if raw_calls else None
        usage = data.get("usage") or {}
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = max(usage.get("completion_tokens", 0), usage.get("total_tokens", 0) - tokens_in)
        return LLMResponse(message.get("content"), calls, choice.get("finish_reason") or "stop",
                           tokens_in, tokens_out, echo)

    def _post(self, body: dict) -> dict:
        payload = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   "User-Agent": "raapid-grounded-qa/1.0"}
        for attempt in range(self.max_retries + 1):
            delay = None
            try:
                request = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300].decode(errors="replace")
                error = LLMError(f"HTTP {exc.code}: {detail}", retryable=exc.code in RETRYABLE_STATUS)
                if not error.retryable:
                    raise error from exc
                delay = _retry_after(exc.headers)
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                error = LLMError(f"network error: {exc}", retryable=True)
            except json.JSONDecodeError as exc:
                error = LLMError(f"provider returned non-JSON body: {exc}", retryable=True)
            if attempt == self.max_retries:
                raise error
            self.sleep(delay if delay is not None else min(2**attempt + random.random(), 20.0))
        raise AssertionError("unreachable")
