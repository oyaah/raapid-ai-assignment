import json
import re

from .ingest import sentence_units
from .llm import LLMResponse, ToolCall
from .text import ICD10_CODE, MEMBER_ID, estimate_tokens, raw_tokens, stem, terms

_CHUNK = re.compile(r'<chunk id="([^"]+)" doc="([^"]+)" patient="([^"]+)" section="([^"]+)">\n(.*?)\n</chunk>', re.S)
_CODING = re.compile(r"\b(icd|hcc|codes?|coded|coding)\b", re.I)
_ELIGIBILITY = re.compile(r"\b(eligib\w*|enrol\w*|coverage)\b", re.I)
_GENERIC = {stem(w) for w in "patient member documentation record code coded coding icd hcc evidence cite".split()}


class OfflineLLM:
    """Deterministic extractive baseline with the same interface as a real LLM.

    It does not reason: it quotes the context sentences with the highest term overlap with the
    question and calls tools by keyword. It lets the whole pipeline (tool loop, validation,
    repair, guardrails, evals) run without an API key, and serves as the baseline the LLM must beat.
    """

    backend = "offline"
    model = "offline-extractive-baseline"

    def __init__(self, fault: str | None = None):
        self.fault = fault
        self._fault_spent = False

    def chat(self, messages, tools=None, tool_choice=None, max_tokens=2048) -> LLMResponse:
        user = next(m["content"] for m in messages if m["role"] == "user")
        question = user.split("QUESTION:", 1)[-1].split("\nMEMBER_ID:")[0].strip()
        member_ids = sorted({m.upper() for m in MEMBER_ID.findall(user.split("QUESTION:", 1)[-1])})
        picks = _pick_sentences(question, _CHUNK.findall(user))
        tokens_in = sum(estimate_tokens(m.get("content") or "") for m in messages)
        already_called = any(m["role"] == "tool" for m in messages)
        if tools and tool_choice != "none" and not already_called:
            calls = _plan_tool_calls(question, member_ids, picks)
            if calls:
                return LLMResponse(None, calls, "tool_calls", tokens_in, 20 * len(calls))
        text = json.dumps(_compose(question, picks, _tool_outputs(messages)))
        if self.fault == "malformed_once" and not self._fault_spent:
            self._fault_spent = True
            text = "```json\n" + text[: len(text) // 2]
        return LLMResponse(text, [], "stop", tokens_in, estimate_tokens(text))


def _pick_sentences(question: str, chunks: list[tuple]) -> list[dict]:
    focus = {stem(t) for t in raw_tokens(question) if not MEMBER_ID.fullmatch(t)} - _GENERIC
    if not focus:
        return []
    candidates = []
    for rank, (chunk_id, doc_id, _patient, _section, body) in enumerate(chunks):
        for sentence in sentence_units(body.split("\n", 1)[-1]):
            hit = focus & set(terms(sentence))
            score = len(hit) / len(focus)
            if score >= 0.5 and len(hit) >= min(2, len(focus)):
                candidates.append({"chunk_id": chunk_id, "doc_id": doc_id, "sentence": sentence,
                                   "score": score, "rank": rank})
    candidates.sort(key=lambda c: (-c["score"], c["rank"]))
    picks, per_chunk = [], {}
    for cand in candidates:
        if per_chunk.get(cand["chunk_id"], 0) < 2 and len(picks) < 3:
            picks.append(cand)
            per_chunk[cand["chunk_id"]] = per_chunk.get(cand["chunk_id"], 0) + 1
    return picks


def _plan_tool_calls(question: str, member_ids: list[str], picks: list[dict]) -> list[ToolCall]:
    calls = []
    if _CODING.search(question):
        codes = sorted({c for p in picks for c in ICD10_CODE.findall(p["sentence"])})
        args = {"codes": codes, "search": MEMBER_ID.sub("", question)}
        calls.append(ToolCall("call_icd", "icd10_lookup", json.dumps(args)))
    if _ELIGIBILITY.search(question):
        for i, member_id in enumerate(member_ids):
            calls.append(ToolCall(f"call_elig_{i}", "check_member_eligibility", json.dumps({"member_id": member_id})))
    return calls


def _tool_outputs(messages: list[dict]) -> list[tuple[str, dict]]:
    names = {tc["id"]: tc["function"]["name"]
             for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []}
    return [(names.get(m["tool_call_id"], "?"), json.loads(m["content"])) for m in messages if m["role"] == "tool"]


def _code_lines(icd_output: dict, picks: list[dict]) -> tuple[list[dict], list[str]]:
    note_chunks = sorted({p["chunk_id"] for p in picks if p["doc_id"].startswith("note")})
    if not note_chunks:
        return [], []
    note_terms = {t for p in picks if p["doc_id"].startswith("note") for t in terms(p["sentence"])}
    entries = [e for e in icd_output.get("results", []) if e["valid"]]
    entries += [e for e in icd_output.get("search_matches", [])[:1]
                if len(note_terms & set(terms(e["description"]))) >= 2]
    codes, lines, seen = [], [], set()
    for entry in entries:
        if entry["code"] in seen:
            continue
        seen.add(entry["code"])
        codes.append({"code": entry["code"], "supporting_chunk_ids": note_chunks})
        hcc = f"CMS-HCC V28 category {entry['hcc_v28']}" if entry["hcc_v28"] else "no CMS-HCC V28 payment category"
        lines.append(f"{entry['code']} ({entry['description']}) maps to {hcc} [tool:icd10_lookup].")
    return codes, lines


def _eligibility_line(payload: dict) -> str:
    if payload["status"] != "ok":
        return f"Eligibility could not be confirmed ({payload['error']}) [tool:check_member_eligibility]."
    r = payload["result"]
    if not r["found"]:
        return f"Member {r['member_id']} was not found by the eligibility service [tool:check_member_eligibility]."
    verdict = "eligible" if r["eligible"] else "not eligible"
    return (f"Member {r['member_id']} is {verdict} on {r['date_of_service']} ({r['plan']}, coverage "
            f"{r['coverage_start']} to {r['coverage_end']}) [tool:check_member_eligibility].")


def _compose(question: str, picks: list[dict], tool_outputs: list[tuple[str, dict]]) -> dict:
    lines = [f"{p['sentence']} [{p['chunk_id']}]" for p in picks]
    codes, failed = [], []
    for name, payload in tool_outputs:
        if name == "icd10_lookup" and payload["status"] == "ok":
            new_codes, code_lines = _code_lines(payload["result"], picks)
            codes += new_codes
            lines += code_lines
        elif name == "check_member_eligibility":
            lines.append(_eligibility_line(payload))
            if payload["status"] != "ok":
                failed.append("Member eligibility could not be confirmed because the eligibility service failed.")
    if not picks and not any(n == "check_member_eligibility" for n, _ in tool_outputs):
        missing = "No retrieved passage addresses: " + ", ".join(sorted(set(raw_tokens(question)) - _GENERIC))
        return {"status": "refused", "answer": "The retrieved documents do not contain this information.",
                "citations": [], "codes": [], "missing_information": [missing], "confidence": 0.0}
    confidence = sum(p["score"] for p in picks) / len(picks) if picks else 0.3
    return {
        "status": "partial" if failed else "answered",
        "answer": " ".join(lines),
        "citations": [{"chunk_id": p["chunk_id"], "quote": " ".join(p["sentence"].split()[:30])} for p in picks],
        "codes": codes,
        "missing_information": failed,
        "confidence": round(min(confidence, 0.95), 2),
    }
