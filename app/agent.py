import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from pydantic import ValidationError

from .config import CORPUS_DIR, Settings
from .ingest import Chunk, load_corpus, redact
from .llm import LLMResponse, OpenAICompatLLM
from .offline_llm import OfflineLLM
from .prompts import REPAIR_PROMPT, SYSTEM_PROMPTS, build_user_message
from .retriever import Hit, TfidfIndex
from .schema import (Citation, CodeSuggestion, LLMAnswer, LLMCitation, LLMCode, Meta, QueryRequest,
                     QueryResponse, RetrievedChunk, ToolCallOut)
from .text import HCC_MENTION, ICD10_CODE, MEMBER_ID, NEGATIONS, normalize
from .tools import CONFLICTING_CODES, ICD10_TABLE, TOOL_SPECS, ToolRecord, ToolRunner, normalize_code

log = logging.getLogger("raapid.qa")
_MARKER = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID = re.compile(r"^[a-z0-9_]+-c\d+$")


class ParseError(Exception):
    pass


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def parse_llm_answer(text: str | None) -> LLMAnswer:
    if not text or not text.strip():
        raise ParseError("the reply was empty")
    start = text.find("{")
    if start < 0:
        raise ParseError("no JSON object found in the reply")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON ({exc.msg} at position {exc.pos})") from exc
    try:
        return LLMAnswer.model_validate(obj)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in exc.errors()[:5])
        raise ParseError(f"schema validation failed: {problems}") from exc


def verify_quote(quote: str, chunk: Chunk) -> str:
    q_tokens, c_tokens = normalize(quote).split(), normalize(chunk.render()).split()
    blocks = [b for b in SequenceMatcher(None, q_tokens, c_tokens, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return "unsupported"
    matched, start, end = sum(b.size for b in blocks), blocks[0].b, blocks[-1].b + blocks[-1].size
    exact = len(blocks) == 1 and matched == len(q_tokens)
    contiguous = end - start <= 1.5 * len(q_tokens) + 2
    if not exact and (len(q_tokens) < 4 or matched / len(q_tokens) < 0.85 or not contiguous):
        return "unsupported"
    # A quote may not drop a negation just before or inside the passage it came from:
    # "active treatment for the infarction" taken from "no active treatment for the infarction".
    if (set(c_tokens[max(0, start - 1): end]) & NEGATIONS) - set(q_tokens):
        return "unsupported"
    return "exact" if exact else "fuzzy"


@dataclass
class Run:
    request_id: str
    started: float
    tool_records: list[ToolRecord] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    llm_calls: int = 0
    repairs: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    timings: dict = field(default_factory=lambda: {"retrieval": 0.0, "llm": 0.0, "tools": 0.0})


class GroundedQA:
    def __init__(self, settings: Settings, index: TfidfIndex, llm, tools: ToolRunner):
        self.settings = settings
        self.index = index
        self.llm = llm
        self.tools = tools
        self.system_prompt = SYSTEM_PROMPTS[settings.prompt_version]

    def answer(self, req: QueryRequest) -> QueryResponse:
        run = Run(uuid.uuid4().hex[:12], time.perf_counter())
        query = redact(req.query)
        member_ids = {m.upper() for m in MEMBER_ID.findall(query)} | ({req.member_id} if req.member_id else set())
        start = time.perf_counter()
        hits = self.index.search(query, req.top_k or self.settings.top_k, member_ids)
        run.timings["retrieval"] = _ms(start)
        top = hits[0].score if hits else 0.0
        if top < self.settings.min_retrieval_score:
            return self._refusal(run, hits, [], False, [
                f"No document in the corpus matches this question (best retrieval score {top:.2f} is below "
                f"the {self.settings.min_retrieval_score} threshold)."])
        context, truncated = self._assemble(self._prune(hits))
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": build_user_message(query, context, req.member_id)}]
        parsed = self._parse_with_repair(messages, self._reason(messages, run), run)
        if parsed is None:
            return self._refusal(run, hits, context, truncated,
                                 ["The model did not return a valid answer; a person needs to review the sources."])
        return self._grounded_response(parsed, run, hits, context, truncated)

    def _prune(self, hits: list[Hit]) -> list[Hit]:
        best: dict[bool, float] = {}
        for hit in hits:
            best.setdefault(hit.chunk.patient_id is None, hit.score)
        floor = self.settings.relative_score_floor
        return [h for h in hits if h.score >= floor * best[h.chunk.patient_id is None]]

    def _assemble(self, hits: list[Hit]) -> tuple[list[Chunk], bool]:
        # Small-to-big: MEAT evidence is spread across a note's sections, so a retrieved note chunk
        # brings its neighbouring sections. Retrieved chunks keep priority when the budget is tight.
        priority = [h.chunk for h in hits]
        priority += [n for h in hits if h.chunk.doc_type == "note" for n in self.index.neighbors(h.chunk)]
        chosen, used, truncated = [], 0, False
        for chunk in dict.fromkeys(priority):
            if chosen and used + chunk.tokens > self.settings.max_context_tokens:
                truncated = True
                continue
            chosen.append(chunk)
            used += chunk.tokens
        order = {c.id: i for i, c in enumerate(self.index.chunks)}
        chosen.sort(key=lambda c: (c.doc_type != "note", order[c.id]))
        return chosen, truncated

    def _call_llm(self, messages: list[dict], run: Run, tool_choice: str) -> LLMResponse:
        max_tokens = self.settings.llm_max_tokens
        for _ in range(2):
            start = time.perf_counter()
            reply = self.llm.chat(messages, tools=TOOL_SPECS, tool_choice=tool_choice, max_tokens=max_tokens)
            run.timings["llm"] += _ms(start)
            run.llm_calls += 1
            run.tokens_in += reply.tokens_in
            run.tokens_out += reply.tokens_out
            if reply.finish_reason != "length" or reply.tool_calls:
                return reply
            max_tokens *= 2
        return reply

    def _run_tool(self, name: str, arguments, run: Run, initiated_by: str) -> ToolRecord:
        record = self.tools.run(name, arguments, initiated_by)
        run.tool_records.append(record)
        run.timings["tools"] += record.latency_ms
        return record

    def _reason(self, messages: list[dict], run: Run) -> LLMResponse:
        for round_no in range(self.settings.max_tool_rounds + 1):
            final_round = round_no == self.settings.max_tool_rounds
            reply = self._call_llm(messages, run, "none" if final_round else "auto")
            if not reply.tool_calls or final_round:
                return reply
            messages.append(reply.assistant_message or {
                "role": "assistant", "content": reply.content,
                "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                               for c in reply.tool_calls]})
            for call in reply.tool_calls:
                record = self._run_tool(call.name, call.arguments, run, "model")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": record.for_model()})
        return reply

    def _parse_with_repair(self, messages: list[dict], reply: LLMResponse, run: Run) -> LLMAnswer | None:
        for attempt in range(self.settings.max_repairs + 1):
            try:
                return parse_llm_answer(reply.content)
            except ParseError as exc:
                if attempt == self.settings.max_repairs:
                    run.reasons.append(f"model output still invalid after {attempt} repair attempts: {exc}")
                    return None
                run.repairs += 1
                messages.append({"role": "assistant", "content": reply.content or "(empty reply)"})
                messages.append({"role": "user", "content": REPAIR_PROMPT.format(error=exc)})
                reply = self._call_llm(messages, run, "none")
        return None

    def _grounded_response(self, parsed: LLMAnswer, run: Run, hits, context, truncated) -> QueryResponse:
        by_id = {c.id: c for c in context}
        ok_tools = {r.name for r in run.tool_records if r.status == "ok"}
        tool_cites = [c.chunk_id[5:].strip() for c in parsed.citations if c.chunk_id.startswith("tool:")]
        for name in tool_cites:
            if name not in ok_tools:
                run.reasons.append(f"answer cites tool '{name}' that did not return a result")
        citations = [self._citation(c, by_id, run) for c in parsed.citations if not c.chunk_id.startswith("tool:")]
        markers = self._check_markers(parsed.answer, by_id, run)
        codes = self._verify_codes(parsed.codes, citations, by_id, run)
        self._check_stated_codes(parsed.answer, codes, run)
        status = parsed.status
        for record in run.tool_records:
            if record.status != "ok":
                run.reasons.append(f"tool {record.name} failed ({record.status}): {record.error}")
                status = "partial" if status == "answered" else status
        verified = [c for c in citations if c.verification != "unsupported"]
        tool_only = not citations and ("[tool:" in parsed.answer or bool(tool_cites))
        if status != "refused" and markers == 0:
            run.reasons.append("answer has no inline source markers")
        if status != "refused" and not verified and not tool_only:
            run.reasons.append("answer is not supported by any verified citation")
            status = "partial"
        missing = parsed.missing_information or (["Some parts could not be confirmed."] if status == "partial" else [])
        confidence = self._confidence(status, parsed, citations, verified, tool_only, hits[0].score, run)
        return self._response(run, hits, context, truncated, status, parsed.answer, citations, codes, confidence, missing)

    def _citation(self, item: LLMCitation, by_id: dict, run: Run) -> Citation:
        chunk = by_id.get(item.chunk_id)
        verification = verify_quote(item.quote, chunk) if chunk else "unsupported"
        if verification == "unsupported":
            run.reasons.append(f"citation to '{item.chunk_id}' is not supported by the retrieved text")
        return Citation(chunk_id=item.chunk_id, doc_id=chunk.doc_id if chunk else "unknown",
                        section=chunk.section if chunk else "unknown", quote=item.quote, verification=verification)

    def _check_markers(self, answer: str, by_id: dict, run: Run) -> int:
        called = {r.name for r in run.tool_records}
        count = 0
        for group in _MARKER.findall(answer):
            for marker in (m.strip() for m in group.split(",")):
                if marker.startswith("tool:"):
                    count += 1
                    if marker[5:].strip() not in called:
                        run.reasons.append(f"answer cites tool '{marker[5:].strip()}' that was never called")
                elif _CHUNK_ID.match(marker):
                    count += 1
                    if marker not in by_id:
                        run.reasons.append(f"answer cites '{marker}', which was not in the retrieved context")
        return count

    def _verify_codes(self, llm_codes: list[LLMCode], citations: list[Citation], by_id: dict, run: Run):
        looked_up = {}
        for record in run.tool_records:
            if record.name == "icd10_lookup" and record.status == "ok":
                for entry in record.output.get("results", []) + record.output.get("search_matches", []):
                    looked_up[entry["code"]] = entry
        verified_ids = {c.chunk_id for c in citations if c.verification != "unsupported"}
        suggestions, seen = [], set()
        for item in llm_codes:
            code = normalize_code(item.code)
            if code in seen:
                continue
            seen.add(code)
            entry = looked_up.get(code)
            if entry is None:
                record = self._run_tool("icd10_lookup", {"codes": [code]}, run, "server")
                entry = record.output["results"][0] if record.status == "ok" else None
            if not entry or not entry["valid"]:
                run.reasons.append(f"dropped code {code}: not found in the ICD-10 reference table")
                continue
            evidence = [cid for cid in item.supporting_chunk_ids
                        if cid in verified_ids and by_id[cid].doc_type == "note"]
            if not evidence:
                run.reasons.append(f"code {code} has no verified clinical-note evidence")
            suggestions.append(CodeSuggestion(
                code=code, description=entry["description"], hcc_v28=entry["hcc_v28"],
                hcc_v28_label=entry["hcc_v28_label"], supporting_chunk_ids=item.supporting_chunk_ids,
                evidence_verified=bool(evidence)))
        for pair, why in CONFLICTING_CODES.items():
            if pair <= seen:
                run.reasons.append(f"conflicting codes {' + '.join(sorted(pair))}: {why}")
        return suggestions

    def _check_stated_codes(self, answer: str, codes: list[CodeSuggestion], run: Run) -> None:
        for code in {c for c in ICD10_CODE.findall(answer) if "." in c}:
            if code not in ICD10_TABLE:
                run.reasons.append(f"answer text mentions {code}, which is not in the ICD-10 reference table")
        known_hccs = {c.hcc_v28 for c in codes} | {
            e["hcc_v28"] for r in run.tool_records if r.name == "icd10_lookup" and r.status == "ok"
            for e in r.output.get("results", []) + r.output.get("search_matches", [])}
        for hcc in {int(n) for n in HCC_MENTION.findall(answer)} - known_hccs:
            run.reasons.append(f"answer text states HCC {hcc}, which no tool result supports")

    def _confidence(self, status, parsed, citations, verified, tool_only, top_score, run) -> float:
        if status == "refused":
            return 0.0
        if citations:
            evidence = sum(1.0 if c.verification == "exact" else 0.7 for c in verified) / len(citations)
        else:
            evidence = 0.4 if tool_only else 0.0
        retrieval = min(1.0, top_score / self.settings.strong_retrieval_score)
        score = 0.5 * evidence + 0.3 * retrieval + 0.2 * parsed.confidence
        if status == "partial":
            score = min(score, 0.6)
        if run.reasons:
            score = min(score, 0.5)
        return round(score, 2)

    def _refusal(self, run: Run, hits, context, truncated, missing) -> QueryResponse:
        return self._response(run, hits, context, truncated, "refused",
                              "I can't answer this from the available documents.", [], [], 0.0, missing)

    def _response(self, run, hits, context, truncated, status, answer, citations, codes, confidence,
                  missing) -> QueryResponse:
        reasons = list(dict.fromkeys(run.reasons))
        if codes:
            reasons.append("code suggestions need certified coder sign-off before any chart or payer use")
        cost = (run.tokens_in * self.settings.price_in_per_m + run.tokens_out * self.settings.price_out_per_m) / 1e6
        response = QueryResponse(
            request_id=run.request_id, status=status, answer=answer, citations=citations, codes=codes,
            tool_calls=[ToolCallOut(name=r.name, arguments=r.arguments, status=r.status, error=r.error,
                                    latency_ms=r.latency_ms, initiated_by=r.initiated_by) for r in run.tool_records],
            confidence=confidence,
            confidence_label="high" if confidence >= 0.75 else "medium" if confidence >= 0.5 else "low",
            missing_information=missing,
            needs_human_review=status != "answered" or bool(reasons) or confidence < self.settings.review_threshold,
            review_reasons=reasons,
            meta=Meta(
                backend=self.llm.backend, model=getattr(self.llm, "model", "unknown"),
                prompt_version=self.settings.prompt_version,
                retrieved=[RetrievedChunk(chunk_id=h.chunk.id, score=round(h.score, 3)) for h in hits],
                context_chunk_ids=[c.id for c in context], context_truncated=truncated,
                llm_calls=run.llm_calls, repair_attempts=run.repairs, tokens_in=run.tokens_in,
                tokens_out=run.tokens_out, est_cost_usd=round(cost, 6),
                latency_ms={**{k: round(v, 1) for k, v in run.timings.items()}, "total": _ms(run.started)},
            ),
        )
        log.info(json.dumps({"request_id": run.request_id, "status": status, "confidence": confidence,
                             "top_score": round(hits[0].score, 3) if hits else 0.0,
                             "needs_review": response.needs_human_review, "chunks": response.meta.context_chunk_ids,
                             "tools": [(r.name, r.status) for r in run.tool_records], "tokens_in": run.tokens_in,
                             "tokens_out": run.tokens_out, "latency_ms": response.meta.latency_ms["total"]}))
        return response


def build_llm(settings: Settings):
    if settings.llm_backend == "offline":
        return OfflineLLM(fault=settings.offline_fault or None)
    if settings.llm_backend == "openai":
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_BACKEND=openai")
        return OpenAICompatLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                               settings.llm_timeout_s, settings.llm_max_retries, settings.llm_token_param,
                               settings.llm_temperature, settings.llm_reasoning_effort)
    raise ValueError(f"unknown LLM_BACKEND '{settings.llm_backend}'")


def build_service(settings: Settings, llm=None) -> GroundedQA:
    chunks = load_corpus(CORPUS_DIR, settings.chunk_target_tokens, settings.chunk_overlap_sentences)
    return GroundedQA(settings, TfidfIndex(chunks), llm or build_llm(settings), ToolRunner(settings.tool_timeout_s))
