from app import tools
from app.llm import LLMResponse, ToolCall
from app.schema import QueryRequest

from .conftest import DIABETES_QUERY, answer_json

ELIGIBILITY_QUERY = "Is member MOCK-9999 eligible for risk adjustment submission?"


def ask(service, query=DIABETES_QUERY):
    return service.answer(QueryRequest(query=query))


def test_off_corpus_question_is_refused_without_calling_the_llm(make_service):
    service, llm = make_service([])
    resp = ask(service, "What is the capital of France?")
    assert resp.status == "refused" and resp.needs_human_review
    assert llm.calls == []
    assert "threshold" in resp.missing_information[0]


def test_happy_path_is_grounded_and_high_confidence(make_service):
    service, _ = make_service([answer_json()])
    resp = ask(service)
    assert resp.status == "answered" and resp.confidence_label == "high"
    assert resp.citations[0].verification == "exact"
    assert not resp.needs_human_review


def test_malformed_json_is_repaired(make_service):
    service, llm = make_service(['```json\n{"status": "answered", "answer": ', answer_json()])
    resp = ask(service)
    assert resp.status == "answered" and resp.meta.repair_attempts == 1
    assert llm.calls[1]["tool_choice"] == "none"
    assert "could not be accepted" in llm.calls[1]["messages"][-1]["content"]


def test_unexpected_top_level_field_triggers_repair(make_service):
    service, _ = make_service([answer_json(reasoning="chain of thought"), answer_json()])
    assert ask(service).meta.repair_attempts == 1


def test_repair_exhausted_fails_closed(make_service):
    service, _ = make_service(["no json here", "{still bad", '{"status": "maybe"}'])
    resp = ask(service)
    assert resp.status == "refused" and resp.needs_human_review
    assert any("still invalid" in r for r in resp.review_reasons)


def test_fabricated_quote_is_flagged_not_trusted(make_service):
    fake = [{"chunk_id": "note_001-c4", "quote": "Patient is on dialysis for stage 5 kidney failure."}]
    service, _ = make_service([answer_json(citations=fake)])
    resp = ask(service)
    assert resp.citations[0].verification == "unsupported"
    assert resp.status == "partial" and resp.needs_human_review and resp.confidence <= 0.5


def test_marker_to_chunk_outside_context_is_flagged(make_service):
    service, _ = make_service([answer_json(answer="Diabetes is documented [note_001-c4] [note_009-c1].")])
    assert any("note_009-c1" in r for r in ask(service).review_reasons)


def test_codes_are_verified_server_side_and_invalid_ones_dropped(make_service):
    codes = [{"code": "e11.22", "supporting_chunk_ids": ["note_001-c4"]},
             {"code": "E11.69", "supporting_chunk_ids": ["note_001-c4"]}]
    service, _ = make_service([answer_json(codes=codes)])
    resp = ask(service)
    assert [c.code for c in resp.codes] == ["E11.22"]
    assert resp.codes[0].hcc_v28 == 37 and resp.codes[0].evidence_verified
    assert {t.initiated_by for t in resp.tool_calls} == {"server"}
    assert any("E11.69" in r for r in resp.review_reasons)


def test_code_supported_only_by_policy_text_is_flagged(make_service):
    citations = [{"chunk_id": "policy_dm_ckd_htn-c2", "quote": "For type 2 diabetes with CKD, assign E11.22"}]
    codes = [{"code": "E11.22", "supporting_chunk_ids": ["policy_dm_ckd_htn-c2"]}]
    service, _ = make_service([answer_json(answer="Assign E11.22 [policy_dm_ckd_htn-c2].", citations=citations,
                                           codes=codes)])
    resp = ask(service)
    assert not resp.codes[0].evidence_verified and resp.needs_human_review


def test_tool_timeout_downgrades_to_partial_and_flags_review(make_service, monkeypatch):
    monkeypatch.setattr(tools, "SLOW_SECONDS", 0.5)
    call = ToolCall("c1", "check_member_eligibility", '{"member_id": "MOCK-9999"}')
    final = answer_json(
        answer="Enrollment on the date of service is required [policy_acme_payer-c3]. "
               "Eligibility is confirmed [tool:check_member_eligibility].",
        citations=[{"chunk_id": "policy_acme_payer-c3",
                    "quote": "The member must be enrolled with Acme Health MA on the date of service."}])
    service, llm = make_service([LLMResponse(None, [call], "tool_calls"), final], tool_timeout_s=0.1)
    resp = ask(service, ELIGIBILITY_QUERY)
    assert resp.tool_calls[0].status == "timeout"
    assert resp.status == "partial" and resp.needs_human_review
    assert '"status": "timeout"' in llm.calls[1]["messages"][-1]["content"]


def test_bad_tool_arguments_are_returned_to_the_model_as_an_error(make_service):
    call = ToolCall("c1", "icd10_lookup", "{not json")
    service, llm = make_service([LLMResponse(None, [call], "tool_calls"), answer_json()])
    resp = ask(service)
    assert resp.tool_calls[0].status == "error"
    assert '"status": "error"' in llm.calls[1]["messages"][-1]["content"]


def test_truncated_output_retries_with_a_larger_token_budget(make_service):
    service, llm = make_service([LLMResponse('{"status": "ans', finish_reason="length"), answer_json()])
    resp = ask(service)
    assert resp.status == "answered" and resp.meta.repair_attempts == 0
    assert llm.calls[1]["max_tokens"] == 2 * llm.calls[0]["max_tokens"]


def test_tool_loop_is_bounded(make_service):
    call = ToolCall("c1", "icd10_lookup", '{"search": "diabetes"}')
    loop = [LLMResponse(None, [call], "tool_calls")] * 3
    service, llm = make_service(loop + [answer_json()], max_tool_rounds=3)
    assert ask(service).status == "answered"
    assert [c["tool_choice"] for c in llm.calls] == ["auto", "auto", "auto", "none"]


def test_quote_that_drops_a_negation_is_rejected(make_service):
    quote = [{"chunk_id": "note_001-c2", "quote": "hypoglycemic episodes"}]
    service, _ = make_service([answer_json(answer="He has hypoglycemic episodes [note_001-c2].", citations=quote)])
    assert ask(service).citations[0].verification == "unsupported"


def test_tool_marker_alone_cannot_reach_high_confidence(make_service):
    call = ToolCall("c1", "icd10_lookup", '{"codes": ["E11.22"]}')
    final = answer_json(answer="Audio-only visits are acceptable [tool:icd10_lookup].", citations=[])
    service, _ = make_service([LLMResponse(None, [call], "tool_calls"), final])
    resp = ask(service)
    assert resp.confidence_label != "high" and resp.needs_human_review


def test_wrong_hcc_in_answer_text_is_flagged(make_service):
    codes = [{"code": "E11.22", "supporting_chunk_ids": ["note_001-c4"]}]
    service, _ = make_service([answer_json(answer="E11.22 maps to HCC 18 [note_001-c4].", codes=codes)])
    assert any("HCC 18" in r for r in ask(service).review_reasons)


def test_conflicting_codes_are_flagged(make_service):
    codes = [{"code": c, "supporting_chunk_ids": ["note_001-c4"]} for c in ("I10", "I12.9")]
    service, _ = make_service([answer_json(codes=codes)])
    assert any("conflicting codes I10 + I12.9" in r for r in ask(service).review_reasons)


def test_tool_listed_as_a_citation_is_treated_as_tool_evidence(make_service):
    call = ToolCall("c1", "check_member_eligibility", '{"member_id": "MOCK-1001"}')
    cites = [{"chunk_id": "note_001-c4", "quote": "Type 2 diabetes mellitus with diabetic chronic kidney disease."},
             {"chunk_id": "tool:check_member_eligibility", "quote": "eligible: true"}]
    final = answer_json(answer="Diabetes is documented [note_001-c4]. The member is eligible [tool:check_member_eligibility].",
                        citations=cites)
    service, _ = make_service([LLMResponse(None, [call], "tool_calls"), final])
    resp = ask(service)
    assert [c.chunk_id for c in resp.citations] == ["note_001-c4"] and not resp.review_reasons
