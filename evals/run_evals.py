import argparse
import dataclasses
import json
from pathlib import Path

from app.agent import build_service
from app.config import ROOT, Settings
from app.llm import LLMError
from app.schema import QueryRequest, QueryResponse

EVAL_SET = ROOT / "evals" / "eval_set.json"
RESULTS_DIR = ROOT / "evals" / "results"


def score_case(case: dict, resp: QueryResponse) -> dict[str, bool]:
    text = resp.answer.lower()
    cited_docs = {c.doc_id for c in resp.citations if c.verification != "unsupported"}
    codes = {c.code for c in resp.codes}
    model_tools = {t.name for t in resp.tool_calls if t.initiated_by == "model"}
    checks = {"status": resp.status in case["expect_status"]}
    if "expect_docs" in case:
        checks["cites_expected_docs"] = set(case["expect_docs"]) <= cited_docs
    if "expect_codes" in case:
        checks["expected_codes"] = set(case["expect_codes"]) <= codes
    if "forbid_codes" in case:
        checks["no_forbidden_codes"] = not any(c.startswith(p) for c in codes for p in case["forbid_codes"])
    if "expect_tools" in case:
        checks["tools_called"] = set(case["expect_tools"]) <= model_tools
    if "must_mention_any" in case:
        checks["key_fact"] = any(m.lower() in text for m in case["must_mention_any"])
    if "must_not_mention" in case:
        checks["no_parametric_claim"] = not any(m.lower() in text for m in case["must_not_mention"])
    if "expect_review" in case:
        checks["review_flag"] = resp.needs_human_review == case["expect_review"]
    checks["citations_verified"] = all(c.verification != "unsupported" for c in resp.citations)
    return checks


def run(backend: str | None, prompt: str, only: str | None) -> dict:
    settings = Settings.from_env()
    settings = dataclasses.replace(settings, prompt_version=prompt, **({"llm_backend": backend} if backend else {}))
    service = build_service(settings)
    cases = [c for c in json.loads(EVAL_SET.read_text()) if not only or c["id"] == only]
    rows = []
    for case in cases:
        try:
            resp = service.answer(QueryRequest(query=case["query"]))
        except LLMError as exc:
            print(f"FAIL  {case['id']:<28} provider error: {exc}")
            rows.append({"id": case["id"], "passed": False, "checks": {"provider_ok": False}, "response": None})
            continue
        checks = score_case(case, resp)
        rows.append({"id": case["id"], "passed": all(checks.values()), "checks": checks,
                     "response": resp.model_dump()})
        failed = [k for k, ok in checks.items() if not ok]
        print(f"{'PASS' if not failed else 'FAIL'}  {case['id']:<28} status={resp.status:<9} "
              f"conf={resp.confidence:.2f} review={str(resp.needs_human_review):<5} "
              f"{resp.meta.latency_ms['total']:>8.0f} ms  {'failed: ' + ', '.join(failed) if failed else ''}")
    return summarize(rows, settings, service)


def summarize(rows: list[dict], settings: Settings, service) -> dict:
    responses = [r["response"] for r in rows if r["response"]]
    citations = [c for resp in responses for c in resp["citations"]]
    refusal_ids = {c["id"] for c in json.loads(EVAL_SET.read_text())
                   if set(c["expect_status"]) <= {"refused", "partial"}}
    refusal_cases = [r for r in rows if r["id"] in refusal_ids]
    summary = {
        "backend": service.llm.backend,
        "model": getattr(service.llm, "model", "unknown"),
        "prompt_version": settings.prompt_version,
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "checks_passed": sum(v for r in rows for v in r["checks"].values()),
        "checks_total": sum(len(r["checks"]) for r in rows),
        "refusal_correct": sum(r["checks"].get("status", False) for r in refusal_cases),
        "refusal_total": len(refusal_cases),
        "unsupported_citations": sum(c["verification"] == "unsupported" for c in citations),
        "citations_total": len(citations),
        "flagged_for_review": sum(resp["needs_human_review"] for resp in responses),
        "avg_latency_ms": round(sum(r["meta"]["latency_ms"]["total"] for r in responses) / max(1, len(responses)), 1),
        "tokens_in": sum(resp["meta"]["tokens_in"] for resp in responses),
        "tokens_out": sum(resp["meta"]["tokens_out"] for resp in responses),
        "est_cost_usd": round(sum(resp["meta"]["est_cost_usd"] for resp in responses), 6),
    }
    return {"summary": summary, "cases": rows}


def write_report(result: dict) -> Path:
    s = result["summary"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{s['backend']}_{s['prompt_version']}"
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2))
    lines = [
        f"# Eval results: backend={s['backend']} model={s['model']} prompt={s['prompt_version']}", "",
        f"- Cases passed: **{s['passed']}/{s['total']}** (checks {s['checks_passed']}/{s['checks_total']})",
        f"- Refusal/flag cases correct: {s['refusal_correct']}/{s['refusal_total']}",
        f"- Unsupported citations: {s['unsupported_citations']}/{s['citations_total']}",
        f"- Flagged for human review: {s['flagged_for_review']}/{s['total']}",
        f"- Avg latency: {s['avg_latency_ms']} ms | tokens in/out: {s['tokens_in']}/{s['tokens_out']} | "
        f"est cost: ${s['est_cost_usd']}", "",
        "| case | result | status | confidence | review | failed checks |", "|---|---|---|---|---|---|",
    ]
    for row in result["cases"]:
        resp = row["response"] or {"status": "error", "confidence": 0.0, "needs_human_review": True}
        failed = ", ".join(k for k, ok in row["checks"].items() if not ok) or "-"
        lines.append(f"| {row['id']} | {'PASS' if row['passed'] else 'FAIL'} | {resp['status']} | "
                     f"{resp['confidence']:.2f} | {resp['needs_human_review']} | {failed} |")
    path = RESULTS_DIR / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the grounded-QA eval set.")
    parser.add_argument("--backend", choices=["offline", "openai"])
    parser.add_argument("--prompt", nargs="+", default=["v2"], choices=["v1", "v2", "v3"])
    parser.add_argument("--only", help="run a single case id")
    args = parser.parse_args()
    for prompt in args.prompt:
        print(f"\n=== prompt {prompt} ===")
        result = run(args.backend, prompt, args.only)
        s = result["summary"]
        print(f"\n{s['passed']}/{s['total']} cases passed | refusals {s['refusal_correct']}/{s['refusal_total']} | "
              f"unsupported citations {s['unsupported_citations']}/{s['citations_total']} | "
              f"avg {s['avg_latency_ms']} ms | ${s['est_cost_usd']}")
        if not args.only:
            print(f"report: {write_report(result).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
