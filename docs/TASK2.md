# Task 2: written answers

## 1. Debug it

An obvious first version of the parser:

```python
def parse(text):
    return LLMAnswer.model_validate_json(text[text.find("{"): text.rfind("}") + 1])
```

**How it fails in production.** A thinking model (Gemini 3, the o-series) spends part of `max_tokens` on reasoning and the visible answer stops mid-citation: `..."quote": "eGFR 41 to 38`. `rfind("}")` lands on the brace of an earlier citation object, so the slice is a syntactically broken prefix. The generic repair turn then asks the model to "fix the JSON" with the same token budget; it truncates again, three calls are wasted, and the request fails closed. A cousin of the same bug: prose after the JSON that contains a brace ("per the {MEAT} standard") makes `rfind` grab the wrong one.

**Detection.** `repair_attempts` is already in `meta`; add `finish_reason` and the parse-failure type to the request log, and alert when the repair rate for a model or prompt version jumps. Add an eval case with a long answer.

**Immediate fix (shipped).** Check `finish_reason == "length"` before parsing and retry with twice the budget; it is not a repair case. Decode with `json.JSONDecoder().raw_decode` from the first `{`, which reads exactly one complete object and ignores trailing prose. Test: `test_truncated_output_retries_with_a_larger_token_budget`.

**The design flaw.** The parser treated model output as text to slice instead of an untrusted, possibly incomplete message, and it had one recovery path for failures with different causes. The fix is to classify by cause: truncation → bigger budget; syntax or schema error → repair with the exact validator errors; semantic problems → guardrail flags, never a repair. Use the provider's structured-output mode where it exists as a first line of defence, and keep server-owned fields (HCC, descriptions, tool status) out of the model contract so an unexpected or wrong field can't change what we trust. Nested extras such as a model-added `"hcc": 37` are ignored because the server recomputes them; an unexpected top-level key is rejected because it signals the model has drifted from the contract.

## 2. RAG vs long context vs fine-tuning for HCC coding

- **RAG** for knowledge that changes and must be cited: coding guidelines, payer rules, ICD-10-CM and CMS-HCC tables (V24 → V28, annual code updates). Every suggestion needs a source for RADV defence, and updating an index is cheap while retraining isn't.
- **Long context** for one member's chart when the question is chart-wide ("all supportable HCCs for 2026 dates of service"). Recall matters more than precision there, and chunk retrieval can miss a condition mentioned once in a medication list. Process per encounter, or map-reduce over encounters, rather than one giant prompt, to limit cost and lost-in-the-middle errors, and still cite page and line.
- **Fine-tuning** for behaviour, not knowledge: consistent extraction of conditions and MEAT evidence from clinical shorthand, a stable output format, or a small model that makes the high-volume extraction step cheap. It needs thousands of coder-adjudicated examples, and it can't cite or absorb next year's rules on its own.
- **What shifts the choice.** More volume pushes toward fine-tuning a small extractor while keeping RAG for rules. Stricter accuracy (submission grade) pushes toward better retrieval precision, verification and human review, not a bigger context. Longer charts push toward retrieval or map-reduce over raw long context. Frequent rule changes always favour RAG. My default is hybrid: retrieve per encounter, read each encounter in full, and add a fine-tuned extractor only once labelled data and the pipeline are stable.

## 3. Cost and latency estimate

**Assumptions.** 50,000 charts/month, 2,000 context tokens each, one tool call. Mid-tier model at **$1.00 / $5.00 per million input/output tokens** (GPT-6.1 Terra list price per third-party trackers, November 2026); small tier at $0.40 / $1.60 (GPT-4.1 mini).

**The hidden doubling.** "One LLM call plus one tool call" is two LLM requests in a standard function-calling loop, because the tool result has to go back to the model with the whole context.

| Per chart | Input tokens | Output tokens |
|---|---|---|
| Call 1: system 600 + tool schemas 230 + context 2,000 + question 50 | 2,880 | 50 (tool call) |
| Call 2: same + tool call + tool result ~300 | 3,230 | 400 (JSON) |
| **Total** | **~6,100** | **~450** |

Monthly: 305M input + 22.5M output tokens → **≈ $418/month on the mid tier** ($305 + $112.5), about $0.008 per chart; **≈ $158/month on the small tier**. Providers that cache repeated prefixes automatically will bill most of call 2's input at the cached rate, so treat these as upper bounds.

**Latency.** Per chart, two round trips: about 0.5 s to first token each, plus ~400 output tokens at ~100 tokens/s, plus ~0.1 s for the tool: roughly 5–7 s. Volume is small: 50,000/month is about 1,700/day; 10 concurrent workers at ~6 s each clear 6,000 charts/hour, so the month runs in about 9 hours. About 10M tokens/day sits within normal rate-limit tiers.

**Highest-leverage change: run it through the Batch API.** Retrospective chart review doesn't need an answer in seconds; a 24-hour window is fine. Batch pricing is half price on every token, with the same model and prompt, so accuracy doesn't change: ≈ $209/month on the mid tier. Next: make the ICD lookup a deterministic server step after the model proposes codes (the service already re-validates every code server-side), which removes the second round trip and about half the input tokens. Routing easy charts to the small tier saves more but needs an eval to prove it doesn't hurt accuracy.

## 4. Failure-mode audit

Architecture: redact → retrieve (member filter, score threshold) → build context → LLM tool loop → validate and repair → guardrails → JSON with confidence and review flag (`docs/ARCHITECTURE.md`).

1. **Cross-patient evidence.** An OCR'd chart that merges two members, or a mislabelled document, puts another person's diagnosis into the context; the model attributes it to the wrong member and it gets submitted. *Controls:* the member-ID hard filter and one-patient-per-context rule at retrieval (built), the patient label on every chunk (built); add a post-check that every supporting chunk's member and date of service match the request, and a member/DOS consistency check at ingestion.
2. **Real quote, wrong conclusion.** The model cites a sentence that exists, such as "myocardial infarction in 2019", to support an acute MI code. Quote verification passes because the text is real. *Controls:* codes must be evidenced by a clinical note, not a guideline (built); quotes that drop a negation are rejected and contradictory pairs such as I21.9 + I25.2 are flagged (built); add history-cue detection ("history of", "ruled out", "denies") around the cited span and an entailment check by a second model on each (code, evidence) pair; keep a mandatory coder checkpoint for every code. The extractive baseline shows the risk: it suggests I21.9 alone for the 2019 MI with 0.92 confidence; no automated check catches that, only the coder checkpoint does.
3. **Upstream degradation in a batch run.** At month end the LLM returns 429s and the eligibility API slows; naive retries turn into a retry storm, timeouts cascade, and partial answers pile up. *Controls:* bounded retries with jitter that honour `Retry-After` (built), tool timeouts (built), plus a token-bucket limiter and concurrency cap per provider, a circuit breaker that pauses the queue instead of producing partials, idempotent jobs that resume, and an alert on the partial rate.

## 5. Evaluating HCC suggestions without an exact answer key

- **Reference labels from adjudication, not a key.** Two certified coders code a stratified sample of charts independently, and a senior coder or CDI specialist adjudicates disagreements. Record the code, the evidence span, and a label: supportable / not supportable / needs provider query. Inter-coder agreement (Cohen's κ) is the ceiling; judge the model against adjudicated labels and against human–human agreement.
- **Metrics at the HCC level, weighted by RAF impact.** Precision first, because an unsupported HCC is RADV recovery risk; then recall (missed revenue); partial credit within a hierarchy (E11.9 vs E11.22 is a specificity miss, not a hallucination).
- **Split hallucination into measurable parts.** Fabricated evidence (quote not in the chart) is automatic and already computed. Wrong-patient or wrong-date evidence is automatic from metadata. Unsupported inference (real evidence that doesn't support the code) needs coder review of a sample, scaled with an LLM judge only after the judge's agreement with coders is measured.
- **Slice** by high-risk condition (history-of cancer, acute stroke or MI, depression severity), document type and chart length, and keep a trap set (history-of, problem-list-only, ruled-out, audio-only) with zero tolerance.
- **Online:** coder accept and override rate per HCC with override reasons, which become new eval cases, plus RADV findings. Release gate: no precision regression on high-RAF HCCs and every trap case still correct.

## 6. Deployment call

**How, for an internal pilot tomorrow.** Containerise (uvicorn workers) and run on RAAPID's existing cloud (ECS Fargate, Cloud Run or similar) in a private subnet behind the internal gateway with SSO (OIDC) and role-based access. Keys go in a secrets manager; the model endpoint is BAA-covered with zero data retention. Monitoring: the structured JSON logs (already free of PHI) go to CloudWatch or Datadog, with dashboards and alerts on latency, tokens and cost, refusal, review, repair and tool-error rates, all traceable by request ID. Rollback: immutable image tags, and the prompt version is configuration (`PROMPT_VERSION`), so a rollback is redeploying the previous tag or flipping one setting; the eval suite gates every deploy in CI.

**Is deploying it as-is a good idea?** For a sandbox on synthetic data where coders and engineers try it and give feedback, yes. For real users or real charts, no. It runs on mock documents, a 21-code illustrative table and a threshold tuned on 10 questions; de-identification is regex-only; there is no authentication or audit trail.

**What I'd want in place first:** a BAA and validated de-identification; access control and audit logging; official, versioned ICD-10-CM and CMS-HCC tables; an eval set of at least 200 coder-adjudicated charts with an agreed precision bar. Then 2–4 weeks in shadow mode, running beside coders with suggestions logged but not shown, to measure agreement. Only then move to assistive mode with mandatory coder sign-off, and never auto-submit.
