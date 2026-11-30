# Task 1 note: grounded clinical QA micro-service

`POST /v1/query` answers questions over 8 synthetic documents (5 encounter notes, 3 coding/payer policies). It retrieves the relevant chunks, runs a tool-calling LLM loop (ICD-10 lookup, member eligibility), and returns schema-validated JSON in which every claim points to a chunk and every code to a tool result. Anything the server cannot verify is flagged for a human instead of being passed through.

## Architecture

```mermaid
flowchart LR
  Q[POST /v1/query] --> R[PHI redaction]
  R --> S[TF-IDF retrieval<br/>member filter, per-source slots]
  S -- "top score < 0.10" --> X[Refuse, no LLM call]
  S --> C[Context builder<br/>small-to-big, 1.5k-token budget]
  C --> L[LLM loop, max 3 tool rounds]
  L <--> T[icd10_lookup / check_member_eligibility<br/>2 s timeout]
  L --> P[Parse + Pydantic validate<br/>up to 2 repair turns]
  P -- still invalid --> X2[Fail closed: refused + review]
  P --> G[Guardrails: quote check, marker check,<br/>server-side code check, tool status]
  G --> O[QueryResponse JSON<br/>confidence, missing_information, review flag]
```

Code: `app/agent.py` (orchestration), `retriever.py`, `ingest.py`, `tools.py`, `schema.py`, `prompts.py`, `llm.py`.

## Chunking

- **Section-aware.** Notes split on Subjective/Objective/Assessment/Plan, policies on headings. Sections are hard boundaries because meaning is section-scoped: "MI in 2019" under History is not the same claim as an Assessment entry.
- **Sentence packing to ~120 tokens, 1-sentence overlap.** Small chunks give exact, checkable citations and less distracting context. The overlap keeps a diagnosis next to its qualifier when a long section splits. Every section in this corpus fits in one chunk; the packing path is unit-tested.
- **Contextual header** on every chunk: `title | patient ID | section`. Without it an Assessment chunk doesn't say whose assessment it is.
- **Small-to-big.** A retrieved note chunk brings its neighbouring sections, because MEAT evidence is spread across them (LVEF in Objective, drugs in Plan, diagnosis in Assessment).
- **Documents bigger than the context window.** Nothing is truncated silently: chunks are added by rank under a token budget and `meta.context_truncated` is set. For real charts with hundreds of pages: chunk per encounter with date-of-service metadata, filter by member and DOS window before ranking, and for chart-wide questions map over encounters and reduce with de-duplication, keeping per-claim citations.

## Retrieval and grounding

- In-memory TF-IDF (unigrams + bigrams, light stemming, clinical abbreviation expansion such as CKD → chronic kidney disease). Chosen because codes, drug names and abbreviations are exact tokens here, it is deterministic, and it needs no model download. Production would use hybrid BM25 + clinical embeddings + a reranker behind the same `search()` interface.
- **Notes from two patients never share a context.** An explicit member ID is a hard filter (not a ranking signal); without one, only the best-matching patient's notes are eligible. Patient notes and policies each get their own top-k slots. This fixed a real miss: the audio-only question first retrieved five payer-policy chunks and none of the patient's note, where the visit type is recorded.
- **Three grounding gates.** (1) Retrieval threshold 0.10: off-topic questions score 0 and the eval questions that should reach the model score 0.17–0.51, so "capital of France" and "blood type" (0.085) are refused without an LLM call. (2) Prompt: context-only evidence, explicit refusal and partial semantics. (3) Post-hoc checks: each quote must match the chunk it cites (exactly after normalisation, or at least 85% in order and contiguous for small paraphrases) and may not drop an adjacent negation ("active treatment" quoted from "no active treatment" is rejected); inline markers must point to retrieved chunks or tools that actually ran; an answer with no verified evidence is downgraded and flagged.

## Structured output, tools, and errors

- Two Pydantic schemas: `LLMAnswer` is what the model must return (unknown top-level keys rejected), `QueryResponse` is the API contract (FastAPI `response_model`; JSON Schema in `docs/output_schema.json`). **Server-owned fields never come from the model**: code descriptions, HCC categories, tool status, `evidence_verified`, confidence and the review flag. Codes and HCC numbers the model writes into the answer text are checked against the reference table and tool results.
- Parser: decode from the first `{` with `raw_decode` (tolerates fences and trailing prose), then validate. On failure the exact validation errors go back to the model in a repair turn with tools disabled, at most twice; still invalid → fail closed (refused, flagged). `finish_reason=length` is handled separately by retrying with twice the token budget, because a repair prompt cannot fix truncation.
- Tools use OpenAI-compatible function calling, so OpenAI, Gemini, Groq or Ollama work by changing the base URL. `icd10_lookup` supports search, so the model finds codes in tool data rather than from memory. Tools run in a thread pool with a 2 s timeout; timeouts, bad JSON arguments and unknown tools come back to the model as tool errors. After the model answers, every code is re-checked server-side, unknown codes are dropped, contradictory pairs (I10 + I12.9, I21.9 + I25.2) are flagged, and a code counts as evidenced only if a verified citation from a **clinical note** supports it; a guideline sentence is not evidence.

| Failure mode | Handling (each has a test in `tests/`) |
|---|---|
| Empty or weak retrieval | Refuse before calling the LLM |
| Malformed JSON, schema error, unexpected field | Repair turn ×2, then fail closed |
| Truncated output | Retry with 2× `max_tokens` |
| 429 / 5xx / network | Exponential backoff with jitter, honours `Retry-After`, 3 retries, then HTTP 503 |
| 401 / 400 | Fail fast with HTTP 502, no retry |
| Tool timeout or bad arguments | Error returned to the model, answer downgraded to `partial`, flagged |
| Runaway tool loop | 3 rounds, then `tool_choice=none` forces an answer |
| Fabricated quote, dangling citation | Flagged, confidence capped at 0.5; `partial` if no verified evidence remains |

## Guardrails, human in the loop, PHI

- `confidence` = 0.5 × citation verification + 0.3 × retrieval strength + 0.2 × model self-report, capped at 0.6 for `partial` and 0.5 when any check failed. Model self-report gets the lowest weight because LLM confidence is poorly calibrated. `needs_human_review` is set when the status isn't `answered`, any check failed, confidence is below 0.75, or any code is suggested; `review_reasons` says what to check and `GET /v1/chunks/{id}` opens the cited source.
- **Where a human stays in the loop.** (1) Every code, before it reaches a chart or a payer submission: a certified coder accepts or rejects it. Citation checks prove the evidence exists, not that the conclusion is right (the baseline below suggests I21.9 for the 2019 MI with 0.92 confidence: real quote, wrong conclusion), and RADV liability sits with the submitter. (2) Every refused or partial answer, since someone must find the record or query the provider. (3) Eligibility failures. (4) Any prompt, model or threshold change, gated on evals plus a coder-reviewed sample. The service suggests; it never writes to a chart or submits.
- **PHI, if pointed at real data:** a model endpoint covered by a BAA with zero data retention (or self-hosted in the VPC); de-identify before the prompt (regex redaction of DOB/MRN/phone/SSN/email is implemented here, but production needs a validated de-identification model because names and addresses in free text slip past regex); tokenised member IDs; logs carry request ID, chunk IDs, scores, statuses and token counts but never query or document text (as implemented); encryption in transit and at rest; role-based access with an audit log of who viewed which chart; retrieval limited to the member under review (minimum necessary).

## Evaluation

`evals/eval_set.json` has 10 cases: 7 answerable ones built around coding traps (E11.65 over-coding, I10 vs I12.9, old vs acute MI, an audio-only visit, a problem-list-only diagnosis, a two-tool COPD + eligibility question) and 3 that must refuse or flag (a metformin question the corpus can't answer but a model "knows", an undocumented blood type, an eligibility API timeout). Each case checks status, verified citations to the expected documents, expected and forbidden codes, tools called, the key fact, absence of parametric claims, the review flag, and that no citation is fabricated.

LLM runs use `openai/gpt-oss-120b` on Groq (temperature 0, reasoning effort low); all three prompts were run back to back on the same code. Reports: `evals/results/`.

| Run | Cases passed | Checks passed | Refusal/flag cases | Unsupported citations | Avg latency |
|---|---|---|---|---|---|
| Extractive baseline, no LLM | 2/10 | | 2/3 | 0/12 | <1 s |
| gpt-oss-120b, prompt v1 | 3/10 | 34/44 | 3/3 | 3/21 | 3.3 s |
| gpt-oss-120b, prompt v2 | 4/10 | 37/44 | 3/3 | 0/17 | 2.3 s |
| **gpt-oss-120b, prompt v3** | **8/10** | **41/44** | **3/3** | **0/19** | **1.5 s** |

- **Why v1 and v2 score low although most answers are right.** The model put its sources in `citations` but wrote no `[chunk_id]` markers in the answer, so the marker check flagged every answer and capped confidence at 0.5. It also cited only the policy for patient facts ("the MI was in 2019"). The guardrails did their job; the prompt hadn't shown the format. v3 adds a fictional worked example and the rule "cite the note for every patient fact"; confidence on correct answers went from 0.50 to 0.89–1.00.
- **The two v3 failures.** (1) `eligibility_tool_timeout`: the model refused without calling the eligibility tool ("date of service is missing"). That is a regression I introduced: after the first run I told rule 10 to pass the encounter's date of service, and with no encounter in context the model treated the date as required. Next change: say the date is optional. (2) `audio_only_visit`: the answer is right ("no, audio-only is not acceptable") but cites only the payer policy for the visit type and marks itself `partial` over an enrollment caveat nobody asked about.
- **Variance.** In an earlier run on near-identical prompts, v1 and v2 each scored 5/10. With 10 cases, ±1–2 cases is noise; the v2 → v3 jump is not.
- **Baseline.** It only quotes sentences, so it never fabricates, but it can't reason: it answers the metformin trap because lexical overlap with one patient's plan looks like support, and lists I10 beside I12.9 because both appear in the cited sentence.

## Cost, latency, scale

- A question that uses a tool costs 2 LLM calls (the tool result needs a second pass): about 3–4k input and 0.3–0.5k output tokens (system prompt 600, tool schemas 230, context 350–800 per call). At $0.40/$1.60 per million tokens (GPT-4.1 mini list price) that is about $0.002 per question; at $1/$5 (mid tier) about $0.006. Exact counts are returned in `meta`.
- Measured on the v3 eval with gpt-oss-120b on Groq: 3.2k input and 0.26k output tokens per question on average, 1.5 s end to end (5 s worst case, with two tool rounds). Retrieval and guardrails take under 5 ms.
- Thousands of documents a day: ingest and index offline in batches with incremental upserts; move the index to pgvector or OpenSearch with member and DOS filters; the service is stateless, so scale workers horizontally behind a queue with a rate-limit-aware concurrency cap; use the provider's Batch API for retrospective review (half price) and prompt caching for the static prefix. 10,000 documents a day at $0.002–0.006 is roughly $20–60 a day.

## Known limitations

The eval set has 10 cases, so differences of 1–2 cases are noise. Lexical retrieval misses paraphrases that share no terms, and the 0.10 threshold is calibrated on 10 questions. Quote verification proves a quote exists, not that it entails the claim (no NLI or judge step yet). Regex de-identification misses names and addresses. The ICD/HCC table is a 21-code illustrative subset; V28 categories must be checked against the CMS files. No per-request deadline across retries, so a slow provider can hold a request for minutes. No authentication, persistence or async processing.

## Productionising inside RAAPID

1. Run behind RAAPID's gateway with SSO and role-based access, inside the HIPAA VPC, against a BAA-covered model endpoint.
2. Real data plane: chart ingestion (OCR → encounter and section parser), hybrid index with member/DOS filters, official ICD-10-CM and CMS-HCC tables versioned by payment year.
3. Eval-gated releases: grow the eval set from coder-adjudicated charts and run it in CI on every prompt, model or threshold change; block on regressions.
4. Observability per request ID: retrieval, tool calls, tokens, latency; dashboards for refusal, review, repair and **coder override rate** (the best online hallucination signal) and cost per chart.
5. Coder workflow: suggestions appear in the coder UI with highlighted evidence; accept/reject decisions are captured as labelled data for the eval set.
