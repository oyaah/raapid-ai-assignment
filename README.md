# RAAPID Applied AI take-home: grounded clinical QA micro-service

A FastAPI service that answers questions over synthetic clinical notes and coding/payer policies **only from retrieved evidence**, calls tools (ICD-10 lookup, eligibility API) inside the reasoning loop, and returns schema-validated JSON with verified citations, a confidence score, missing-information fields and a human-review flag.

- Architecture and design note (Task 1): [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Prompt v1 → v2 and agent logic: [`docs/PROMPTS.md`](docs/PROMPTS.md)
- Task 2 written answers: [`docs/TASK2.md`](docs/TASK2.md)
- Eval set and results: [`evals/eval_set.json`](evals/eval_set.json), [`evals/results/`](evals/results/)
- Output JSON Schema: [`docs/output_schema.json`](docs/output_schema.json); sample responses: [`docs/sample_runs/`](docs/sample_runs/)

All documents, members and identifiers are synthetic. No real PHI.

## Run it

Requires Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add an LLM key, or leave LLM_BACKEND=offline
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API, or:

```bash
curl -s localhost:8000/v1/query -H 'Content-Type: application/json' \
  -d '{"query": "What ICD-10 codes are supported for MOCK-1001'"'"'s diabetes and kidney disease, and which HCCs do they map to?"}' | python3 -m json.tool
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/query` | `{"query": "...", "member_id": "MOCK-1001" (optional), "top_k": 5 (optional)}` → `QueryResponse` |
| `GET /v1/chunks/{chunk_id}` | Opens a cited chunk so a reviewer can check the source |
| `GET /health` | Backend, model, prompt version, chunk count |

CLI: `python -m app.cli "your question" [--member-id MOCK-1001] [--backend offline|openai] [--prompt v1|v2]`

### LLM backends

`LLM_BACKEND=openai` talks to any OpenAI-compatible Chat Completions endpoint (OpenAI, Google Gemini, Groq, Ollama). Presets are in `.env.example`; a free Gemini key from Google AI Studio is enough.

`LLM_BACKEND=offline` is a deterministic extractive baseline. It quotes the best-matching context sentences and calls tools by keyword. It is **not a model**: it lets the pipeline, tests and evals run without a key and gives the LLM a floor to beat.

## Tests and evals

```bash
pytest -q                                                   # 34 tests, no network or key needed
python -m evals.run_evals --backend offline                 # baseline
python -m evals.run_evals --backend openai --prompt v1 v2   # LLM, both prompt versions
```

Tests cover each failure path: off-corpus refusal without an LLM call, malformed JSON repair, unexpected fields, repair exhaustion (fail closed), fabricated quotes, quotes that drop a negation, dangling citations, tool-only answers, invalid codes, contradictory codes, wrong HCCs in the answer text, codes with no note evidence, tool timeout, bad tool arguments, truncated output, the bounded tool loop, 429 retry with `Retry-After`, no retry on 401, and a full tool loop over HTTP against a stub provider.

## Layout

```
app/
  main.py          FastAPI endpoints
  agent.py         orchestration: retrieve → tool loop → validate/repair → guardrails
  retriever.py     in-memory TF-IDF vector store, member filter, neighbour expansion
  ingest.py        PHI redaction, section-aware chunking
  tools.py         icd10_lookup, check_member_eligibility, timeout-bounded runner
  schema.py        LLM contract and API response models (Pydantic)
  prompts.py       system prompts v1 and v2, repair prompt
  llm.py           OpenAI-compatible client with retries and backoff
  offline_llm.py   extractive baseline / test double
  corpus/          8 synthetic documents (5 notes, 3 policies)
evals/             eval set, runner, results
tests/             pytest suite
docs/              design note, prompts, Task 2, JSON Schema, sample runs
```

## Walkthrough video outline (about 8 minutes)

1. **Architecture (1 min):** the diagram in `docs/ARCHITECTURE.md`; the corpus; how a chunk looks (`GET /v1/chunks/note_004-c1`, with PHI redacted).
2. **Happy path (2 min):** in `/docs`, ask the MOCK-1001 diabetes coding question. Walk through the JSON: inline `[chunk_id]` markers, `verification: exact`, codes with HCCs from `icd10_lookup`, `tool_calls`, confidence, token counts, cost and latency in `meta`.
3. **Refusal and flag paths (2 min):** "What is the capital of France?" (refused before any LLM call, `llm_calls: 0`); "What is the maximum metformin dose for a patient with eGFR below 30?" (passes retrieval, so the model has to refuse: a related fact is not support); "Is member MOCK-9999 eligible…?" (eligibility API times out → `partial`, `needs_human_review`, reasons listed).
4. **Repair path (1 min):** `OFFLINE_FAULT=malformed_once python -m app.cli "Are audio-only telephone visits acceptable?"` shows `repair_attempts: 1`; then `pytest -q`.
5. **Evals (1.5 min):** run v1 and v2 live, open one failed case and explain it.
6. **Human in the loop, PHI, cost, next steps (0.5 min).**
