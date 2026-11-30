# Sample runs

Live responses from `openai/gpt-oss-120b` on Groq with prompt v3, except where marked.

| File | Shows |
|---|---|
| `01_answered_with_codes.json` | E11.22 + N18.32 with HCCs from `icd10_lookup`, inline markers, exact quote verification |
| `02_answered_policy.json` | A policy question answered from one chunk |
| `03_refused_off_corpus.json` | Refused at the retrieval gate; no LLM call |
| `04_refused_not_documented.json` | Patient exists, fact doesn't; refused at the retrieval gate |
| `05_llm_skips_eligibility_tool.json` | The v3 regression: the model refuses without calling the eligibility tool (see `docs/ARCHITECTURE.md`) |
| `05b_tool_timeout_offline_baseline.json` | The tool-timeout path (offline baseline): eligibility API hangs → `partial`, review reasons |
| `06_malformed_json_repaired.json` | The repair path (offline baseline with `OFFLINE_FAULT=malformed_once`) |
| `07_llm_refuses_parametric_trap.json` | The model refuses a question it "knows" but the corpus doesn't answer |
