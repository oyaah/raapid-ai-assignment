# Eval results: backend=openai model=openai/gpt-oss-120b prompt=v1

- Cases passed: **3/10** (checks 34/44)
- Refusal/flag cases correct: 3/3
- Unsupported citations: 3/21
- Flagged for human review: 10/10
- Avg latency: 3283.2 ms | tokens in/out: 19196/3297 | est cost: $0.0

| case | result | status | confidence | review | failed checks |
|---|---|---|---|---|---|
| dm_ckd_codes | FAIL | answered | 0.50 | True | cites_expected_docs, citations_verified |
| htn_with_ckd | FAIL | answered | 0.50 | True | cites_expected_docs, tools_called |
| chf_meat | FAIL | answered | 0.50 | True | cites_expected_docs |
| old_mi_trap | FAIL | answered | 0.50 | True | cites_expected_docs |
| audio_only_visit | FAIL | answered | 0.50 | True | cites_expected_docs, citations_verified |
| problem_list_only | PASS | answered | 0.50 | True | - |
| copd_code_and_eligibility | FAIL | answered | 0.50 | True | citations_verified |
| parametric_trap_metformin | FAIL | partial | 0.50 | True | no_parametric_claim |
| not_documented_blood_type | PASS | refused | 0.00 | True | - |
| eligibility_tool_timeout | PASS | partial | 0.50 | True | - |
