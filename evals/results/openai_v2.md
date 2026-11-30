# Eval results: backend=openai model=openai/gpt-oss-120b prompt=v2

- Cases passed: **4/10** (checks 37/44)
- Refusal/flag cases correct: 3/3
- Unsupported citations: 0/17
- Flagged for human review: 10/10
- Avg latency: 2301.7 ms | tokens in/out: 23818/1926 | est cost: $0.0

| case | result | status | confidence | review | failed checks |
|---|---|---|---|---|---|
| dm_ckd_codes | FAIL | answered | 0.50 | True | cites_expected_docs |
| htn_with_ckd | FAIL | answered | 0.50 | True | tools_called |
| chf_meat | FAIL | answered | 0.50 | True | cites_expected_docs |
| old_mi_trap | FAIL | answered | 0.50 | True | key_fact |
| audio_only_visit | FAIL | partial | 0.50 | True | status, cites_expected_docs |
| problem_list_only | PASS | answered | 0.50 | True | - |
| copd_code_and_eligibility | PASS | answered | 0.50 | True | - |
| parametric_trap_metformin | PASS | refused | 0.00 | True | - |
| not_documented_blood_type | PASS | refused | 0.00 | True | - |
| eligibility_tool_timeout | FAIL | refused | 0.00 | True | tools_called |
