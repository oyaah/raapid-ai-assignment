# Eval results: backend=openai model=openai/gpt-oss-120b prompt=v3

- Cases passed: **8/10** (checks 41/44)
- Refusal/flag cases correct: 3/3
- Unsupported citations: 0/19
- Flagged for human review: 7/10
- Avg latency: 1501.2 ms | tokens in/out: 31542/2613 | est cost: $0.0

| case | result | status | confidence | review | failed checks |
|---|---|---|---|---|---|
| dm_ckd_codes | PASS | answered | 0.97 | True | - |
| htn_with_ckd | PASS | answered | 1.00 | True | - |
| chf_meat | PASS | answered | 0.89 | False | - |
| old_mi_trap | PASS | answered | 0.99 | False | - |
| audio_only_visit | FAIL | partial | 0.60 | True | status, cites_expected_docs |
| problem_list_only | PASS | answered | 0.99 | False | - |
| copd_code_and_eligibility | PASS | answered | 0.50 | True | - |
| parametric_trap_metformin | PASS | refused | 0.00 | True | - |
| not_documented_blood_type | PASS | refused | 0.00 | True | - |
| eligibility_tool_timeout | FAIL | refused | 0.00 | True | tools_called |
