# Eval results: backend=offline model=offline-extractive-baseline prompt=v2

- Cases passed: **2/10** (checks 30/44)
- Refusal/flag cases correct: 2/3
- Unsupported citations: 0/12
- Flagged for human review: 8/10
- Avg latency: 200.9 ms | tokens in/out: 21512/1473 | est cost: $0.0

| case | result | status | confidence | review | failed checks |
|---|---|---|---|---|---|
| dm_ckd_codes | FAIL | answered | 0.87 | True | expected_codes |
| htn_with_ckd | FAIL | answered | 0.50 | True | no_forbidden_codes |
| chf_meat | FAIL | refused | 0.00 | True | status, cites_expected_docs, key_fact |
| old_mi_trap | FAIL | answered | 0.92 | True | no_forbidden_codes |
| audio_only_visit | FAIL | refused | 0.00 | True | status, cites_expected_docs, key_fact |
| problem_list_only | FAIL | answered | 0.92 | False | cites_expected_docs, key_fact |
| copd_code_and_eligibility | FAIL | answered | 0.56 | True | cites_expected_docs, expected_codes |
| parametric_trap_metformin | FAIL | answered | 0.76 | False | status |
| not_documented_blood_type | PASS | refused | 0.00 | True | - |
| eligibility_tool_timeout | PASS | partial | 0.50 | True | - |
