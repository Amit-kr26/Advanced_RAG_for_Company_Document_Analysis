# Evaluation results

37 questions, 0 failed on provider errors and are excluded.

| Route | Correct | Wrong | Refused | Answered the unanswerable | Refused the unanswerable |
|---|---|---|---|---|---|
| facts_sql | 10 | 0 | 0 | 0 | 0 |
| rag | 21 | 0 | 0 | 0 | 6 |
| all | 31 | 0 | 0 | 0 | 6 |

| Schema | Total | Answerable | Answered rate | Accuracy | Abstention acc. | Citation acc. | p50 latency (s) |
|---|---|---|---|---|---|---|---|
| number | 30 | 25 | 0.83 | 1.00 | 1.00 | 1.00 | 4.30 |
| name | 5 | 4 | 0.80 | 1.00 | 1.00 | 1.00 | 5.73 |
| comparative | 2 | 2 | 1.00 | 1.00 | - | - | 10.64 |

| Schema | Recall@k | MRR@k |
|---|---|---|
| number | 1.00 | 0.86 |
| name | 0.95 | 1.00 |

## Per question

| Question | Expected | Got | Outcome |
|---|---|---|---|
| What was Apple's total net sales in fiscal 2023? | 383285000000 | 383285000000 | correct |
| What was Apple's total net sales in fiscal 2022? | 394328000000 | 394328000000 | correct |
| What was Apple's net income in fiscal 2023? | 96995000000 | 96995000000 | correct |
| What was Apple's operating income in fiscal 2023? | 114301000000 | 114301000000 | correct |
| How much did Apple spend on research and development in fiscal 2023? | 29915000000 | 29915000000 | correct |
| What was Apple's gross margin in dollars in fiscal 2023? | 169148000000 | 169148000000 | correct |
| What were iPhone net sales in fiscal 2023? | 200583000000 | 200583000000 | correct |
| What were Mac net sales in fiscal 2023? | 29357000000 | 29357000000 | correct |
| What were Apple's Services net sales in fiscal 2023? | 85200000000 | 85200000000 | correct |
| What were Apple's total assets at the end of fiscal 2023? | 352583000000 | 352583000000 | correct |
| What were Apple's total liabilities at the end of fiscal 2023? | 290437000000 | 290437000000 | correct |
| How much cash and cash equivalents did Apple hold at the end of fiscal 2023? | 29965000000 | 29965000000 | correct |
| What dividends per share did Apple declare in fiscal 2023? | 0.94 | 0.94 | correct |
| How many full-time equivalent employees did Apple have as of September 30, 2023? | 161000 | 161000 | correct |
| Who is Apple's independent auditor? | Ernst & Young LLP | Ernst & Young LLP | correct |
| In which city is Apple headquartered? | Cupertino | Cupertino | correct |
| What were Tesla's total revenues in 2023? | 96773000000 | 96773000000 | correct |
| What were Tesla's total automotive revenues in 2023? | 82419000000 | 82419000000 | correct |
| What was Tesla's income from operations in 2023? | 8891000000 | 8891000000 | correct |
| What was Tesla's net income attributable to common stockholders in 2023? | 14997000000 | 14997000000 | correct |
| How much did Tesla spend on research and development in 2023? | 3969000000 | 3969000000 | correct |
| What were Tesla's total assets as of December 31, 2023? | 106618000000 | 106618000000 | correct |
| What were Tesla's total liabilities as of December 31, 2023? | 43009000000 | 43009000000 | correct |
| How much cash and cash equivalents did Tesla hold at the end of 2023? | 16398000000 | 16398000000 | correct |
| How many vehicles did Tesla deliver in 2023? | 1808581 | 1808581 | correct |
| How many employees did Tesla have worldwide as of December 31, 2023? | 140473 | 140473 | correct |
| How many GWh of energy storage products did Tesla deploy in 2023? | 14.72 | 14.72 | correct |
| Who is Tesla's independent auditor? | PricewaterhouseCoopers LLP | PricewaterhouseCoopers LLP | correct |
| In which city is Tesla headquartered? | Austin | Austin | correct |
| Which company had higher total revenue in 2023, "Apple" or "Tesla"? | Apple | Apple | correct |
| Which company spent less on research and development in 2023, "Apple" or "Tesla"? | Tesla | Tesla | correct |
| What was Apple's net income in fiscal 2030? | N/A | N/A | refused |
| How many vehicles did Apple deliver in 2023? | N/A | N/A | refused |
| What were Tesla's iPhone net sales in 2023? | N/A | N/A | refused |
| What dividend per share did Tesla declare in 2023? | N/A | N/A | refused |
| How much revenue did Tesla earn from cloud computing subscriptions to banks in 2023? | N/A | N/A | refused |
| Who is the Chief Executive Officer of Alphabet? | N/A | N/A | refused |
