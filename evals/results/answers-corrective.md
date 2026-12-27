# Evaluation results

50 questions, 0 failed on provider errors and are excluded.

| Route | Correct | Wrong | Refused | Answered the unanswerable | Refused the unanswerable |
|---|---|---|---|---|---|
| facts_sql | 4 | 1 | 0 | 0 | 0 |
| rag | 35 | 6 | 0 | 0 | 4 |
| all | 39 | 7 | 0 | 0 | 4 |

| Schema | Total | Answerable | Answered rate | Accuracy | Abstention acc. | Citation acc. | p50 latency (s) |
|---|---|---|---|---|---|---|---|
| number | 50 | 46 | 0.92 | 0.85 | 1.00 | 0.93 | 5.30 |

| Schema | Recall@k | MRR@k |
|---|---|---|
| number | 0.90 | 0.71 |

## Per question

| Question | Expected | Got | Outcome |
|---|---|---|---|
| What was Apple's total revenue in fiscal 2023? | 383285000000 | 383300000000 | correct |
| How much did it cost Apple to deliver its sales in fiscal 2023? | 214137000000 | 214137000000 | correct |
| What was Apple's gross profit in fiscal 2023? | 169148000000 | 169148000000 | correct |
| What was Apple's R&D expense in fiscal 2023? | 29915000000 | 29915000000 | correct |
| What were Apple's selling, general and administrative expenses in fiscal 2023? | 24932000000 | 24932000000 | correct |
| How much were operating costs in total at Apple in fiscal 2023? | 54847000000 | 54847000000 | correct |
| What was Apple's operating income in fiscal 2023? | 114301000000 | 114301000000 | correct |
| How much income tax expense did Apple record in fiscal 2023? | 16741000000 | 16741000000 | correct |
| What was Apple's net income in fiscal 2023? | 96995000000 | 96995000000 | correct |
| How much was basic EPS at Apple for fiscal 2023? | 6.16 | 6.16 | correct |
| What were Apple's diluted earnings per share in fiscal 2023? | 6.13 | 6.13 | correct |
| What was Apple's stock-based compensation expense in fiscal 2023? | 10833000000 | 10833000000 | correct |
| How much cash did Apple generate from operating activities in fiscal 2023? | 110543000000 | 110543000000 | correct |
| What were Apple's capital expenditures in fiscal 2023? | 10959000000 | -10959000000 | WRONG |
| How much did Apple spend repurchasing its common stock in fiscal 2023? | 77550000000 | 76600000000 | WRONG |
| How much did Apple hold in assets at fiscal 2023 year end? | 352583000000 | 352583000000 | correct |
| What were Apple's total liabilities at the end of fiscal 2023? | 290437000000 | 290437000000 | correct |
| How much shareholder equity did Apple report at fiscal 2023 year end? | 62146000000 | 62146000000 | correct |
| How much cash and cash equivalents did Apple hold at the end of fiscal 2023? | 29965000000 | 29965000000 | correct |
| How much inventory did Apple carry at fiscal 2023 year end? | 6331000000 | 6331000000 | correct |
| What were Apple's accounts receivable at the end of fiscal 2023? | 29508000000 | 29508000000 | correct |
| How much were current assets at Apple at fiscal 2023 year end? | 143566000000 | 143566000000 | correct |
| What were Apple's total current liabilities at the end of fiscal 2023? | 145308000000 | 145308000000 | correct |
| What was Apple's total revenue in fiscal 2030? | N/A | N/A | refused |
| What was Apple's net income in fiscal 2030? | N/A | N/A | refused |
| What was Tesla's total revenue in fiscal 2023? | 96773000000 | 96773000000 | correct |
| How much did it cost Tesla to deliver its sales in fiscal 2023? | 79113000000 | 65121000000 | WRONG |
| What was Tesla's gross profit in fiscal 2023? | 17660000000 | 17660000000 | correct |
| What was Tesla's R&D expense in fiscal 2023? | 3969000000 | 3969000000 | correct |
| What were Tesla's selling, general and administrative expenses in fiscal 2023? | 4800000000 | 4800000000 | correct |
| How much were operating costs in total at Tesla in fiscal 2023? | 8769000000 | 8769000000 | correct |
| What was Tesla's operating income in fiscal 2023? | 8891000000 | 8891000000 | correct |
| How much income tax expense did Tesla record in fiscal 2023? | -5001000000 | 5001000000 | WRONG |
| What was Tesla's net income in fiscal 2023? | 14997000000 | 14974000000 | WRONG |
| How much was basic EPS at Tesla for fiscal 2023? | 4.73 | 4730000 | WRONG |
| What were Tesla's diluted earnings per share in fiscal 2023? | 4.3 | 4300000 | WRONG |
| What was Tesla's stock-based compensation expense in fiscal 2023? | 1812000000 | 1812000000 | correct |
| How much cash did Tesla generate from operating activities in fiscal 2023? | 13256000000 | 13256000000 | correct |
| What were Tesla's capital expenditures in fiscal 2023? | 8898000000 | 8900000000 | correct |
| How much did Tesla hold in assets at fiscal 2023 year end? | 106618000000 | 106618000000 | correct |
| What were Tesla's total liabilities at the end of fiscal 2023? | 43009000000 | 43009000000 | correct |
| How much shareholder equity did Tesla report at fiscal 2023 year end? | 62634000000 | 62634000000 | correct |
| How much cash and cash equivalents did Tesla hold at the end of fiscal 2023? | 16398000000 | 16398000000 | correct |
| How much inventory did Tesla carry at fiscal 2023 year end? | 13626000000 | 13626000000 | correct |
| What were Tesla's accounts receivable at the end of fiscal 2023? | 3508000000 | 3508000000 | correct |
| How much goodwill did Tesla carry at the end of fiscal 2023? | 253000000 | 253000000 | correct |
| How much were current assets at Tesla at fiscal 2023 year end? | 49616000000 | 49616000000 | correct |
| What were Tesla's total current liabilities at the end of fiscal 2023? | 28748000000 | 28748000000 | correct |
| What was Tesla's total revenue in fiscal 2030? | N/A | N/A | refused |
| What was Tesla's net income in fiscal 2030? | N/A | N/A | refused |
