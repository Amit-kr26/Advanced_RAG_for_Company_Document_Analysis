# Evaluation results

50 questions, 0 failed on provider errors and are excluded.

| Route | Correct | Wrong | Refused | Answered the unanswerable | Refused the unanswerable |
|---|---|---|---|---|---|
| facts_sql | 8 | 2 | 0 | 0 | 0 |
| rag | 24 | 4 | 7 | 0 | 5 |
| all | 32 | 6 | 7 | 0 | 5 |

| Schema | Total | Answerable | Answered rate | Accuracy | Abstention acc. | Citation acc. | p50 latency (s) |
|---|---|---|---|---|---|---|---|
| number | 50 | 45 | 0.76 | 0.71 | 1.00 | 0.76 | 4.33 |

| Schema | Recall@k | MRR@k |
|---|---|---|
| number | 0.68 | 0.54 |

## Per question

| Question | Expected | Got | Outcome |
|---|---|---|---|
| What was Microsoft's total revenue in fiscal 2023? | 211915000000 | 211915000000 | correct |
| How much did it cost Microsoft to deliver its sales in fiscal 2023? | 65863000000 | N/A | invalid_evidence |
| What was Microsoft's gross profit in fiscal 2023? | 146052000000 | 146052000000 | correct |
| What was Microsoft's R&D expense in fiscal 2023? | 27195000000 | 27195000000 | correct |
| What was Microsoft's operating income in fiscal 2023? | 88523000000 | 88523000000 | correct |
| How much income tax expense did Microsoft record in fiscal 2023? | 16950000000 | 16950000000 | correct |
| What was Microsoft's net income in fiscal 2023? | 72361000000 | 72361000000 | correct |
| How much was basic EPS at Microsoft for fiscal 2023? | 9.72 | 9720000 | WRONG |
| What were Microsoft's diluted earnings per share in fiscal 2023? | 9.68 | 9.68 | correct |
| What was Microsoft's stock-based compensation expense in fiscal 2023? | 9611000000 | 9611000000 | correct |
| What were Microsoft's capital expenditures in fiscal 2023? | 28107000000 | N/A | not_found |
| How much did Microsoft spend repurchasing its common stock in fiscal 2023? | 22245000000 | 18400000000 | WRONG |
| How much did Microsoft hold in assets at fiscal 2023 year end? | 411976000000 | 411976000000 | correct |
| What were Microsoft's total liabilities at the end of fiscal 2023? | 205753000000 | 205753000000 | correct |
| How much shareholder equity did Microsoft report at fiscal 2023 year end? | 206223000000 | 206223000000 | correct |
| How much cash and cash equivalents did Microsoft hold at the end of fiscal 2023? | 34704000000 | 34704000000 | correct |
| How much inventory did Microsoft carry at fiscal 2023 year end? | 2500000000 | N/A | not_found |
| What were Microsoft's accounts receivable at the end of fiscal 2023? | 48688000000 | -4087000000 | WRONG |
| What was the net book value of Microsoft's property and equipment at fiscal 2023 year end? | 95641000000 | 95641000000 | correct |
| How much goodwill did Microsoft carry at the end of fiscal 2023? | 67886000000 | 67886000000 | correct |
| How much were current assets at Microsoft at fiscal 2023 year end? | 184257000000 | 184257000000 | correct |
| What were Microsoft's total current liabilities at the end of fiscal 2023? | 104149000000 | 104149000000 | correct |
| What was Microsoft's total revenue in fiscal 2030? | N/A | N/A | refused |
| What was Microsoft's net income in fiscal 2030? | N/A | N/A | refused |
| How much cash and cash equivalents did Microsoft hold at the end of fiscal 2030? | N/A | N/A | refused |
| How much did it cost NVIDIA to deliver its sales in fiscal 2024? | 16621000000 | N/A | not_found |
| What was NVIDIA's gross profit in fiscal 2024? | 44301000000 | 44301000000 | correct |
| What was NVIDIA's R&D expense in fiscal 2024? | 8675000000 | 8675000000 | correct |
| How much were operating costs in total at NVIDIA in fiscal 2024? | 11329000000 | 11329000000 | correct |
| What was NVIDIA's operating income in fiscal 2024? | 32972000000 | 32972000000 | correct |
| How much income tax expense did NVIDIA record in fiscal 2024? | 4058000000 | 4058000000 | correct |
| What was NVIDIA's net income in fiscal 2024? | 29760000000 | 29760000000 | correct |
| How much was basic EPS at NVIDIA for fiscal 2024? | 12.05 | N/A | not_found |
| What were NVIDIA's diluted earnings per share in fiscal 2024? | 11.93 | 11.93 | correct |
| What was NVIDIA's stock-based compensation expense in fiscal 2024? | 3549000000 | 3549000000 | correct |
| How much cash did NVIDIA generate from operating activities in fiscal 2024? | 28090000000 | 28090000000 | correct |
| What were NVIDIA's capital expenditures in fiscal 2024? | 1069000000 | N/A | not_found |
| How much did NVIDIA spend repurchasing its common stock in fiscal 2024? | 9533000000 | 9700000000 | WRONG |
| How much did NVIDIA hold in assets at fiscal 2024 year end? | 65728000000 | 65728000000 | correct |
| What were NVIDIA's total liabilities at the end of fiscal 2024? | 22750000000 | 22750000000 | correct |
| How much shareholder equity did NVIDIA report at fiscal 2024 year end? | 42978000000 | 42978000000 | correct |
| How much cash and cash equivalents did NVIDIA hold at the end of fiscal 2024? | 7280000000 | 7280000000 | correct |
| How much inventory did NVIDIA carry at fiscal 2024 year end? | 5282000000 | N/A | not_found |
| What were NVIDIA's accounts receivable at the end of fiscal 2024? | 9999000000 | -6172000000 | WRONG |
| What was the net book value of NVIDIA's property and equipment at fiscal 2024 year end? | 3914000000 | 3914000000 | correct |
| How much goodwill did NVIDIA carry at the end of fiscal 2024? | 4430000000 | 4400000000 | WRONG |
| How much were current assets at NVIDIA at fiscal 2024 year end? | 44345000000 | 44345000000 | correct |
| What were NVIDIA's total current liabilities at the end of fiscal 2024? | 10631000000 | 10631000000 | correct |
| What was NVIDIA's total revenue in fiscal 2031? | N/A | N/A | refused |
| What was NVIDIA's net income in fiscal 2031? | N/A | N/A | refused |
