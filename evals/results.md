# Evaluation results

37 questions over the Apple and Tesla FY2023 annual reports (`golden.jsonl`).

| Schema | Answerable | Correct | Wrong value given | No answer | Unanswerable questions correctly refused |
|---|---|---|---|---|---|
| number | 25 | 21 | 0 | 4 | 5 of 5 |
| name | 4 | 3 | 0 | 1 | 1 of 1 |
| comparative | 2 | 2 | 0 | 0 | - |
| **total** | **31** | **26 (84%)** | **0** | **5** | **6 of 6** |

How to read this:

- The set was also used to find bugs, which were then fixed. It is a development set, not a held-out benchmark.
- The golden answers were written by hand from the parsed filings.
- Combined from two runs: a full run, then a re-run of the two comparisons and two questions that had failed on provider errors, after the comparison fixes.
- Retrieval over the model-backed questions of the full run: Recall@10 0.78 (number) and 0.89 (name); MRR@10 0.63 and 0.88.
- Six answers came from the table lookup, in well under a second. Model-backed answers took one to several minutes on the free-tier chat model used here, so latency says little about the application.
