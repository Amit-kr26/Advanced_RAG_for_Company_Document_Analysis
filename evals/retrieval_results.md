| Retrieval (29 questions) | Hit@5 | MRR@5 | Seconds per query |
|---|---|---|---|
| Dense only | 0.72 | 0.51 | 0.03 |
| BM25 only | 0.76 | 0.42 | 0.00 |
| Hybrid (RRF) | 0.90 | 0.63 | 0.01 |
| Hybrid + cross-encoder | 0.79 | 0.54 | 4.38 |
| Hybrid + query decomposition | 0.86 | 0.60 | 78.82 |

Decomposition was run separately; 2 of 29 model calls failed and fell back to the plain question. Its time is model latency.
