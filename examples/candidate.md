# RAG evaluation: candidate

12 questions, judge: lexical, missing answers: 0

| Metric | Mean | n |
|---|---:|---:|
| Context recall | 0.750 | 10 |
| Context precision | 0.400 | 10 |
| MRR | 0.750 | 10 |
| Faithfulness | 0.583 | 12 |
| Answer F1 | 0.677 | 10 |
| Number grounding | 0.750 | 12 |
| Citation validity | 1.000 | 12 |
| Correct refusals | 0.833 | 12 |

## Questions to look at

- **q03**: numbers not in any context: 25; unsupported: "Express shipping costs 25 euros and arrives the next day [1]."
- **q05**: numbers not in any context: 49; unsupported: "A standard service costs 49 euros [1]."
- **q07**: unsupported: "The battery is covered for 3 years [1]."
- **q09**: numbers not in any context: 24; unsupported: "Yes, you can spread the payment over 24 months [1]."
- **q12**: unsupported: "Yes, bikes can be rented in any store [1]."
