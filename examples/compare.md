# RAG regression check: candidate vs baseline

**FAIL: Context recall, Context precision, Faithfulness, Answer F1**

| Metric | Baseline | Candidate | Delta | 95% CI | Allowed drop | |
|---|---:|---:|---:|---|---:|---|
| Context recall | 1.000 | 0.750 | -0.250 | [-0.500, -0.050] | 0.02 | regressed |
| Context precision | 0.550 | 0.400 | -0.150 | [-0.300, -0.050] | 0.02 | regressed |
| MRR | 1.000 | 0.750 | -0.250 | [-0.500, +0.000] | 0.02 |  |
| Faithfulness | 1.000 | 0.600 | -0.400 | [-0.700, -0.100] | 0.02 | regressed |
| Answer F1 | 0.911 | 0.677 | -0.234 | [-0.463, -0.057] | 0.02 | regressed |
| Number grounding | 1.000 | 0.750 | -0.250 | [-0.500, +0.000] | 0.02 |  |
| Citation validity | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0.02 |  |
| Correct refusals | 1.000 | 0.833 | -0.167 | [-0.417, +0.000] | 0.02 |  |

## Biggest per-question drops

- **q09**: Faithfulness -1.00, Answer F1 -1.00, Number grounding -1.00 (numbers not in context: 24)
- **q03**: Faithfulness -1.00, Answer F1 -0.44, Number grounding -1.00 (numbers not in context: 25)
- **q05**: Faithfulness -1.00, Answer F1 -0.29, Number grounding -1.00 (numbers not in context: 49)
- **q07**: Faithfulness -1.00, Answer F1 -0.61
- **q11**: Correct refusals -1.00
- **q12**: Correct refusals -1.00
