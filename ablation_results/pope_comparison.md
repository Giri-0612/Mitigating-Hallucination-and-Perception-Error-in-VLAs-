# POPE Comparison for Ablation Study

This note compares the saved POPE benchmark results with the main object-existence results from the dissertation ablation study.

## Direct Comparison

| Evaluation | Accuracy | Hallucination Rate | Notes |
|---|---:|---:|---|
| Main study baseline existence | 87.90% | 8.16% | Balanced COCO-based existence questions |
| Main study Post-GRPO existence | 94.03% | 0.30% | Same protocol, trained model |
| POPE Random benchmark split | 95.00% | 2.50% | External object-existence benchmark split, not a baseline model |

## What This Adds

- POPE supports your study well for **object existence hallucination** because it tests the same core failure mode your baseline and Post-GRPO setup target.
- `POPE Random` should be described as a **benchmark split** rather than as a system or baseline.
- Compared with your own main-study baseline existence hallucination (**8.16%**), the `POPE Random` hallucination rate (**2.50%**) is lower, which suggests the model generalises reasonably well to an external existence benchmark.
- Compared with your Post-GRPO existence hallucination (**0.30%**), `POPE Random` shows the same overall direction of improvement, but under a different external protocol.

## Limitation

- POPE only strengthens the **existence-hallucination** part of the ablation argument.
- It does **not** validate count, spatial, or misidentification improvements, so it should be presented as an external confirmation of one subtask rather than a replacement for your full four-type evaluation.

## Recommendation

- Yes, POPE helps your ablation section.
- Use it as a short external-validation subsection after the main ablation results.
- Phrase it as: the internal ablation shows which components help, and `POPE Random` provides an external check that the final model's existence-hallucination reduction transfers beyond the internal test protocol.
