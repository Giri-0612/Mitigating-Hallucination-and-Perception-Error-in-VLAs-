# Ablation Study from Final Model Results

This ablation study was generated directly from `final_results/dissertation_complete_results (1).json` in the `MC` workspace.

## Method Comparison

| Method | Overall Acc | Overall Hall | Exist Hall | Count Acc | Spatial Acc | Misid F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 58.94% | 31.44% | 8.16% | 75.02% | 45.28% | 27.56% |
| CoT + Self-Verify | 63.65% | 22.02% | 1.29% | 77.13% | 48.00% | 35.29% |
| Full Pipeline | 73.97% | 20.67% | 1.35% | 76.00% | 53.00% | 77.19% |
| Post-GRPO | 78.25% | 15.74% | 0.30% | 83.36% | 57.56% | 78.06% |

## Improvements Relative to Baseline

| Method | Delta Overall Acc | Delta Overall Hall | Delta Count Acc | Delta Spatial Acc | Delta Misid F1 |
|---|---:|---:|---:|---:|---:|
| CoT + Self-Verify | +4.71 pts | -9.42 pts | +2.11 pts | +2.72 pts | +7.73 pts |
| Full Pipeline | +15.03 pts | -10.77 pts | +0.98 pts | +7.72 pts | +49.64 pts |
| Post-GRPO | +19.31 pts | -15.70 pts | +8.34 pts | +12.28 pts | +50.50 pts |

## Key Findings

- Best overall configuration: **Post-GRPO** with 78.25% overall accuracy.
- Lowest existence hallucination: **Post-GRPO** with 0.30%.
- Best counting performance: **Post-GRPO** with 83.36%.
- Best spatial performance: **Post-GRPO** with 57.56%.
- Best misidentification performance: **Post-GRPO** with 78.06%.

## Interpretation

- CoT + Self-Verify improves overall accuracy by +4.71 points and cuts overall hallucination by -9.42 points relative to baseline.
- Full Pipeline gives the strongest pre-training gain for spatial reasoning, improving spatial accuracy by +7.72 points.
- Post-GRPO delivers the best end-to-end result, with count accuracy improving by +8.34 points and spatial accuracy by +12.28 points over baseline.
- Misidentification F1 rises from 27.56% at baseline to 78.06% after GRPO, showing that the trained system is much better grounded than the base model.