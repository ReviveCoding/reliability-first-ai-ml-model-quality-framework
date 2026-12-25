# Class weighting and the least accurate complaint slice

Technical report · reliability-first-ai-ml-model-quality-framework

The frozen text-classification comparison asks whether weighting classes improves the Transformer across seeds and slices. The answer depends on which observations receive equal weight. Macro-F1 gives each class equal influence. Worst-slice F1 records the weakest evaluated subgroup.

## Paired design

Hold the 19,996 input rows fixed. Pair the unweighted and square-root-balanced Transformer runs at seeds 7, 17 and 27. Calculate the weighted score minus the unweighted score for each seed and split. For F1, a change greater than 0.000001 counts as improvement. Average the paired differences. A minimum over slices can move to a different subgroup after retraining, so inspect the underlying slice results as well.

## Results

| Paired measure | Selection mean | Test mean |
| --- | ---: | ---: |
| Macro-F1 | +0.033361 | +0.015000 |
| PR-AUC | +0.017652 | +0.011465 |
| Worst-slice F1 | −0.004329 | −0.037691 |

All three test macro-F1 changes were positive. Test worst-slice F1 improved in only one seed, with paired differences spanning −0.120534 to +0.060948. The average macro-F1 gain fell by more than half from selection to test. A rule based solely on aggregate accuracy would miss the subgroup loss and its variation across fits.

## Selection and audit

The class-weighted candidate was rejected. The unweighted Transformer remains the candidate under review and temperature-scaled TF-IDF logistic regression remains the fallback. The smaller demonstration run has a separate release decision. Check the three seed pairs in the frozen evaluation directory against the delta summary and final model decision. Three fits on the same examples measure sensitivity to fitting randomness. They do not establish stability across new complaint populations.

## Source record

- [Project documentation at 96233cbf8](https://github.com/ReviveCoding/reliability-first-ai-ml-model-quality-framework/blob/96233cbf825c1a4d3f25f5c2a018cb8a93f89ef9/README.md)
- [docs/FINAL_MODEL_DECISION.md](https://github.com/ReviveCoding/reliability-first-ai-ml-model-quality-framework/blob/96233cbf825c1a4d3f25f5c2a018cb8a93f89ef9/docs/FINAL_MODEL_DECISION.md)
- [docs/artifacts/final_evaluation/paired_delta_summary.csv](https://github.com/ReviveCoding/reliability-first-ai-ml-model-quality-framework/blob/96233cbf825c1a4d3f25f5c2a018cb8a93f89ef9/docs/artifacts/final_evaluation/paired_delta_summary.csv)
- [docs/artifacts/final_evaluation/paired_baseline_vs_weighted.csv](https://github.com/ReviveCoding/reliability-first-ai-ml-model-quality-framework/blob/96233cbf825c1a4d3f25f5c2a018cb8a93f89ef9/docs/artifacts/final_evaluation/paired_baseline_vs_weighted.csv)
- [docs/artifacts/final_evaluation/weighted_challenger_report.md](https://github.com/ReviveCoding/reliability-first-ai-ml-model-quality-framework/blob/96233cbf825c1a4d3f25f5c2a018cb8a93f89ef9/docs/artifacts/final_evaluation/weighted_challenger_report.md)
