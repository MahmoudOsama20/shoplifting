# reports/phase4c/

Phase 4c: R(2+1)D on the person only, three ways, seeds 0, 1 and 2:
`mask` (the person in colour), `gray` (the person in black and white) and `silhouette`
(only the moving shape). If `silhouette` keeps the score of `mask`, the model reads movement;
if it falls towards 0.5, it was reading appearance (clothes, colours).

Unzip `phase4c_reports.zip` (Output tab of the saved Phase 4 notebook version) here.
Same files as `reports/phase4b/`, plus `pooled.csv`: each model scored on all development
clips at once (test predictions of the 5 folds pooled), with a 95% interval from resampling
whole recording sessions. Quote `pooled.csv` in the report rather than the per-fold means.
