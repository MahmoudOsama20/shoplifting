# reports/phase4/

Unzip `phase4_reports.zip` (Output tab of the saved Phase 4 version) into the repository folder.

- `phase4_report.json`: speed check, plan, per-run results, summary, reference baselines, checks.
- `summary.csv`: mean and standard deviation over test folds per model and view: ROC-AUC, balanced accuracy, F1, background probe, swap probe.
- `runs.csv`: one row per run (model, view, seed, fold).
- `fold_auc.png`: test-fold ROC-AUC of every run next to the shortcut baselines.
- `val_curves.png`: validation ROC-AUC over epochs.
- `pred_<run>.csv`: clip logits of each run (validation, test, and the two probes), for error analysis and Phase 6.
