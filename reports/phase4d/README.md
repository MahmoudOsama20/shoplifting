# reports/phase4d/

Phase 4d: R(2+1)D on the person only (`mask`, `gray`, `silhouette`), seeds 0, 1, 2, on
`data/splits_v2.json`: **leave one recording out** (7 continuous recordings, each held out
once and never seen in training), no validation set, 30 fixed epochs, threshold logit 0.
This replaces the 4a–4c numbers, whose folds leaked actors between neighbouring 10-minute
sessions of one recording.

Unzip `phase4d_reports.zip` (Output tab of the saved Phase 4 notebook version) here.

- `pooled.csv`: the numbers to quote. Pooled ROC-AUC over all 485 development clips (per seed,
  mean ± std), ROC-AUC of the seed-averaged logits with a 95% interval from resampling whole
  recordings, `session_auc` (mean logit per session), balanced accuracy and F1 at logit 0.
- `recordings.csv`, `recordings.png`: for each held-out recording (one class each), the share
  of its clips classified right, mean ± std over seeds.
- `loss_curves.png`: training loss per run (no validation curves without a validation set).
- `runs.csv`, `pred_<run>.csv`, `phase4_report.json`: as in the earlier phases. Per-fold
  ROC-AUC is empty: a single recording holds one class.
