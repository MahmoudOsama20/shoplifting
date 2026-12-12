# reports/phase4e/

Phase 4e: R(2+1)D on the person only (`mask`, `gray`, `silhouette`) on `data/splits_v3.json`:
every test fold is one whole normal recording plus one whole shoplifting recording, never
seen in training; seed s is pairing s, so the 9 folds test every normal–shoplifting pair once.
No validation set, 30 fixed epochs, threshold logit 0. Replaces 4d, whose leave-one-recording-out
scores compared different models shifted by the training class mix.

Unzip `phase4e_reports.zip` (Output tab of the saved Phase 4 notebook version) here.

- `fold_summary.csv`: the numbers to quote. ROC-AUC inside each fold (one model each): mean ± std
  over the 9 folds, a 95% t-interval, how many folds beat 0.5, balanced accuracy at logit 0.
- `folds.csv`: every fold with its pair (`normal | shoplifting`); `fold_auc.png`: the same as dots.
- `recordings.csv`, `recordings.png`: share of each recording's clips classified right.
- `pooled.csv`: secondary only (it compares different fold models).
- `loss_curves.png`, `runs.csv`, `pred_<run>.csv`, `phase4_report.json`: as before.
