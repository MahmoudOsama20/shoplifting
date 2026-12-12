# reports/phase6/

Phase 6: the locked stress test, used once. Shoplifting block B2 (10:50-11:34, morning, 44 clips,
S11-S14) and normal block B3 (12:14-13:20, midday, 108 clips, S15-S22): the reverse of the
development data, so a time-of-day model scores below 0.5. Plan locked in
`data/phase6_finalists.json`; every model trained once on all 485 development clips.

Unzip `phase6_reports.zip` (Output tab of the saved Phase 6 notebook version) here.

- `stress_results.csv`, `stress_results.png`: the final numbers. ROC-AUC of the seed-averaged score,
  95% interval from resampling whole sessions within each class (12 sessions from 2 recordings:
  still on the optimistic side), balanced accuracy, recall of shoplifting and specificity at logit 0,
  per-seed ROC-AUC, and ROC-AUC without the 20 clips where a person is visible in under half the frames.
- `errors.csv`, `errors_primary.png`: the most confident mistakes; `by_session.csv`: share right per session.
- `predictions.csv`: every stress logit of every head; only the plan's entries are reported.
- `phase6_report.json`: the plan, its sha256, the results and the checks.
