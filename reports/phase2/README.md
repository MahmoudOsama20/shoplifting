# reports/phase2/

Unzip `phase2_outputs.zip` (from the Phase 2 notebook's Output panel) into the repository folder; it fills this folder and `data/`.

- `phase2_report.json`: counts, duplicates, video facts, clock readings, sessions, blocks, the stress test, fold balance, shortcut baselines and the checks.
- `shortcut_baselines.csv`: accuracy, balanced accuracy and ROC-AUC of the shortcut baselines under random folds, the grouped folds and the stress test.
- `timeline.png`: every clip on the day's clock, by class, with the held-out blocks shaded.
- `clip_lengths.png`, `motion_maps.png`: frames per clip by class; where movement happens in each class.
- `sessions_sheet.jpg`: one frame per recording session.
- `blocks.csv`, `overlaps.csv`, `duplicates.csv`: time blocks, clips filmed at the same moment, byte-identical files.
- `clock_check.jpg`: only if some clock readings needed a look.
