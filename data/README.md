# data/

Small, versioned metadata only. Videos never go in git: on Kaggle they are read from the dataset input; locally, set `SHOPLIFT_DATA_ROOT`.

Written by `notebooks/01_phase2_data_audit.ipynb` (Phase 2) and committed once:

- `clips.csv`: one row per unique clip: path, label, file family, MD5, frames, fps, codec, bitrate, clock start and end (OCR, with the source of each reading), session, time block and `split` (`dev` or `stress`).
- `sessions.csv`: one row per recording session (a run of one class with no pause over 3 minutes, at most 10 minutes long): class, block, clock span, number of clips, an example clip.
- `splits.json`: the locked stress test (whole time blocks that sit between blocks of the other class) and the development folds: `StratifiedGroupKFold`, 5 folds, groups = sessions, seeds 0, 1, 2. For fold k: test = fold k, validation = fold k + 1, train = the other three. Read it with `shoplift_core.data.splits.load_splits` and `get_fold`.

Never re-generate `splits.json` silently: the Phase 2 notebook refuses to replace a committed copy that differs unless told to.

Added in Phase 4d (12 Dec 2026), after an audit found that `splits.json` leaks actors between folds:

- `splits_v2.json` (version 2): the same locked stress test; the development clips grouped by **continuous recording** (sessions of one block less than 3 minutes apart are merged: 7 recordings, R01–R07) and one fold per recording, **leave one recording out**, no validation set (`"validation": false`). The fold assignment is the same for every seed. It lists each recording's sessions, class and clip count under `recordings`, and every clip's recording under `groups`. Built by `shoplift_core.data.splits.make_recording_splits(clips, stress)`. `splits.json` is kept unchanged for the 4a–4c results.

Added in Phase 4e (12 Dec 2026), after a check found that leave-one-recording-out scores mix models whose outputs are shifted by the training class mix:

- `splits_v3.json` (version 3): the same recordings and stress test as `splits_v2.json`, but every test fold is **one normal + one shoplifting unit** (normal: R01, R02, R03+R06; shoplifting: R04, R05, R07), so ROC-AUC is computed inside each fold on one model's predictions. Seed s is pairing s (normal i with shoplifting (i + s) mod 3), so over seeds 0–2 every pair is tested exactly once: 9 folds. No validation set (`"validation": false`, `"test_has_both_classes": true`); the pairs are listed under `pairs`. Built by `shoplift_core.data.splits.make_paired_splits(v2, normal_units, shop_units)`.

Added for Phase 6 (12 Dec 2026):

- `phase6_finalists.json`: the locked plan for the stress test, written from the Phase 5 development results before any stress prediction existed: finalists (`fusion_videomae_pose` primary, `pose_posenet`, `track_a_r2plus1d_gray`), controls (`clock_time`, `brightness`, `videomae_shop`), seeds, epochs, how seed scores are combined, the threshold and the success rule. Never edited after the stress test is read.
- `splits_final.json`: train on all 485 development clips (fold 1), test on the 152 stress clips (fold 0), no validation. Built by `shoplift_core.final.final_splits(splits_v3)`.

