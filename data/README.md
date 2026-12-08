# data/

Small, versioned metadata only. Videos never go in git: on Kaggle they are read from the dataset input; locally, set `SHOPLIFT_DATA_ROOT`.

Written by `notebooks/01_phase2_data_audit.ipynb` (Phase 2) and committed once:

- `clips.csv`: one row per unique clip: path, label, file family, MD5, frames, fps, codec, bitrate, clock start and end (OCR, with the source of each reading), session, time block and `split` (`dev` or `stress`).
- `sessions.csv`: one row per recording session (a run of one class with no pause over 3 minutes, at most 10 minutes long): class, block, clock span, number of clips, an example clip.
- `splits.json`: the locked stress test (whole time blocks that sit between blocks of the other class) and the development folds: `StratifiedGroupKFold`, 5 folds, groups = sessions, seeds 0, 1, 2. For fold k: test = fold k, validation = fold k + 1, train = the other three. Read it with `shoplift_core.data.splits.load_splits` and `get_fold`.

Never re-generate `splits.json` silently: the Phase 2 notebook refuses to replace a committed copy that differs unless told to.
