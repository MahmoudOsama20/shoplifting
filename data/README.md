# data/

Small, versioned metadata only:

- `clips.csv` (Phase 2): one row per unique clip, with clock times, session, actor and time block.
- `splits.json` (Phase 2): the locked stress test and the grouped development folds. Freeze it once and never re-generate it silently.

Videos never go in git. On Kaggle they are read from the dataset input; locally, set `SHOPLIFT_DATA_ROOT`.
