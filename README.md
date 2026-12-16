# Shoplifting video classification

Classifies short CCTV clips as **shoplifting** or **normal**, then serves the best model in a Django app.

The data is the *Shop DataSet*: 855 MP4 files from one fixed camera in one shop, filmed on 23 Feb 2024. 218 files in `non shop lifters` (`shop_lifter_n_K_1.mp4`) are exact copies of `shop_lifter_n_K.mp4`, so there are **637 unique clips: 313 normal and 324 shoplifting**. The two classes were filmed in separate time blocks and a clock is burned into every frame, so evaluation is grouped by recording session and the clock is always masked.

## Result

No model trained on this dataset can be shown to detect shoplifting. On the development folds the best models reached 0.80–0.82 ROC-AUC, but the clock time alone reached 0.84; on the locked stress test (shoplifting filmed in the morning, normal at midday, the reverse of development) every finalist scored below chance (0.25, 0.28, 0.33) and the clock time 0.00. The models learned when, where and who was filmed, not theft. The main result of the project is the evaluation that caught it.

## Status

- [x] **Phase 1 – Setup**: repository, data index, video reader, GPU smoke test (passed on Kaggle: 2× T4, PyTorch 2.11, CUDA 13.0)
- [x] **Phase 2 – Data audit**: exact copies, clock OCR, sessions and time blocks, locked stress test, frozen folds, shortcut baselines
- [x] **Phase 3 – Person tubes and clip cache**: session backgrounds, person tubes, 5 fps cache, sampling, augmentation
- [x] **Phase 4 – Track A**: R(2+1)D 3D CNN, CNN + BiGRU, video transformer, from scratch on the person tubes. 4a: the tube models learned where the person stands. 4b: background masked; the transformer fails from scratch. 4c: grayscale best. Two audits (12 Dec) found leaks in the evaluation: 4a–4c folds shared actors between neighbouring 10-minute sessions, and 4d (leave one recording out) compared models shifted by the training class mix. **4e (`splits_v3.json`, each test fold one normal + one shoplifting recording, 9 folds): R(2+1)D on the grayscale person, ROC-AUC 0.69 ± 0.11 per fold, but mostly the time of day**: the normal recordings are from the morning except R06 (15:31–15:42), all shoplifting ones from the afternoon, and against R06 (time-matched) it scores only 0.57 (silhouette 0.43). Colour 0.40 (it learns the actors' clothes). A stream with no signal scores a 9-fold mean anywhere in 0.44–0.56 (the folds reuse the same 7 recordings), so the 95% intervals first given for 4e were too narrow.
- [x] **Phase 5 – Track B**: frozen V-JEPA 2 ViT-L and VideoMAE-B on the person tube, YOLO26-pose skeletons, linear / attentive / pose-network heads, two fusions fixed in advance; same 9 folds as Track A. 9-fold ROC-AUC: **VideoMAE + pose fusion 0.82** (9/9 folds above Track A), pose network 0.80, VideoMAE gray 0.74–0.76, V-JEPA 2 gray 0.66–0.69; but the **empty-shop controls also reach 0.64–0.73** (the feathered person mask lets nearby shelves through) and the clock time alone 0.84, so the 9-fold mean is still mostly time of day. Time-matched (R06, the only afternoon normal recording, 25 clips): **fusion 0.66, pose network 0.62, pose statistics 0.58** vs Track A 0.57; the encoders alone fall to 0.26–0.57 and the shop controls to 0.21–0.33. Pose is the only stream that holds up, but R06 is one recording: the development data cannot settle it. Finalists for the stress test fixed now (Phase 6).
- [x] **Phase 6 – Final test on the locked stress test** (13 Dec, plan sha256 `3c1faabb178f`, commit `a8c42ee`): **every model fails, and in the direction of the shortcut.** Stress ROC-AUC (95% session bootstrap): VideoMAE + pose fusion **0.25** (0.16–0.36), pose network **0.28** (0.20–0.35), Track A R(2+1)D gray **0.33** (0.20–0.50); controls clock time 0.00, brightness 0.23, empty shop 0.25. All finalists sit with the controls: they learned *when, where and who* (morning, the dark-clothed actors of the normal mornings, the far counter) instead of theft, so shoplifting filmed in the morning is called normal and normal clips filmed at midday are called shoplifting. The development data confound the label with time of day and actors so completely that no clip-level classifier trained on it generalises; the protocol caught it, which is the main result.
- [x] **Phase 7 – Django demo** (`webapp/`): upload a clip, background worker, whole-video score, score-over-time timeline, flagged stretches, stills, JSON API; the exported Track A finalist (3 seeds averaged, ONNX, CPU, `src/shoplift_core/serve.py`); wording "needs human review", stress-test result on every page. Export with `notebooks/06_export_model.ipynb`: ONNX matches PyTorch to 1.4e-6, but the serving pipeline estimates the empty shop from the uploaded video alone (training used the whole session), so on 20 stress clips its logits correlate only 0.64 with the Phase 6 logits (mean |difference| 0.80).
- [x] **Phase 8 – Final report** (`docs/`): dataset, pipeline, the evaluation audits 4a–4e, the locked stress test, why the models failed, the demo, limitations
- Future work: test on outside shoplifting data (UCF-Crime, MNNIT 2022) first; film both classes in the same time blocks; mark the theft moment inside each shoplifting clip (`tools/label_theft.py`, rules in `docs/theft_labelling.md`) and train "theft moment vs. the rest of the same clip", where person, time and place are the same on both sides; retest the pose streams, the only ones above chance on the time-matched recording

## Phase 1 on Kaggle

1. Push this repository to GitHub. Public works as is. For a private repository, create a GitHub token with read access and add it as a Kaggle secret named `GITHUB_TOKEN` (notebook menu: Add-ons → Secrets).
2. On Kaggle: **New Notebook → File → Import Notebook**, and pick `notebooks/00_phase1_setup.ipynb`.
3. In the notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then **Add Input** → your Shop DataSet dataset.
4. Check `REPO_URL` in the first code cell, then **Run All**.
5. Phase 1 passes when the smoke-test cell prints `"ok": true` with `"device": "cuda"`.
6. From the Output panel, download `phase1_report.json` and `env-lock-kaggle.txt`, put them in `reports/phase1/` and commit.

The notebook finds the dataset by itself under `/kaggle/input`, whatever the dataset is called.

## Phase 2 on Kaggle

1. Push the latest code to GitHub.
2. On Kaggle: **New Notebook → File → Import Notebook** → `notebooks/01_phase2_data_audit.ipynb`.
3. Settings: **Accelerator = None** (CPU is enough), **Internet = On**. **Add Input** → the Shop DataSet dataset.
4. **Run All** (about 5 minutes). It passes when the last cell prints `Phase 2 checks passed`.
5. If a clock cannot be read, the notebook shows the crops and prints the clips to add to `MANUAL_CLOCK` in its first cell; then run again from section 7.
6. Download `phase2_outputs.zip` from the Output panel, unzip it into this folder (it adds `data/clips.csv`, `data/sessions.csv`, `data/splits.json` and `reports/phase2/`), commit and push. `data/splits.json` is then frozen.

## Phase 3 on Kaggle

1. Push the latest code (including `data/clips.csv` and `data/splits.json`).
2. Import `notebooks/02_phase3_cache.ipynb`. Settings: **Accelerator = None**, **Internet = On**, **Add Input** → the Shop DataSet.
3. **Save Version → Save & Run All (Commit)**, about 10–15 minutes. The log must end with `Phase 3 checks passed`.
4. From the version's Output tab download `phase3_reports.zip`, unzip it here (adds `reports/phase3/`), commit and push. The cache (~4 GB) stays on Kaggle; Phase 4 attaches this notebook's output.

## Phase 4 on Kaggle

1. Push the latest code.
2. Import `notebooks/03_phase4_track_a.ipynb`. Settings: **Accelerator = GPU T4 x2**, **Internet = On**. **Add Input → Notebook Output Files →** the saved Phase 3 notebook.
3. **Save Version → Save & Run All (Commit)**. It prints a time estimate after a few minutes, then trains the plan in its first cell (`PHASE_TAG`, `PLAN`) on both GPUs.
4. From the version's Output tab download `<PHASE_TAG>_reports.zip`, unzip it here (adds `reports/<PHASE_TAG>/`), commit and push. Checkpoints stay on Kaggle (`runs/`).

Single runs from a terminal: `python -m shoplift_core.train --cache CACHE --splits data/splits.json --out runs --model r2plus1d --folds 0`.

## Local setup (light)

The laptop is for editing code and the Django app (Phase 7, `webapp/README.md`). Training runs on Kaggle.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e . opencv-python-headless scikit-learn pytest
pytest                          # unit tests; they need no GPU and no real videos
```

To run anything against the videos locally, point the code at the folder that holds the two class folders:

```bash
set SHOPLIFT_DATA_ROOT=E:\Cellula Technologies\P3\Shop DataSet      # Windows (cmd)
```

## Rules

- Never commit videos, caches or weights (see `.gitignore`).
- Always use `unique_clips(build_index(root))`, never the raw file list.
- Every frame goes through `mask_overlays` (clock and camera label) before any model sees it.
- Every evaluation from Phase 4e on uses `data/splits_v3.json`: each test fold is one whole normal recording plus one whole shoplifting recording, scored inside the fold; never random, never by 10-minute session. The stress test (the same in both files) is used once, in Phase 6.
- Every results table shows the shortcut baselines (time of day, empty shop, clothing colours) beside the model.

## Layout

```text
shoplifting/
├── configs/              one YAML per experiment (from Phase 3)
├── data/                 clips.csv, splits.json (videos stay outside git)
├── notebooks/            00_phase1_setup, 01_phase2_data_audit, 02_phase3_cache, 03_phase4_track_a, then one per phase
├── reports/              results and environment locks, per phase
├── requirements/         train.txt (Kaggle), web.txt (Django, Phase 7)
├── src/shoplift_core/    shared by training and the Django worker
│   ├── paths.py          find the dataset on Kaggle or locally
│   ├── data/             index, video, audit (clock OCR), sessions, splits,
│   │                     tubes, cache, sampling, augment, cache_dataset (PyTorch)
│   ├── baselines.py      shortcut baselines (Phase 2, then beside every result)
│   ├── viz.py            audit figures
│   ├── models/           r2plus1d, cnn_rnn, video_transformer (Track A); smoke3d (Phase 1)
│   ├── train.py          Phase 4 training and evaluation of one run
│   ├── metrics.py        clip metrics, threshold on validation
│   └── smoke_test.py     Phase 1 GPU check
├── tests/                pytest tests
└── webapp/               Django project (Phase 7)
```
