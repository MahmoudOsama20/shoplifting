# Shoplifting video classification

Classifies short CCTV clips as **shoplifting** or **normal**, then serves the best model in a Django app.

The data is the *Shop DataSet*: 855 MP4 files from one fixed camera in one shop, filmed on 23 Feb 2024. 218 files in `non shop lifters` (`shop_lifter_n_K_1.mp4`) are exact copies of `shop_lifter_n_K.mp4`, so there are **637 unique clips: 313 normal and 324 shoplifting**. The two classes were filmed in separate time blocks and a clock is burned into every frame, so evaluation is grouped by recording session and the clock is always masked.

## Status

- [x] **Phase 1 – Setup**: repository, data index, video reader, GPU smoke test
- [ ] Phase 2 – Data audit: clock OCR, sessions, actors, frozen splits, shortcut baselines
- [ ] Phase 3 – Pipeline: person crops, sampling, augmentation, cache
- [ ] Phase 4 – Track A: R(2+1)D 3D CNN, CNN + BiGRU, video transformer (from scratch)
- [ ] Phase 5 – Track B: person tubes, pretrained video encoder, pose stream, fusion
- [ ] Phase 6 – Final test on the locked stress test
- [ ] Phase 7 – Django deployment and report

## Phase 1 on Kaggle

1. Push this repository to GitHub. Public works as is. For a private repository, create a GitHub token with read access and add it as a Kaggle secret named `GITHUB_TOKEN` (notebook menu: Add-ons → Secrets).
2. On Kaggle: **New Notebook → File → Import Notebook**, and pick `notebooks/00_phase1_setup.ipynb`.
3. In the notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then **Add Input** → your Shop DataSet dataset.
4. Check `REPO_URL` in the first code cell, then **Run All**.
5. Phase 1 passes when the smoke-test cell prints `"ok": true` with `"device": "cuda"`.
6. From the Output panel, download `phase1_report.json` and `env-lock-kaggle.txt`, put them in `reports/phase1/` and commit.

The notebook finds the dataset by itself under `/kaggle/input`, whatever the dataset is called.

## Local setup (light)

The laptop is for editing code and, in Phase 7, the Django app. Training runs on Kaggle.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e . opencv-python-headless pytest
pytest                          # data tests; they need no GPU and no videos
```

To run anything against the videos locally, point the code at the folder that holds the two class folders:

```bash
set SHOPLIFT_DATA_ROOT=E:\Cellula Technologies\P3\Shop DataSet      # Windows (cmd)
```

## Rules

- Never commit videos, caches or weights (see `.gitignore`).
- Always use `unique_clips(build_index(root))`, never the raw file list.
- Every frame goes through `mask_overlays` (clock and camera label) before any model sees it.
- Splits are grouped by recording session (Phase 2); never split clips at random.

## Layout

```text
shoplifting/
├── configs/              one YAML per experiment (from Phase 3)
├── data/                 clips.csv, splits.json (videos stay outside git)
├── notebooks/            00_phase1_setup, then one notebook per phase
├── reports/              results and environment locks, per phase
├── requirements/         train.txt (Kaggle), web.txt (Django, Phase 7)
├── src/shoplift_core/    shared by training and the Django worker
│   ├── paths.py          find the dataset on Kaggle or locally
│   ├── data/             index.py, video.py, dataset.py
│   ├── models/           smoke3d.py now; Track A models in Phase 4
│   └── smoke_test.py     Phase 1 GPU check
├── tests/                pytest tests
└── webapp/               Django project (Phase 7)
```
