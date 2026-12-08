# reports/phase1/

From the Phase 1 notebook (Kaggle, GPU T4 x2):

- `phase1_report.json`: GPU, PyTorch and CUDA versions, dataset counts and the smoke-test losses. Passed: 2× Tesla T4, PyTorch 2.11.0+cu130, CUDA 13.0, 855 files → 637 unique clips (313 normal, 324 shoplifting), loss 0.696 → 0.664 in two steps.
- `env-lock-kaggle.txt`: `pip freeze` of that session, so later phases can reproduce it.
