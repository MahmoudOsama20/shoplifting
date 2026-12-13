# webapp/: the Django demo

Upload a CCTV clip, get a score for the whole video, a score-over-time timeline, flagged
stretches and stills. The page says **"needs human review"** or **"no alert"**, never "thief",
and shows how the model did on the locked stress test (ROC-AUC 0.33: it learned the time of day
and the actors of the training videos, not theft). It is a demonstration of the pipeline, not a
product.

```
browser ──upload──▶ Django (views) ──▶ Job row (SQLite) ──▶ worker thread ──▶ shoplift_core.serve.Detector
   ▲                                                                         │  same preprocessing as training
   └──── job page polls /api/jobs/<id>/ ◀── result JSON + stills ◀──────────┘  ONNX Runtime, CPU
```

## Run it

```bash
pip install -r requirements/web.txt
# the model: run notebooks/06_export_model.ipynb on Kaggle, download model_package.zip,
# unzip it so that webapp/models/current/ holds model.onnx and model.json
cd webapp
python manage.py migrate
python manage.py createsuperuser          # your login
python manage.py runserver                # http://127.0.0.1:8000
```

## What happens to a video

1. The upload is checked (extension, at most 200 MB, readable by OpenCV, at most 10 minutes).
2. A worker thread scores it (`detector/tasks.py`): 5 frames per second; the empty shop estimated
   from the video itself; the person's tube from the moving pixels; only the person, in grayscale,
   exactly as the Track A model saw it in training (`src/shoplift_core/serve.py`).
3. Whole-video score = mean over the same evaluation spans as at test time; timeline = 12-second
   windows every 2 s; flagged stretches = smoothed score above the threshold (hysteresis).
4. Stills every 2 s are saved, because browsers cannot play every CCTV codec (MPEG-4 Part 2).

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DETECTOR_MODEL_DIR` | `webapp/models/current` | folder with `model.onnx` + `model.json` |
| `DETECTOR_WORKER` | `thread` | `thread` (inside the web process), `command` (run `python manage.py run_worker` separately), `sync` (tests) |
| `DETECTOR_KEEP_DAYS` | `7` | `python manage.py purge_uploads` deletes uploads older than this; results and stills stay |
| `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` | dev values | set them before running anywhere but your laptop |

## API (logged-in session)

- `POST /api/jobs/` with a multipart field `video` (and the CSRF token) → `{"id": ..., "status": "queued"}`
- `GET /api/jobs/<id>/` → status, progress and, when done, the result (clip score, windows, events)
- `GET /api/jobs/` → your jobs

## Safeguards

Login required; every user sees only their own videos; uploads deleted after `DETECTOR_KEEP_DAYS`
(`purge_uploads`); a delete button removes a video, its result and its stills at once; the
wording never accuses anyone; the stress-test result is shown on every result page.

## Tests

`python manage.py test detector` (needs `torch` and `onnx` to build a small random model).
