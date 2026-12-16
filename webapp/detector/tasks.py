"""Scoring jobs in the background.

DETECTOR_WORKER = "thread" (default): one worker thread inside the web process, enough for a
local demo. "command": jobs wait in the database for `python manage.py run_worker` (a separate
process; the same function is what a Celery task would call). "sync": scored inside the request
(tests).
"""

from __future__ import annotations

import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from django.conf import settings
from django.db import close_old_connections, transaction
from django.utils import timezone

from .models import Job

log = logging.getLogger(__name__)
_detector = None
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")


def get_detector():
    """The exported model, loaded once per process."""
    global _detector
    with _lock:
        if _detector is None:
            from shoplift_core.serve import Detector
            _detector = Detector(settings.DETECTOR_MODEL_DIR)
        return _detector


def model_ready() -> tuple[bool, str]:
    d = Path(settings.DETECTOR_MODEL_DIR)
    if not (d / "model.json").exists() or not ((d / "model.onnx").exists() or (d / "model.pt").exists()):
        return False, f"No model in {d}: see webapp/README.md (export the Phase 6 model first)."
    return True, ""


def enqueue(job: Job):
    mode = settings.DETECTOR_WORKER
    if mode == "sync":
        process_job(job.id)
    elif mode == "thread":
        transaction.on_commit(lambda: _pool.submit(_run_in_thread, job.id))


def _run_in_thread(job_id):
    close_old_connections()
    try:
        process_job(job_id)
    finally:
        close_old_connections()


def process_job(job_id) -> None:
    job = Job.objects.get(pk=job_id)
    if job.status not in (Job.QUEUED, Job.RUNNING):
        return
    job.status, job.progress, job.message = Job.RUNNING, 0.01, "loading the model"
    job.save(update_fields=["status", "progress", "message"])

    def progress(p, msg):
        Job.objects.filter(pk=job_id).update(progress=round(float(p) * 0.9, 3), message=msg)

    try:
        det = get_detector()
        path = job.video.path
        result = det.score(path, progress=progress)
        Job.objects.filter(pk=job_id).update(message="making stills", progress=0.92)
        every = 1.0 if result["video"]["duration_s"] <= 30 else 2.0
        thumbs = det.thumbnails(path, Path(settings.MEDIA_ROOT) / "thumbs" / str(job.id), every_s=every)
        job.refresh_from_db()
        job.result, job.thumbnails = result, thumbs
        job.model_version = det.meta.get("version", "")
        job.status, job.progress, job.message = Job.DONE, 1.0, "done"
    except Exception as e:  # shown on the job page; the traceback goes to the log
        log.exception("job %s failed", job_id)
        job.refresh_from_db()
        job.status, job.error, job.message = Job.FAILED, f"{type(e).__name__}: {e}", "failed"
    job.finished = timezone.now()
    job.save()


def purge(days: int) -> int:
    """Delete raw uploads older than `days` days; results and stills stay."""
    cutoff = timezone.now() - timezone.timedelta(days=days)
    n = 0
    for job in Job.objects.filter(created__lt=cutoff, video_deleted=False).exclude(status__in=[Job.QUEUED, Job.RUNNING]):
        if job.video:
            job.video.delete(save=False)
        job.video_deleted = True
        job.save(update_fields=["video", "video_deleted"])
        n += 1
    return n


def delete_job(job: Job):
    if job.video:
        job.video.delete(save=False)
    shutil.rmtree(Path(settings.MEDIA_ROOT) / "thumbs" / str(job.id), ignore_errors=True)
    job.delete()
