from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponseNotAllowed, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.safestring import mark_safe

from .forms import UploadForm
from .models import Job
from .tasks import delete_job, enqueue, model_ready
from .timeline import timeline_svg


def _model_info():
    ok, why = model_ready()
    if not ok:
        return None, why
    from .tasks import get_detector
    try:
        return get_detector().meta, ""
    except Exception as e:
        return None, f"The model could not be loaded: {e}"


def _create_job(request, f) -> Job:
    from shoplift_core.serve import probe_video
    job = Job.objects.create(user=request.user, original_name=f.name[:255], video=f)
    try:
        info = probe_video(job.video.path)
        if info["duration_s"] > 600:
            raise ValueError("the video is longer than 10 minutes")
    except ValueError as e:
        delete_job(job)
        raise
    enqueue(job)
    return job


@login_required
def upload(request):
    meta, problem = _model_info()
    form = UploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        if meta is None:
            messages.error(request, problem)
        else:
            try:
                job = _create_job(request, form.cleaned_data["video"])
                return redirect("job", job_id=job.id)
            except ValueError as e:
                form.add_error("video", f"This file cannot be used: {e}.")
    recent = Job.objects.filter(user=request.user)[:8]
    return render(request, "detector/upload.html", {"form": form, "meta": meta, "problem": problem, "recent": recent})


@login_required
def job_list(request):
    return render(request, "detector/jobs.html", {"jobs": Job.objects.filter(user=request.user)[:200]})


def _own(request, job_id) -> Job:
    return get_object_or_404(Job, pk=job_id, user=request.user)


@login_required
def job_detail(request, job_id):
    job = _own(request, job_id)
    ctx = {"job": job}
    if job.status == Job.DONE and job.result:
        r = dict(job.result)
        if r.get("windows"):                                  # recompute stretches, so older results use the current rule
            from shoplift_core.serve import events_from
            thr = float(r.get("threshold", 0.5))
            r["events"] = events_from([w["centre_s"] for w in r["windows"]], [w["score"] for w in r["windows"]],
                                      r.get("video", {}).get("duration_s", r["windows"][-1]["end_s"]),
                                      high=thr, low=max(0.0, thr - 0.1))
        ctx["r"] = r
        ctx["svg"] = mark_safe(timeline_svg(r))
        flagged = [(e["start_s"], e["end_s"]) for e in r.get("events", [])]
        ctx["thumbs"] = [{**t, "url": f"{job.thumbs_url}{t['file']}",
                          "flagged": any(a <= t["time_s"] <= b for a, b in flagged)} for t in job.thumbnails]
        ctx["stress"] = (r.get("model") or {}).get("stress_test")
    return render(request, "detector/job.html", ctx)


@login_required
def job_delete(request, job_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    delete_job(_own(request, job_id))
    messages.info(request, "The job, its video and its stills were deleted.")
    return redirect("jobs")


def _job_json(job: Job) -> dict:
    return {"id": str(job.id), "file": job.original_name, "status": job.status, "progress": job.progress,
            "message": job.message, "error": job.error or None, "created": job.created.isoformat(),
            "model_version": job.model_version or None, "result": job.result}


@login_required
def api_jobs(request):
    """POST a video (multipart field 'video', with the session's CSRF token) -> {"id": ...}; GET -> your jobs."""
    if request.method == "POST":
        meta, problem = _model_info()
        if meta is None:
            return JsonResponse({"error": problem}, status=503)
        form = UploadForm(request.POST, request.FILES)
        if not form.is_valid():
            return JsonResponse({"error": form.errors.get_json_data()}, status=400)
        try:
            job = _create_job(request, form.cleaned_data["video"])
        except ValueError as e:
            return JsonResponse({"error": str(e)}, status=400)
        return JsonResponse({"id": str(job.id), "status": job.status}, status=201)
    return JsonResponse({"jobs": [_job_json(j) for j in Job.objects.filter(user=request.user)[:100]]})


@login_required
def api_job(request, job_id):
    return JsonResponse(_job_json(_own(request, job_id)))
