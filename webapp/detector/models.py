import uuid

from django.conf import settings
from django.db import models


class Job(models.Model):
    QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
    STATUSES = [(s, s) for s in (QUEUED, RUNNING, DONE, FAILED)]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    created = models.DateTimeField(auto_now_add=True)
    finished = models.DateTimeField(null=True, blank=True)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    original_name = models.CharField(max_length=255)
    video = models.FileField(upload_to="uploads/%Y/%m/", blank=True)
    video_deleted = models.BooleanField(default=False)
    status = models.CharField(max_length=10, choices=STATUSES, default=QUEUED)
    progress = models.FloatField(default=0.0)
    message = models.CharField(max_length=200, blank=True)
    error = models.TextField(blank=True)
    model_version = models.CharField(max_length=100, blank=True)
    result = models.JSONField(null=True, blank=True)
    thumbnails = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ["-created"]

    def __str__(self):
        return f"{self.original_name} ({self.status})"

    @property
    def needs_review(self):
        return bool(self.result and self.result.get("needs_review"))

    @property
    def thumbs_url(self):
        return f"{settings.MEDIA_URL}thumbs/{self.id}/"
