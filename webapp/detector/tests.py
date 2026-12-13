"""End to end with a small random model: python manage.py test detector"""

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Job

REPO = settings.REPO_DIR
TMP = Path(tempfile.mkdtemp(prefix="shopweb-test-"))


def _make_model_and_video():
    import torch
    sys.path.insert(0, str(REPO / "tests"))
    from test_cache import write_video
    from shoplift_core.models import build_model
    spec = importlib.util.spec_from_file_location("export_model", REPO / "tools" / "export_model.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    runs = TMP / "runs"
    for s in (0, 1):
        torch.manual_seed(s)
        d = runs / em.RUN.format(seed=s)
        d.mkdir(parents=True)
        torch.save(build_model("r2plus1d").state_dict(), d / "best.pt")
    meta = TMP / "meta.json"
    meta.write_text(json.dumps({"normalisation": {"tube": {"mean": [0.5, 0.48, 0.45], "std": [0.2, 0.2, 0.2]}}}))
    stress = TMP / "stress.csv"
    stress.write_text("name,roc_auc,ci95_low,ci95_high\ntrack_a_r2plus1d_gray,0.334,0.202,0.503\n")
    em.main(["--runs", str(runs), "--cache-meta", str(meta), "--out", str(TMP / "model"), "--seeds", "0", "1",
             "--stress", str(stress)])
    write_video(TMP / "clip.mp4", n=200, start_x=90)


@override_settings(DETECTOR_WORKER="sync", MEDIA_ROOT=TMP / "media", DETECTOR_MODEL_DIR=TMP / "model")
class FlowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not (TMP / "model" / "model.onnx").exists():
            _make_model_and_video()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP, ignore_errors=True)

    def setUp(self):
        self.user = User.objects.create_user("mo", password="pw-123456")

    def upload(self, name="clip.mp4", data=None):
        data = data if data is not None else (TMP / "clip.mp4").read_bytes()
        return self.client.post(reverse("upload"), {"video": SimpleUploadedFile(name, data, "video/mp4")})

    def test_login_required(self):
        r = self.client.get(reverse("upload"))
        self.assertEqual(r.status_code, 302)
        self.assertIn(reverse("login"), r["Location"])

    def test_upload_score_page_and_api(self):
        self.client.login(username="mo", password="pw-123456")
        page = self.client.get(reverse("upload"))
        self.assertContains(page, "Never use it to accuse a person")
        r = self.upload()
        job = Job.objects.get()
        self.assertRedirects(r, reverse("job", args=[job.id]))
        self.assertEqual(job.status, Job.DONE, job.error)
        self.assertTrue(job.thumbnails and job.result["windows"])
        page = self.client.get(reverse("job", args=[job.id]))
        self.assertContains(page, "<svg")
        self.assertContains(page, "How much to trust this")
        self.assertContains(page, "0.33")
        self.assertTrue("Needs human review" in page.content.decode() or "No alert" in page.content.decode())
        api = self.client.get(reverse("api_job", args=[job.id])).json()
        self.assertEqual(api["status"], "done")
        self.assertTrue(0 <= api["result"]["clip_score"] <= 1)
        self.assertEqual(len(self.client.get(reverse("api_jobs")).json()["jobs"]), 1)

    def test_bad_files_are_refused(self):
        self.client.login(username="mo", password="pw-123456")
        r = self.upload("notes.txt", b"hello")
        self.assertContains(r, "Upload a video")
        r = self.upload("fake.mp4", b"not really a video")
        self.assertContains(r, "This file cannot be used")
        self.assertEqual(Job.objects.count(), 0)

    def test_other_users_cannot_see_a_job_and_delete_works(self):
        self.client.login(username="mo", password="pw-123456")
        self.upload()
        job = Job.objects.get()
        User.objects.create_user("other", password="pw-123456")
        self.client.logout()
        self.client.login(username="other", password="pw-123456")
        self.assertEqual(self.client.get(reverse("job", args=[job.id])).status_code, 404)
        self.client.logout()
        self.client.login(username="mo", password="pw-123456")
        self.client.post(reverse("job_delete", args=[job.id]))
        self.assertEqual(Job.objects.count(), 0)

    def test_api_upload(self):
        self.client.login(username="mo", password="pw-123456")
        r = self.client.post(reverse("api_jobs"),
                             {"video": SimpleUploadedFile("clip.mp4", (TMP / "clip.mp4").read_bytes(), "video/mp4")})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(Job.objects.get(pk=r.json()["id"]).status, Job.DONE)
