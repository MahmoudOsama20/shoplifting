import time

from django.core.management.base import BaseCommand

from detector.models import Job
from detector.tasks import process_job


class Command(BaseCommand):
    help = "Score queued jobs one by one (use with DETECTOR_WORKER=command)."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="score what is queued now, then stop")

    def handle(self, *args, once=False, **kw):
        self.stdout.write("worker ready; waiting for queued jobs")
        while True:
            job = Job.objects.filter(status=Job.QUEUED).order_by("created").first()
            if job:
                self.stdout.write(f"scoring {job.original_name} ({job.id})")
                process_job(job.id)
                continue
            if once:
                return
            time.sleep(2)
