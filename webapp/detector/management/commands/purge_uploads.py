from django.conf import settings
from django.core.management.base import BaseCommand

from detector.tasks import purge


class Command(BaseCommand):
    help = "Delete uploaded videos older than DETECTOR_KEEP_DAYS days (results and stills stay)."

    def add_arguments(self, parser):
        parser.add_argument("--days", type=int, default=None)

    def handle(self, *args, days=None, **kw):
        n = purge(settings.DETECTOR_KEEP_DAYS if days is None else days)
        self.stdout.write(f"deleted {n} uploaded video(s)")
