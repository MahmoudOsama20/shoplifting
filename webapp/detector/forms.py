from pathlib import Path

from django import forms
from django.conf import settings


class UploadForm(forms.Form):
    video = forms.FileField(help_text="CCTV clip, up to 10 minutes")

    def clean_video(self):
        f = self.cleaned_data["video"]
        ext = Path(f.name).suffix.lower()
        if ext not in settings.DETECTOR_EXTENSIONS:
            raise forms.ValidationError(f"Upload a video ({', '.join(settings.DETECTOR_EXTENSIONS)}).")
        if f.size > settings.DETECTOR_MAX_UPLOAD_MB * 1024 * 1024:
            raise forms.ValidationError(f"The file is larger than {settings.DETECTOR_MAX_UPLOAD_MB} MB.")
        return f
