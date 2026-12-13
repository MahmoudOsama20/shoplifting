from django.contrib import admin

from .models import Job


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ("original_name", "status", "created", "user", "model_version")
    list_filter = ("status",)
    readonly_fields = ("result", "thumbnails")
