from django.urls import path

from . import views

urlpatterns = [
    path("", views.upload, name="upload"),
    path("jobs/", views.job_list, name="jobs"),
    path("jobs/<uuid:job_id>/", views.job_detail, name="job"),
    path("jobs/<uuid:job_id>/delete/", views.job_delete, name="job_delete"),
    path("api/jobs/", views.api_jobs, name="api_jobs"),
    path("api/jobs/<uuid:job_id>/", views.api_job, name="api_job"),
]
