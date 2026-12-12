"""Standalone URLconf mounting `apps.harness_generations` at `/api/v1/harness-generations`."""

from __future__ import annotations

from django.urls import path
from ninja import NinjaAPI

from apps.harness_generations.api import router as harness_generations_router

api = NinjaAPI(
    title="Theorem Harness Generations Control Plane",
    version="1.0.0",
    urls_namespace="harness_generations_standalone",
)
api.add_router("/api/v1/harness-generations", harness_generations_router)

urlpatterns = [
    path("", api.urls),
]
