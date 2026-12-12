"""Django AppConfig for Harness Generations 1.0 evolution lab."""

from __future__ import annotations

from django.apps import AppConfig


class HarnessGenerationsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.harness_generations"
    label = "harness_generations"
    verbose_name = "Harness Generations Evolution Lab"
