"""Compatibility entrypoint restricted to the original exact-text contract."""

from ...native_trials import ExactTextTask
from .assess_harness import Command as AssessmentCommand


class Command(AssessmentCommand):
    help = "Run an operator-frozen exact-text assessment against native Theorem."
    task_types = {ExactTextTask.family: ExactTextTask}
