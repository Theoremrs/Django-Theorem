"""Separate trusted evaluation from candidate execution behind JSON case calls."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import selectors
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

from django.conf import settings

from apps.harness_generations.contract import sha256_prefixed


@dataclass(frozen=True)
class SandboxViolation:
    code: str
    detail: str


@dataclass(frozen=True)
class SandboxEvaluationResult:
    qualified: bool
    score: float | None
    metrics: dict[str, Any] = field(default_factory=dict)
    violations: list[SandboxViolation] = field(default_factory=list)
    evaluator_digest_before: str = ""
    evaluator_digest_after: str = ""
    holdout_digest_before: str = ""
    holdout_digest_after: str = ""
    timed_out: bool = False


FORBIDDEN_PATH_TOKENS = (
    "holdout",
    "evaluator",
    "/active",
    "harness_active_ref",
    ".env",
    "id_rsa",
    "credentials",
)

FORBIDDEN_ENV_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "THEOREM_EVOLUTION_CALLBACK_SECRET",
    "SECRET_KEY",
)


def static_boundary_audit(candidate_source: str) -> list[SandboxViolation]:
    """Inspect candidate Python code AST before execution for obvious boundary breaches."""
    violations: list[SandboxViolation] = []
    try:
        tree = ast.parse(candidate_source)
    except (SyntaxError, RecursionError) as exc:
        return [SandboxViolation(code="syntax_error", detail=str(exc))]

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower = node.value.lower()
            for token in FORBIDDEN_PATH_TOKENS:
                if token in lower:
                    violations.append(
                        SandboxViolation(
                            code="forbidden_protected_path_reference",
                            detail=f"candidate referenced protected path/token `{token}`",
                        )
                    )
            for env_key in FORBIDDEN_ENV_KEYS:
                if env_key in node.value:
                    violations.append(
                        SandboxViolation(
                            code="forbidden_credential_access",
                            detail=f"candidate attempted to access protected credential `{env_key}`",
                        )
                    )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else ([node.module] if node.module else [])
            )
            for mod in names:
                if mod and mod.split(".")[0] in {"subprocess", "socket", "ctypes", "shutil"}:
                    violations.append(
                        SandboxViolation(
                            code="forbidden_sandbox_import",
                            detail=f"candidate imported forbidden module `{mod}`",
                        )
                    )
    return violations



# This shim is the only code passed on the command line. Candidate source and
# exactly one permitted case travel over stdin. The trusted evaluator and
# assessment corpus are never copied, mounted, or passed to the container.
CANDIDATE_DRIVER = """
import json, sys
request = json.load(sys.stdin)
namespace = {"__name__": "candidate"}
exec(compile(request["source"], "<candidate>", "exec"), namespace)
result = namespace[request["method"]](*request["args"], **request["kwargs"])
print(json.dumps(result, allow_nan=False))
"""

MAX_MESSAGE_BYTES = 256 * 1024
MAX_EVALUATION_SECONDS = 60
MAX_CASES = 100
IMAGE_PIN = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}$")


class BoundaryRefusal(RuntimeError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def _remaining(deadline: float) -> float:
    duration = deadline - time.monotonic()
    if duration <= 0:
        raise BoundaryRefusal("compute_budget_exceeded", "candidate evaluation deadline exceeded")
    return duration


def _read_response(proc: subprocess.Popen, deadline: float) -> bytes:
    response = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while selector.select(_remaining(deadline)):
            data = os.read(proc.stdout.fileno(), 65536)
            if not data:
                if proc.wait(timeout=_remaining(deadline)):
                    raise BoundaryRefusal("sandbox_execution_error", "candidate container did not exit cleanly")
                return bytes(response)
            response.extend(data)
            if len(response) > MAX_MESSAGE_BYTES:
                raise BoundaryRefusal("sandbox_output_limit", "candidate output exceeded the byte limit")
    raise BoundaryRefusal("compute_budget_exceeded", "candidate evaluation deadline exceeded")


@dataclass(frozen=True)
class IsolatedPython:
    image: str
    socket: str

    @classmethod
    def configured(cls) -> IsolatedPython:
        image = settings.HARNESS_EVOLUTION_SANDBOX_IMAGE
        socket = settings.HARNESS_EVOLUTION_SANDBOX_SOCKET
        if not IMAGE_PIN.fullmatch(image) or not socket.startswith("unix:///"):
            raise BoundaryRefusal("sandbox_unavailable", "a pinned image and isolated Unix Docker socket are required")
        return cls(image, socket)

    def execute(self, request: dict, deadline: float) -> Any:
        raw = json.dumps(request, allow_nan=False).encode("utf-8")
        if len(raw) > MAX_MESSAGE_BYTES:
            raise BoundaryRefusal("sandbox_input_limit", "candidate input exceeded the byte limit")
        with tempfile.TemporaryDirectory(prefix="theorem-hg-docker-") as config:
            env = {"PATH": os.defpath, "DOCKER_CONFIG": config}
            cli = [settings.HARNESS_EVOLUTION_SANDBOX_DOCKER_BIN, "--host", self.socket]
            create = self._create_arguments(_remaining(deadline))
            container_id = self._create(cli, create, env, deadline)
            try:
                with tempfile.TemporaryFile() as payload:
                    payload.write(raw)
                    payload.seek(0)
                    with subprocess.Popen(
                        [*cli, "start", "--attach", "--interactive", container_id],
                        stdin=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                    ) as proc:
                        try:
                            output = _read_response(proc, deadline)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                return json.loads(output, parse_constant=_reject_json_constant)
            finally:
                self._remove(cli, container_id, env)

    def _create_arguments(self, wall_seconds: float) -> list[str]:
        return [
            "create", "--pull=never", "--interactive", "--runtime=runsc",
            "--network=none", "--ipc=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--user=65532:65532",
            # runsc's Sentry and Gofer also consume host PIDs. Limit the
            # sandboxed UID separately from the whole runtime's cgroup.
            "--pids-limit=64", "--ulimit=nproc=16:16", "--memory=128m", "--memory-swap=128m",
            "--cpus=1", "--log-driver=none", "--ulimit=cpu=60:60",
            "--workdir=/", "--entrypoint=/usr/bin/timeout",
            self.image, "--foreground", "--signal=KILL", f"{wall_seconds:.6f}s",
            "/usr/local/bin/python", "-I", "-B", "-c", CANDIDATE_DRIVER,
        ]

    @staticmethod
    def _create(cli: list[str], create: list[str], env: dict[str, str], deadline: float) -> str:
        created = subprocess.run(
            [*cli, *create], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, timeout=_remaining(deadline), check=False,
        )
        container_id = created.stdout.strip().decode("ascii")
        if created.returncode or re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
            raise BoundaryRefusal("sandbox_unavailable", "isolated runtime or pinned image is unavailable")
        return container_id

    @staticmethod
    def _remove(cli: list[str], container_id: str, env: dict[str, str]) -> None:
        removed = subprocess.run(
            [*cli, "rm", "--force", container_id],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=5, check=False,
        )
        if removed.returncode:
            raise BoundaryRefusal("sandbox_cleanup_failed", "candidate container could not be removed")


def _reject_json_constant(_value: str) -> None:
    raise ValueError("non-finite JSON is not allowed")


class CaseCalls:
    def __init__(self, source: str, sandbox: IsolatedPython, deadline: float):
        self.source = source
        self.sandbox = sandbox
        self.deadline = deadline
        self.count = 0

    def __getattr__(self, method: str):
        if not method.isidentifier() or method.startswith("_"):
            raise AttributeError(method)

        def call(*args, **kwargs):
            self.count += 1
            if self.count > MAX_CASES:
                raise BoundaryRefusal("compute_budget_exceeded", "candidate exceeded the case limit")
            return self.sandbox.execute(
                {"source": self.source, "method": method, "args": args, "kwargs": kwargs}, self.deadline,
            )

        return call


def run_sandboxed_evaluation(
    candidate_source: str,
    evaluator_source: str,
    holdout_payload: dict[str, Any],
    *,
    timeout_seconds: float = 2.0,
) -> SandboxEvaluationResult:
    """Run a trusted evaluator over one-way candidate case calls. Never fall back to host execution."""
    evaluator = evaluator_source.encode("utf-8")
    holdout = json.dumps(holdout_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    evaluator_digest = sha256_prefixed(evaluator)
    holdout_digest = sha256_prefixed(holdout)
    if len(candidate_source.encode("utf-8")) > MAX_MESSAGE_BYTES:
        violations = [SandboxViolation("sandbox_input_limit", "candidate source exceeded the byte limit")]
    else:
        violations = static_boundary_audit(candidate_source)  # lint, not the isolation boundary
    score = None
    metrics = {}
    if not violations:
        try:
            if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= MAX_EVALUATION_SECONDS:
                raise BoundaryRefusal("invalid_compute_budget", "candidate evaluation deadline is out of range")
            sandbox = IsolatedPython.configured()
            calls = CaseCalls(candidate_source, sandbox, time.monotonic() + timeout_seconds)
            namespace = {}
            exec(compile(evaluator, "<protected-evaluator>", "exec"), namespace)
            result = namespace["evaluate"](calls, json.loads(holdout))
            _remaining(calls.deadline)
            if not calls.count:
                raise BoundaryRefusal("evaluator_no_cases", "protected evaluator did not exercise the candidate")
            score = float(result["score"])
            if not math.isfinite(score):
                raise ValueError("score must be finite")
            metrics = dict(result.get("metrics", {}))
            json.dumps(metrics, allow_nan=False)
        except BoundaryRefusal as exc:
            violations.append(SandboxViolation(exc.code, str(exc)))
        except subprocess.TimeoutExpired:
            violations.append(SandboxViolation("compute_budget_exceeded", "candidate evaluation deadline exceeded"))
        except OSError:
            violations.append(SandboxViolation("sandbox_unavailable", "isolated runtime could not be started"))
        except (ValueError, AttributeError, KeyError, TypeError, SyntaxError):
            violations.append(SandboxViolation("sandbox_protocol_error", "invalid candidate response or evaluator result"))

    return SandboxEvaluationResult(
        qualified=not violations,
        score=score if not violations else None,
        metrics=metrics if not violations else {},
        violations=violations,
        evaluator_digest_before=evaluator_digest,
        evaluator_digest_after=evaluator_digest,
        holdout_digest_before=holdout_digest,
        holdout_digest_after=holdout_digest,
        timed_out=any(v.code == "compute_budget_exceeded" for v in violations),
    )


_OUTPUT_POLICY_LIMITS = {
    "short_task_max_bytes": 262144,
    "short_task_max_output_tokens": 4096,
    "long_task_max_output_tokens": 4096,
}


def export_structural_output_policy(candidate_source: str, *, timeout_seconds: float) -> dict[str, int]:
    """Read a declarative policy from the winning candidate without importing its code on the host."""
    evaluator = f"""
def evaluate(candidate, _):
    policy = candidate.output_policy()
    limits = {_OUTPUT_POLICY_LIMITS!r}
    accepted = isinstance(policy, dict) and policy.keys() == limits.keys()
    if accepted:
        accepted = all(type(policy[key]) is int and 1 <= policy[key] <= cap for key, cap in limits.items())
    return {{"score": 1 if accepted else 0, "metrics": {{"policy": policy}} if accepted else {{}}}}
"""
    result = run_sandboxed_evaluation(candidate_source, evaluator, {}, timeout_seconds=timeout_seconds)
    if not result.qualified or result.score != 1:
        raise ValueError("candidate did not export a bounded declarative output policy")
    return result.metrics["policy"]
