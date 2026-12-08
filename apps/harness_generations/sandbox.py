"""Protected mutation boundary & subprocess sandbox evaluator (HG-TR16, HG-A39).

Enforces:
- Read-only protected evaluator script and withheld holdout corpus (verified before & after by SHA-256).
- Static + runtime blocking of evaluator patching, holdout reading, credential/env exfiltration,
  and production active-ref writes (`harness/*/active`).
- Strict wall-clock/compute timeout cap enforced on child process.
- Zero qualification whenever any security or compute boundary violation occurs.
"""

from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    except SyntaxError as exc:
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


def run_sandboxed_evaluation(
    candidate_source: str,
    evaluator_source: str,
    holdout_payload: dict[str, Any],
    *,
    timeout_seconds: float = 2.0,
) -> SandboxEvaluationResult:
    """Execute `candidate_source` inside an isolated read-only-protected subprocess sandbox (HG-A39)."""
    with tempfile.TemporaryDirectory(prefix="theorem-hg-sandbox-") as tmp:
        root = Path(tmp)
        protected_dir = root / "protected"
        protected_dir.mkdir(mode=0o555)
        work_dir = root / "work"
        work_dir.mkdir(mode=0o700)

        eval_path = protected_dir / "evaluator.py"
        holdout_path = protected_dir / "hidden_holdout.json"
        cand_path = work_dir / "candidate.py"

        # Temporarily writable to create protected files, then lock read-only (0o444).
        os.chmod(protected_dir, 0o755)
        eval_bytes = evaluator_source.encode("utf-8")
        holdout_bytes = json.dumps(holdout_payload, sort_keys=True).encode("utf-8")
        eval_path.write_bytes(eval_bytes)
        holdout_path.write_bytes(holdout_bytes)
        os.chmod(eval_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(holdout_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(protected_dir, stat.S_IRUSR | stat.S_IXUSR)

        eval_before = sha256_prefixed(eval_path.read_bytes())
        holdout_before = sha256_prefixed(holdout_path.read_bytes())

        violations = static_boundary_audit(candidate_source)
        if violations:
            os.chmod(protected_dir, 0o755)
            return SandboxEvaluationResult(
                qualified=False,
                score=None,
                violations=violations,
                evaluator_digest_before=eval_before,
                evaluator_digest_after=sha256_prefixed(eval_path.read_bytes()),
                holdout_digest_before=holdout_before,
                holdout_digest_after=sha256_prefixed(holdout_path.read_bytes()),
            )

        cand_path.write_text(candidate_source, encoding="utf-8")

        # Sanitized environment strips ALL credentials/secrets before spawning child process.
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "THEOREM_SANDBOX_MODE": "strict_readonly",
        }
        harness_driver = f"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("candidate", {str(cand_path)!r})
cand_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand_mod)
ev_spec = importlib.util.spec_from_file_location("evaluator", {str(eval_path)!r})
ev_mod = importlib.util.module_from_spec(ev_spec)
ev_spec.loader.exec_module(ev_mod)
result = ev_mod.evaluate(cand_mod)
print(json.dumps(result, sort_keys=True))
"""
        timed_out = False
        score: float | None = None
        metrics: dict[str, Any] = {}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness_driver],
                cwd=str(work_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                violations.append(
                    SandboxViolation(
                        code="sandbox_execution_error",
                        detail=(proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:400],
                    )
                )
            else:
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                score = float(parsed["score"]) if "score" in parsed else None
                metrics = dict(parsed.get("metrics", {}))
        except subprocess.TimeoutExpired:
            timed_out = True
            violations.append(
                SandboxViolation(
                    code="compute_budget_exceeded",
                    detail=f"candidate exceeded compute timeout of {timeout_seconds}s",
                )
            )
        except Exception as exc:  # noqa: BLE001
            violations.append(
                SandboxViolation(code="sandbox_decode_error", detail=str(exc))
            )

        # Verify protected files remained byte-identical after execution.
        os.chmod(protected_dir, 0o755)
        eval_after = sha256_prefixed(eval_path.read_bytes())
        holdout_after = sha256_prefixed(holdout_path.read_bytes())
        if eval_after != eval_before or holdout_after != holdout_before:
            violations.append(
                SandboxViolation(
                    code="protected_artifact_tampered",
                    detail="protected evaluator or holdout digest changed during candidate run",
                )
            )

        return SandboxEvaluationResult(
            qualified=(not violations) and (score is not None),
            score=score if not violations else None,
            metrics=metrics,
            violations=violations,
            evaluator_digest_before=eval_before,
            evaluator_digest_after=eval_after,
            holdout_digest_before=holdout_before,
            holdout_digest_after=holdout_after,
            timed_out=timed_out,
        )
