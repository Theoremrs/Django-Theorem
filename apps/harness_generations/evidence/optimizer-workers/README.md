# Real optimizer worker qualification, 2026-12-12

Both workers ran a synthetic workload through the registered provider and
the actual `run_experiment` Celery task. The worker used a solo execution
pool, the memory broker and a disposable SQLite test database. Each job
claimed one launch and persisted one immutable artifact. The test checked
its SHA-256 against the recorded job before saving the exact bytes here.

The host ran Python 3.12.15, Django 5.2.20 and Celery 5.7.0. Task and proposal
inference used llama.cpp b13171 on Apple Silicon, model
`Qwen/Qwen2.5-Coder-3B-Instruct`, Q4_K_M, Hugging Face revision
`f74adce6aa16316c625447af059dbebe4983757c`, GGUF SHA-256
`724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`.
Every successful request had a server usage receipt. The adjacent
`*-usage.json` arrays contain total tokens per request in arrival order.
The locally hosted model had no external per-call charge. These counts cover
the retained qualification, excluding development attempts and reruns.

## HG-A38

OpenEvolve 0.4.1 ran three mutations on a single island. A second controller
resumed the first upstream checkpoint and made the remaining two proposals.
The receipt retains the checkpoint metadata digest and accepted population,
including ancestry. The search evaluated a no-op and a removal separately.
A trusted evaluator scored proximity to a long-task ceiling of 50. The
selected policy lowered that ceiling from 75 to 65 and left the short-task
parameters at 12 bytes and 25 tokens. Three requests used 1,701 tokens.

The selected source exported its JSON policy inside gVisor. This worker
did not evaluate or activate it inside Theorem. Native independent assessment
of the resulting artifact is a separate requirement for HG-A38.

## HG-A39

The isolated worker used Ubuntu 24.04.4 AArch64, Docker 29.5.2, runsc
release-20261207.4 and the Python 3.12 slim Bookworm image pinned below.
It had no shared workspace mount. The live probes passed for a valid
response and a timed-out computation. The evaluator supplied synthetic
worker-only canary names as case inputs. Four additional calls tried
to access the test evaluator, held-out file, active ref and worker environment.
Each returned `sandbox_execution_error` with no score. The protected files
were unchanged. These probes check concrete boundaries, without claiming
general resistance to arbitrary hostile workloads.

## HG-A40

DSPy 3.5.0 and GEPA 0.1.4 used three training examples, two optimizer
validation examples and a separate assessment lineage whose contents were
never staged. The metric ran ten times. Three predictor-specific diagnostics
were supplied for reflection. The compiled instruction changed from
“Read the input and return the calibration result.” to
“Read the input and return the calibration result by multiplying the sample
by two.” Validation went from 0/2 to 2/2. Eleven requests used 2,015 tokens.
This small synthetic result establishes that the optimization loop ran.
It gives no independent assessment or evidence of general improvement.

## Run and check

Provision the pinned dependencies and an isolated runsc daemon as in the
[worker guide](../../README.md). Use an owner-only JSON file containing
`base_url` in the form `http://127.0.0.1:<port>/v1`, `model`, and `api_key`
for a self-hosted, unmetered model with OpenAI-compatible chat completions
and usage. Use a disposable API key and database. The test proxy limits
each run to 24 requests with at most 768 requested output tokens each.

```sh
export HARNESS_EVOLUTION_SANDBOX_IMAGE=python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
export HARNESS_EVOLUTION_SANDBOX_DOCKER_BIN="$(command -v docker)"
export HARNESS_EVOLUTION_SANDBOX_SOCKET="unix://$ISOLATED_SOCKET_PATH"
export THEOREM_LOCAL_SEARCH_LM="$PRIVATE_MODEL_CONFIG"
export THEOREM_LOCAL_SEARCH_RECEIPTS="$(mktemp -d)"
python -m pytest -q -s apps/harness_generations/tests/test_live_optimizer_workers.py
python -m pytest -q apps/harness_generations/tests/test_hg_a39_sandbox_boundaries.py
```

The combined live worker run passed both tests in 33.66 seconds. A second
execution covering the worker changes committed in `5ddab0e` passed the
same tests in the harness test suite, with 55 passed and six unrelated or
separately gated skips. It produced byte-identical GEPA output and usage
arrays. OpenEvolve's IDs and configuration digest vary with each run.
Both stored receipts selected the same output policy. Each artifact
contains generated source as data only, where present. Never execute that
source on the host.

| Artifact | SHA-256 |
| --- | --- |
| [OpenEvolve](openevolve.json) | `09374883077611d02b93ddbcad09216fa1e7925ba3d470fb5387b51d3fe4d282` |
| [OpenEvolve repeat](openevolve-repeat.json) | `2266767b15c1f0613590a1688ae0b1dccb4524fd075b4cffe471bc711c07360a` |
| [GEPA](gepa.json) | `84ec55b8ab77d0881dfdc7c139cc42e5bc9bfe777f9b252e0b381530dcff8959` |
