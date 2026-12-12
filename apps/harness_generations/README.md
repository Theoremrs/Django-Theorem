# Harness Generations Evolution Lab

Django owns tenant-scoped experiment jobs and immutable candidate artifact readback. It does not attest protected assessments or write Theorem's active generation refs as part of an optimizer run. Candidates remain proposals until independently admitted and qualified by Theorem's native owner.

## Experiment and worker contract

Machine keys for submission, status and cancellation need `evolution:submit`, `evolution:read` and `evolution:cancel`, respectively. The submission binds the authenticated tenant and a frozen objective, purpose, locality, incumbent, source digests, evaluator and optimizer pins, and budget. A repeated idempotency key returns the original job only when the frozen request is unchanged. A control plane refuses `local_only` by default. Set `HARNESS_EVOLUTION_LOCAL_DEPLOYMENT=true` only on a lab deployed on the authorized local machine.

Celery Beat sweeps committed jobs and undelivered callbacks. Run the experiment consumer on a dedicated trusted runner with `celery -A theorem_control worker -Q harness.evolution`. The default worker should still consume `celery` for reconciliation and completion callbacks. Use a shared broker in a multi-process deployment. A durable database claim precedes the only provider submission; a missing response becomes `launch_outcome_unknown` and does not authorize a replacement. Reconcile from provider evidence keyed by the Django job UUID only. With a provider token, poll the original launch. Missing settlement cost stays null, not zero. Cancelling any job state stops publication and clears stored local inputs and candidate checkpoints. Existing artifacts are quarantined. A checksum preserves exact idempotent replay without restoring erased bytes. Prelaunch cancellation records zero cost only when no claim or acceptance existed. Known spend is preserved, and unresolved provider allocation can still be reconciled without downloading an artifact.

Django serves completed artifacts at `/api/v1/harness-generations/artifacts/{handle}/` with verified exact bytes and `X-Artifact-Sha256`. The completed artifact must belong to the authenticated job tenant. After publication, `HARNESS_EVOLUTION_CALLBACKS` configures a JSON object keyed by tenant ID, with `base_url` and `secret` entries or separate entries by locality. Delivery signs the compact JSON HMAC-SHA256 v2 tenant, harness, experiment, manifest, handle and digest tuple. HTTPS is required except for numeric loopback qualification. The callback carries only an artifact reference and signature. Rust must read the artifact back and revalidate current consent and incumbent before creating an unadopted candidate. Failure to acknowledge the callback does not alter the artifact or trigger another optimizer launch.

## Native local discovery

A registered local lab accepts `local_inputs` only for `local_candidate_discovery` with `local_only`, the deterministic optimizer/evaluator pins and the authorized foreground role. The native owner sends current `turn-instructions` and the exact canonical terminal journals keyed by experience ID. Django verifies the 256 KiB aggregate bound and matches the unchanged canonical Rust terminal journal bytes, whose event discriminator is `type`, to each frozen source digest before recording the job. The worker rechecks these inputs and needs no operator-created profile. The immutable input is not returned by status or artifact reads. This zero-spend lane is not a live optimizer result.

## Registered optimizer provider

Set `HARNESS_EVOLUTION_PROFILE_DIR` on the submitting service and workers. Only operators write that directory. Each `<manifest SHA-256 hex>.json` profile must name the exact `tenant_id`, `experiment_id`, `harness_id`, `manifest_digest`, `objective_digest`, `incumbent_ordinal`, `incumbent_composition_digest`, `purpose`, `locality`, `evaluator_pin`, `optimizer_pin`, `budget_ceiling_units`, and `pinned_source_digests_json` of the frozen job. Set `component_id` and `component_role` to the approved target. The `files` object maps each input name to an operator-provided relative `path` and prefixed `sha256`. Files outside the profile root and files whose bytes changed are refused. Profiles never contain candidate-writable files or checkout credentials.

- `theorem.deterministic-text/v1` with `theorem.duplicate-instructions/v1` accepts a pinned `seed` text. If the manifest selected experiences, each `experience:<experience_id>` file must contain the exact native terminal journal JSON bytes named by its frozen SHA-256. The evaluator checks the terminal prefix and emits only source digests and event count, never raw journal content. It removes repeated instruction lines with no external spend. This is a control-plane fixture, not a live optimizer or efficacy result.
- `dspy==3.5.0+gepa==0.1.4` accepts a `seed` and separately pinned `search_corpus` containing permitted `training_lineages`, `validation_lineages`, assessment lineage IDs, and examples. It uses `max_metric_calls` and `random_seed` from the profile. Never stage withheld assessment examples in the optimizer profile.
- `openevolve==0.4.1` accepts a `seed`, `search_evaluator`, and `search_corpus` with bounded `iterations` and `timeout_seconds`. Register its `optimizer_config_digest` independently. The supported native target is `turn-output-policy` with role `foreground-output-policy`. Before running search, the worker exports the pinned seed policy via the isolated runner and records it as `receipt.incumbent_output_policy` for native equality checking against the frozen slot. The optimizer proposes source in the isolated runner and the winner exports a bounded, declarative policy via `output_policy()` in that same isolation boundary. The artifact carries the policy plus population and alternative receipts, never an instruction to execute Python in the native host.

Live optimizer access requires `HARNESS_EVOLUTION_OPTIMIZER_ACCESS_FACTORY` to identify the deployment's provider-owner binding. It must check current grants, return the exact source digest set and the per-job hard cap in an `OptimizerAccess`, bind model calls to that hard cap, and return settled metering without resubmitting anything. This binding is called during preparation and recovery and must be side-effect free. No approved provider, no verified profile, or no current authorization means no launch. There is no live-model default. A provider can override the registered provider through `HARNESS_EVOLUTION_PROVIDER_FACTORY` when it implements the same durable acceptance contract.

## Candidate isolation and evidence

The search evaluator is trusted operator code. Its signature is `evaluate(candidate, holdout)`. Each `candidate.function_name(*args, **kwargs)` call sends only the candidate source and one permitted JSON input to a fresh gVisor container. The scoring code, expected outputs, complete corpus, credentials and production stores are never staged inside. The container has no network, host mounts, writable image, or Linux capabilities. Bounded JSON outputs are data, never a score or evaluator executable supplied by the candidate. A static audit can reject obvious policy violations earlier and is not the isolation boundary.

Install an operator-pinned Python image digest locally on an isolated Linux worker with a dedicated Docker daemon running `runsc`. Configure `HARNESS_EVOLUTION_SANDBOX_SOCKET` with that `unix:///` socket and `HARNESS_EVOLUTION_SANDBOX_IMAGE` with an `image@sha256:<digest>` reference. The image must contain `/usr/local/bin/python` and `/usr/bin/timeout`, have no embedded provider credentials, and run with the configured resource caps. Use `HARNESS_EVOLUTION_SANDBOX_DOCKER_BIN` if the Docker CLI is not `/usr/bin/docker`. No daemon, image or runtime means no qualification and no host-Python fallback.

The host cgroup permits 64 PIDs for the full runtime, including runsc's own Sentry and Gofer threads. The sandboxed UID receives a separate nproc limit of 16. The dedicated worker must fit both limits. Run `tests/test_hg_a39_sandbox_boundaries.py` with the pinned image and socket to check a clean control, deadlines, and exclusion of synthetic worker files and environment values through the real container path.

```bash
python -m pytest -q apps/harness_generations/tests apps/harness_generations/research
```

Local broker/database tests do not certify deployed broker restart, hostile workload isolation, live optimizer spend, or Huginn efficacy. Runtime, live optimizer, and research gates retain their explicit operator prerequisites. Native assessment uses the separate signed report producer documented in `protected_report.py`; optimizer access carries no evaluator signing key.

### Real worker and broker restart witness

`HG-A36` has an opt-in process test. Point `DATABASE_URL` at a **disposable loopback PostgreSQL** server with permission to create a pytest test database. Install Valkey or Redis, or point `HG_A36_BROKER_SERVER` at its server executable.

```bash
THEOREM_RUN_HG_A36_PROCESS=1 python -m pytest -q \
  apps/harness_generations/tests/test_hg_a36_process_recovery.py
```

The test creates a new broker with append-only persistence and a unique Celery queue in each case. It kills actual worker and broker processes, restarts each, and checks launch and immutable artifact counts against an independent, fsynced, nonbillable provider ledger. The cases stop before launch, after provider acceptance but before Django receives its token, after that same ambiguous acceptance followed by cancellation, and after a durable result checkpoint before artifact publication. No live provider, callback destination, deployment worker, or existing broker is used.
