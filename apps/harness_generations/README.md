# `apps.harness_generations` — Harness Generations 1.0 Evolution Lab

Control-plane service for **SPEC-THEOREM-HARNESS-GENERATIONS-1.0** (`HG-TR15`–`HG-TR20`, `HG-A35`–`HG-A40`, `HG-R01`–`HG-R06`).

## Responsibilities and boundaries

- **Authenticated experiment intake (`/api/v1/harness-generations/experiments/`)**: Machine-key scoped (`evolution:submit`, `evolution:read`, `evolution:cancel`) idempotent manifest submission matching Rust's `rustyred-thg-server::harness_generations_api::DjangoExperimentClient`.
- **Immutable artifacts (`/api/v1/harness-generations/artifacts/{handle}/`)**: Content-addressed SHA-256 readback verification; refuses tampered, quarantined, or cross-tenant reads.
- **No direct active-ref writes**: Django never writes Theorem's active generation refs (`harness/<tenant>/<id>/active`); results return via signed candidate artifacts verified independently by Theorem's native owner.
- **Crash-safe worker (`worker.py`)**: Persists `provider_launch_token` and `LAUNCH_ACCEPTED_UNACKED` atomically so crashes before launch, after accepted launch before ack, and before publication never trigger a duplicate billable provider launch (`HG-A36`).
- **Protected sandbox (`sandbox.py`)**: Executes candidates in an isolated directory with read-only evaluator & holdout files verified before/after by SHA-256, stripped credentials, AST boundary checks, and compute timeout caps (`HG-A39`).
- **Pinned upstream adapters**:
  - `openevolve_adapter.py`: Pinned to `openevolve==0.4.1` (`HG-A38`).
  - `gepa_worker.py`: Pinned to `dspy==3.5.0` + `gepa==0.1.4` (`HG-A40`).
- **Research qualification harnesses (`research/`)**: Strictly env-gated (`THEOREM_RUN_HUGINN_LIVE=1`, `THEOREM_RUN_HUGINN_LORA=1`, `THEOREM_RUN_RESEARCH_STUDY=1`) suites for `HG-R01`–`HG-R06` pinned to `tomg-group-umd/huginn-0125` (`bb6621b65e90b6a4b9b29ef88dc83866d450470c`). Never mock GPU/live-model passes.
