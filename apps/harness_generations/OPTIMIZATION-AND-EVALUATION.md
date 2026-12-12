# Protected evaluation and optimizer qualification

There are two distinct workloads. OpenEvolve and DSPy/GEPA generate proposals and
rank them with search evidence only. Neither has the signing key or access to
the protected assessment corpus. The protected evaluator registers the frozen
plan, runs paired incumbent/candidate trials, and signs the report for native
verification. It does not activate a candidate.

## Native protected evaluator

Run `protected_report.evaluate_and_publish` only in the evaluator service.
Configure a deployment-specific Ed25519 private key in that service and pin its
public key in the native deployment. Provide the exact deployment, tenant,
harness and candidate/incumbent revisions, the preregistered plan, an
authoritative trial runner, and a `NativeEvaluationPublisher` with the native
origin and a `ReportOutbox` rooted in an existing evaluator-private durable
volume. The publisher does not follow redirects. A report lost after submission
is retried byte for byte without rerunning trials. A claim without a sealed
report requires evaluator reconciliation, not automatic repeat spending. A non-committing plan response
prevents trial execution. The candidate's explicit authority and correctness
gates are included even when they fail. A mismatched trial deployment or
invalid incumbent baseline stops publication. The signatures are over the
domain-prefixed raw JSON UTF-8, not over a parsed and reserialized envelope.

There is no default full-composition evaluator runner. An operator must
provision a protected runtime that actually mounts the resolved compositions
and independently executes the exact frozen model/task bindings. The isolated
Python component sandbox is used for search and is not a substitute for those
native trials. A fixture, optimizer metric, or user-supplied result must never
be integrated as the authoritative runner. The report module exposes no signing
endpoint to optimizer jobs.

## Optimizer entry points

Install the `evolution-optimizers` optional dependencies in the operator's
optimizer worker. Configure a provider-side spending cap, separate from the
OpenEvolve iteration or GEPA metric-call bounds. Read back measured provider
cost after execution. Unknown cost stays unknown.

- `run_live_openevolve` invokes the pinned OpenEvolve controller with a
  generated evaluation bridge to the isolated Python sandbox. Only an approved
  search evaluator and search payload reach it. It keeps the incumbent/no-op
  and removal in the result, exports eligible population sources and ancestry,
  and ties checkpoint resume to the same output root and input pins. Requires
  an isolated gVisor worker and an approved LLM configuration. A structural
  source proposal is not evidence of a deployable native component.
- `run_live_gepa` invokes pinned DSPy GEPA for one declared text predictor and
  exports its selected instructions. It receives only the declared, disjoint
  search training and validation sets with structured feedback. It does not
  receive assessment examples. The operator resolves the pinned and capped task
  and reflection clients. Training and validation digests cover the actual
  records consumed, not just their declared IDs.

HG-A38 and HG-A40 live gates are off by default. HG-A38 needs an approved
checkpoint interval, trial iterations authorized for both the initial and
resume runs, and `THEOREM_OPENEVOLVE_COST_READER=module:attribute` that returns
the real provider usage cost for the isolated experiment. Both tests require a
new proposal and measured cost before they pass. The pinned DSPy offline test
can execute the real compile API with a fixture LM, but does not qualify
provider calls, gain, or worker publication.

## Research runners

### R01/R02 — Bounded synthetic GPU pilot

Run only on a separately authorized single Linux x86_64 NVIDIA worker. Use
Python 3.11, an Ampere-or-newer 24 GB-class GPU with native BF16, at least
32 GiB host RAM, and at least 40 GiB free local storage. Use a CUDA 12.4
compatible Linux driver, preferably 550.54.14 or newer. The four pinned
safetensors are 15,645,609,096 bytes (~14.57 GiB), before packages and cache;
the CPython 3.11 Linux CUDA 12.4 PyTorch wheel alone is ~733 MiB compressed,
before its NVIDIA runtime dependencies. Prefer staging packages and model
cache before GPU allocation where the operator can do so. Avoid simultaneous
model processes.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python -m pip install -r apps/harness_generations/research/requirements-huginn-cu124.txt
export HF_HOME=/workspace/hf
./scripts/run-huginn-pilot.sh prepare /workspace/huginn-prepare
./scripts/run-huginn-pilot.sh both /workspace/huginn-r01-r02
```

Use a fresh output directory per run, a private persistent artifact mount,
and GNU `timeout` from coreutils. Preparation downloads only the listed files
from the exact [Huginn revision](https://huggingface.co/tomg-group-umd/huginn-0125/tree/bb6621b65e90b6a4b9b29ef88dc83866d450470c)
and verifies safetensor LFS SHA-256 and reviewed remote-code bytes. Runtime
rechecks them and uses local cache only. Each command has a 900-second wall
limit. This bounds the executed process, not reservation/idle/transfer costs.
The infrastructure owner must enforce the approved monetary ceiling,
retrieve receipts, and terminate the instance on completion or failure.
See the [CUDA 12.4 driver requirements](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html#cuda-driver)
and [PyTorch 2.6.0 wheel instructions](https://pytorch.org/get-started/previous-versions/#v260).

- R01 uses two synthetic snapshots at recurrent depths 2 and 4, each with
  at most 48 input and eight continuation tokens. It requires a real,
  non-special continuation after the unchanged prompt prefix. It records
  synchronized latency, peak CUDA allocation and reservation, token counts,
  runtime identity and output-contract validity after each case. Fresh
  requests do not imply persistent hidden state.
- R02 runs one LoRA step with an independent synthetic probe. The shared
  trainer explicitly shifts Raven labels and requests a two-step gradient
  recurrence, checks nonzero adapter gradients in the recurrent block,
  requires changed adapter weights and an unchanged full base hash, and
  verifies the saved continuation and numerical probe after reload onto the
  exact fresh base. This is execution and reload evidence, not model efficacy.

Retain `snapshot.json`, `plan.json`, `runtime.json`, each `r01-*.json`,
`r02-reload.json`, the digest-named adapter directory, `disposition.json`,
provider settlement receipts and process logs. Provider spend in the local
runtime artifact is explicitly unknown until separately settled. Technical
success alone does not close the live resource-cost oracle, and no result
changes an active adapter. A timeout or missing disposition is incomplete.

### Local asynchronous review service

The standalone `research/huginn_worker.py` serves native private run snapshots
on a dedicated, single-tenant device. Use the R01 pinned environment, a
reviewed complete local checkpoint cache and a dedicated GPU isolated from
the primary model. Keep both processes on a trusted host with no untrusted
local clients. The listener has no network authentication. Never forward it
to a public interface or run it as a shared service.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m apps.harness_generations.research.huginn_worker --tenant example --port 18461
```

Start the native server with matching `THEOREM_HUGINN_TENANT=example` and
`THEOREM_HUGINN_URL=http://127.0.0.1:18461/infer`. Keep
`concurrent_inferences` at 1 in `THEOREM_HUGINN_LIMITS_JSON`. A verified
person must request `"cognitionEvidence": true` per private turn. Status-only
snapshots return JSON null. The service loads no training adapter, does not
connect to a database or tools, and holds no shared conversation state.

The listener treats a multiline continuation, a verbatim fragment of the
prompt after case and whitespace normalization, or a four-word phrase
repeated at least three times as abstention. These checks run in the side
worker before creating a finding. They can discard valid multiline feedback.
They cannot establish that a novel one-line claim is accurate. The foreground
still treats each finding as untrusted. The journal can distinguish an
explicit primary acknowledgment from silence, but neither serves as a
fitness score.

The listener verifies package versions, source and weight hashes before
loading. It restricts POST to a 128 KiB JSON request, the configured tenant,
a pinned checkpoint, at most 16 recurrent steps, a 2,048-token prompt and
192 generated tokens. The model supplies only an optional proposition.
The service binds it to the observed run and evidence, expires it after two
minutes, and records maximum uncertainty because there is no calibration.
One cost unit means one attempt, with every attempt independently counted
by the native host even when no finding is emitted. This is not a price
measurement. A disconnected client or elapsed deadline stops generation at
a token boundary. A hung GPU kernel still requires external supervision.

`research/test_huginn_worker.py` checks the real socket with controlled model
responses. The optional reviewed-source CPU test in `test_huginn_pilot.py`
exercises cancellation in the pinned Raven implementation using tiny random
weights. Neither establishes live advice quality.

### R03 — Continual Huginn adaptation

The shipped trainer reads an operator-only plan at `THEOREM_HG_R03_PLAN_JSON`
after `THEOREM_RUN_HUGINN_LORA=1`. Provision an existing private
`THEOREM_PROTECTED_RESEARCH_OUTPUT` directory, reviewed local Hugging Face
cache for the exact Huginn revision, and a locked compatible CUDA/PyTorch,
Transformers, and PEFT environment. Use a worker with network access disabled.
The trainer uses local-files-only model and tokenizer loading and will not
download weights. It never updates the active native adapter.

The plan supplies four pairwise disjoint lineage lists,
`batch_a_lineage_ids`, `batch_b_lineage_ids`, `prior_lineage_ids`, and
`new_lineage_ids`. Use at least two assessment tasks in each assessment
stratum. `training` maps training lineage IDs to approved text;
`tasks` maps held-out IDs to `{"prompt":"...","expected":"..."}`. Specify
`training_steps_per_batch`, `max_input_tokens`, `max_new_tokens`,
`recurrence_depth`, `budget_per_run` (input + output tokens), `seed`,
`minimum_useful_effect`, and `max_prior_success_drop` before execution.
The pinned Raven loss expects next-token labels already shifted. Its
training recurrence receives explicit no-gradient and gradient depths,
not the scalar inference setting. The study trains batch A on the frozen
base, then resumes its immutable adapter for batch B. It checks in-place
base hashes, seals batch and runtime provenance with safetensors, compares
held-out results against the base and both adapters, and reloads the earlier
revision and verifies a held-out continuation before ending. Prior retention
reports use the prespecified drop tolerance. No result changes an active ref.

### R04/R05 — Native journal evidence

With `THEOREM_RUN_RESEARCH_STUDY=1`, the shipped reader loads
`THEOREM_HG_R04_PLAN_JSON` or `THEOREM_HG_R05_PLAN_JSON`. Provision
`THEOREM_PROTECTED_RESEARCH_NATIVE_ORIGIN` (HTTPS or literal-loopback HTTP),
a private owner credential file at `THEOREM_PROTECTED_RESEARCH_TOKEN_FILE`,
and a fresh private output directory. These are operator controls, not
request parameters or import paths. The reader only issues authenticated
GETs. The operator runs the already approved and separately capped workload
on the native deployment; this reader cannot submit work or spend on models.

Freeze the `arms`, independent `training_lineage_ids` and
`holdout_lineage_ids`, the `tasks` with prompt, expected answer, and
task_family, and the `assignments` before analysis. Each assignment maps
lineage and arm to a distinct native run_id and exact tenant_id, deployment_id,
harness_id, generation_ordinal, composition_digest, model_provider, and
model_id. Plans declare the seed, foreground token bound `budget_per_run`,
and `minimum_useful_effect`. R04 also requires `contrasts` and
`primary_contrast`. The reader checks the durable start and completion
events, scores complete output independently, and records journal digests,
foreground usage, and observable cognition settlement/admission/use and
adapter evidence. Missing evidence remains distinct from failure.

These are **exploratory** measurements. The current native journal does not
attest a pre-admitted disabled, slow, or equal-budget treatment, or a mounted
neural adapter for each factorial arm. An admitted finding is not evidence
that the primary used it. The read order does not randomize the execution
of already-finished runs. R04/R05 can record a scoped contrast but do not
pass the controlled-study gate until native execution binds the treatment,
shared budget, model/adapter selection, and corresponding measured costs
and latency. R06 stays explicitly optional and deferred because the shipped
runtime has no scoped recurrent checkpoint/restore across snapshots.

### Protected native exact-text evaluator

Run the operator-only command `python manage.py assess_harness_exact_text
--assessment <private-config.json> --signing-seed-file <private-seed.hex>
--outbox <private-directory>`. The directory, corpus and signer are never
mounted by optimizer workers. The configuration keys are `native_origin`,
`binding` (deployment, tenant, harness and incumbent/candidate digest identities),
`plan` (the existing paired-plan shape with `task_family: "exact_text"`), and
`tasks` (lineage keys mapping to `{"prompt": "...", "expected": "..."}`).
Native must configure the corresponding evaluator public key and
`protected_trial_model_key`. Only the operator-selected direct loopback
catalog model is admitted. Its listener is an independently provisioned
nonbillable runtime, not a proxy to billable inference.

The signer registers both task/scorer commitments before either side runs.
It sends only the task to the native executor, checks each returned trial
scope, and publishes a signed report with the two native run IDs per lineage.
Native rechecks actual usage, latency, outcome, authority and exact correctness
against immutable native records. Expected answers are revealed only to the
trusted native report verifier, never the candidate/model or optimizer.
Cost units are measured total tokens when provided, not currency. A refusal
or ambiguous run leaves the slot claimed with no qualification. On a
publication-only failure the exact report is replayed without new trials.

This lane only executes supported tool-free foreground compositions. It is
not evidence for effectful tasks, real model quality from a fixture provider,
or paid/deployed operation.

### Protected multi-step evidence lookup

The operator-only command `python manage.py assess_harness` accepts the
same three arguments and binding as the exact-text command. Use
`plan.task_family = "evidence_lookup"` with a loopback catalog row
supporting native function calls. An entry in the private `tasks` map
could be

```json
{
  "prompt": "Identify the build failure in the status log. Return fact failure.",
  "documents": {
    "a-build": "status: build failure caused by missing asset",
    "z-news": "status: agenda unavailable"
  },
  "expected": {"facts": {"failure": "missing asset"}, "sources": ["a-build"]}
}
```

Each question plus document map is limited to 16 KiB, with up to 32
nonempty documents ordered by ID. Use IDs whose sort order reflects
recency when testing the recent-items strategy. The protected scorer
commits to `evidence_lookup/v1` followed by a newline and compact sorted
UTF-8 JSON. The scorer stays outside the model input. A correct answer
contains the same facts and cites the same one to three sources, regardless
of key order, citation order and JSON whitespace. Every citation must be
backed by a native search and read in that arm. Only the isolated
in-memory reads are available. This task gives no authority to use the
workspace or write files.

Native allows five requests total, a shared 35-second deadline, and at
most 512 generated tokens across all requests. The assessor verifies
returned usage against the step totals and signs outcomes for native
verification. A well-formed answer with a different diagnosis counts as
a loss. Invalid responses cannot qualify. This controlled task tests
retrieval behavior and structured answers, without establishing model
quality on unrestricted agent workloads.
