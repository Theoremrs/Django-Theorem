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

HG-R01/R02 require authorized Huginn runtime/GPU and model pins. R02 takes
explicit training and independent assessment text and a token cap, checks the
original base parameters in situ, and compares assessment logits before and
after reloading onto a fresh pinned base.

HG-R03/R04/R05/R06 take operator-owned plans at
`THEOREM_HG_R0x_PLAN_JSON` and `THEOREM_PROTECTED_RESEARCH_FACTORY=module:attribute`.
The operator runtime owns the protected evidence, concrete scoped components,
approved budget enforcement, durable evidence recording and actual inference
or training. The harness gates execution before loading the runtime. Matched
studies counterbalance via seeded random order, retain missing cases and
measure uncertainty over complete causal-lineage rows. An inconclusive or
regressive study is a valid measurement, not an improvement. R06 runs only if
the actual runtime supports and verifies scoped checkpoint/restore and
revocation. No default GPU or persistent-state runtime is supplied.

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
