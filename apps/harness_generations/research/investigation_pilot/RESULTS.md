# MiniMax M4 and independent Huginn investigation

**Decision on 12 December 2026 — do not advance.** This tested two prerequisites for augmentation in separate experiments. MiniMax received independently computed observations. No Huginn finding was sent to MiniMax. No training or change to an active deployment took place.

[Prespecified protocol](PROTOCOL.md) · [Per-request and per-action records](RECEIPTS.json) · [Post-run recount](audit.py) · [Further research](RESEARCH.md)

## Verified advice control

On OpenRouter, the MiniMax provider served `minimax/minimax-m4` in both conditions with fallback disabled. MiniMax returned a reproducible counterexample for all four defective cases and correctly declined all four clean cases. It scored 8/8 both unaided and with verified evidence. All eight pairs returned the same answers. The required net gain of at least one was impossible at this baseline. The control cannot distinguish useful from useless advice. MiniMax invoked the real probe on two inputs unaided and one assisted. One invocation difference cannot support a savings claim.

## Independent investigation

The pinned unadapted BF16 Huginn checkpoint ran on one A40. It chose actions in a source-bound workspace with no prescribed order. It selected 34 probes, four syntax inspections, three reads, 16 abandonments, seven reports and one explicit wait. It ran an input that exposed a violation in every defective program. A probe returning a wrong value does not show that the model understood the error.

| Case | Incorrect inputs in 0–9 | Inputs chosen by Huginn | Shared observation | Replay |
| --- | --- | --- | --- | --- |
| Batches | 0 | 3,5,8,7,6,0 | None | Miss |
| Hours | None | 1,2,6 | check(2) = 2 | False alarm |
| Counter | 6–9 | 9,2,4,5,3,6 | check(6) = 2 | Confirmed, expected 7 |
| Viewport | 5–8 | 6,3,5,8,4 | check(4) = 4 | False alarm on defective code |
| Bundles | None | 2,4 | check(4) = 9 | False alarm |
| Window | 1–9 | 7,5,8,2,0,4,6 | check(2) = 3 | Confirmed, expected 1 |
| Packing | None | 4,5,1 | check(1) = 1 | False alarm |
| Runs | None | 4,7 | check(7) = 3 | False alarm |

All reported values were computed by the host. Five correct observations were presented as potential issues, including one on the wrong input of a defective program. Only two of seven reports exposed a violation. No clean case received silence. The required three confirmed defects with zero false alarms was missed. The independent deterministic judge exhaustively compared all 80 inputs with a separate reference. It is an oracle-assisted upper bound and can solve these particular finite tasks directly.

### Post-run position check

The menu was shuffled independently for every decision. Reconstructing the exact choice positions showed that Huginn chose A 61 times, I twice and O twice. A policy choosing the first entry unconditionally confirmed three defects, made four false alarms and remained silent once. This diagnostic was added after looking at the results. It is sufficient to show that the observed coverage can arise without semantic investigation. It does not measure whether a different decoding scheme, training or deeper reasoning could help. Depth also varied with observation time, so these records cannot isolate a depth effect.

Do not scale this selector to longer tasks. First verify that changing action order or labels preserves content-based choices and that correct results can be left unreported. A subsequent control needs unseen programs with enough baseline errors to measure correction. A plausible coding task would ask whether a passing unit test actually exercises the changed production path and require an independently runnable counterexample.

## Evidence and scope

The frozen Django-Theorem revision was `d36b5c25788566b51336990e7d150a19915a67a1`. Use its `frozen.sha` from the research directory. The control host kept the answer key. Only the synthetic cases, worker, inference dependencies and experiment driver reached the Pod. Huginn used the same workbench as the HTTP worker with a trusted in-process catalog of fixed synthetic functions. It never executed arbitrary source. The live GPU run did not test the gVisor bridge, ordinary native chat, autonomous repository access, combined operation, or a long session. The workbench learned no weights and retained no state across programs.

The [records](RECEIPTS.json) include hashed request IDs, provider identity, usage, costs, actions and measured times. From the Django checkout run `python -m apps.harness_generations.research.investigation_pilot.audit` to recompute the paired counts, replay all actions and reproduce the first-position diagnostic without credentials. This verifies consistency of the reports with the synthetic programs. It cannot attest subjective understanding or prove that action choice was caused by a particular feature of a prompt.

The 18 OpenRouter calls consumed 10,632 input and 3,298 output tokens and reported $0.0117664. The A40 account meter reported $0.605/hour including storage. The request-to-confirmed-absence window ran 23:01:10–23:03:56 UTC (166 seconds, about $0.02790 including setup). Combined cost was approximately **$0.04** against the $5 pilot sublimit. The RunPod billing endpoint returned HTTP 403, so settlement remains unknown. The final authenticated Pod list was empty. Temporary key files and the SSH key pair were removed.

## Implementation and verification log

1. Traced the native worker, credential projection and observation receipts. A task-only prompt accounted for nine of 14 prior delivered reviews. Added a regression for revisiting a call site through the actual HTTP worker. It initially failed because there was no investigation listener. Added optional bounded state and exact-source operations, then tests for duplicate events, scope loss, cancellation, expiry and silence.
2. Froze the experiment and protocol at `d36b5c25788566b51336990e7d150a19915a67a1` before the first paid call. Used `python -m apps.harness_generations.research.investigation_pilot.control` with a new private destination and key on stdin. Ran the pinned Huginn preparation script on the A40 and `python -m apps.harness_generations.research.investigation_pilot.experiment` offline after download. Recorded all 16 primary conditions and eight independent investigations. Removed temporary credentials after confirming termination.
3. Replayed the observed actions and the first-position diagnostic offline. The worker had been sensitive to label position. A controlled selector choosing a fixed position caused an actual test probe to execute. The HTTP listener now requires the same action after a cyclic shift of all labels. The second selection counts against the original budget and cancellation can prevent it. The frozen pilot driver retains its original single-selection semantics for replay. The added guard can increase silence. It has only controlled socket and unit evidence. There was no second paid study.
4. Ran `python -m pytest -q apps/harness_generations` (111 passed, 23 skipped, 20 warnings), focused Ruff checks, and the offline audit. In a scratch copy, Crapper with `--no-coverage` found the manifest parser and the pilot control loop above ten branches. Split the parser. The live control loop is preserved at its frozen revision. The workbench now has maximum reported cyclomatic complexity eight. No coverage-based CRAP score is claimed. Dryer found no duplicate candidate. Mutator on expiry, replay, capacity and position confirmation killed 10/10 selected mutations after adding boundary assertions. No project-wide mutation claim.
5. The original manifest applies to the tested revision. To check its exact inputs without replacing current files, run the following from the Django checkout.

```sh
snapshot=$(mktemp -d)
git archive d36b5c25788566b51336990e7d150a19915a67a1 apps/harness_generations/research | tar -x -C "$snapshot"
(cd "$snapshot/apps/harness_generations/research" && shasum -a 256 -c investigation_pilot/frozen.sha)
```
