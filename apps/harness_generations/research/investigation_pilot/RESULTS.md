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
