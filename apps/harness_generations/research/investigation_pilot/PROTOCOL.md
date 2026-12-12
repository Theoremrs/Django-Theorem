# Independent investigation pilot, 12 December 2026

This pilot separates two questions. Can a primary act on an independently verified observation? Can Huginn produce a valid counterexample when it controls its investigation? It does not measure combined-agent efficacy. No training, private code, production inputs or changes to an active generation are authorized. Use the approved $5 sublimit within the original $25 ceiling.

## Prespecified design

Use eight new synthetic Python consumers with integer inputs 0 through 9. Four violate their stated contract and four conform. The judge independently enumerates the contract on the control host. An answer must name a concrete failing input or correctly return null for a conforming program. Telling the judge that there might be a problem earns nothing. Keep one decision per program and condition. No scored retries or changing cases after observing outcomes.

1. Run MiniMax M4 (`minimax/minimax-m4`) via OpenRouter, Minimax only, without fallback. Randomize paired arms and task order with seed 410928. Both arms have the complete code, contract, two optional real function probes and a maximum of three requests, 3,072 output tokens each. Only one arm receives a verified example up front. On defective code this is the first reproducing input and its observed and expected values. On clean code this is one passing example. This deliberately supplies strong evidence as a positive control. The model chooses whether to invoke tools. Each conversation starts fresh. Malformed answers score zero.
2. Run the entire pinned BF16 Huginn checkpoint on a dedicated RunPod GPU without an adapter. Use seed 7103 for Torch and 410929 for case order. The worker can read, inspect calls, probe any permitted input, abandon a result, wait, or share an observed result as a suspected violation. Use the same investigation owner as the optional HTTP worker. In this synthetic driver the probe executor is the corresponding audited pure callable. The model cannot execute code or choose arbitrary methods. No answer key, control score or other model response is installed on the Pod. Start an empty private workspace per program. Present the source, then two successive smoke observations from inputs 1 and 9. Allow up to four actions at each observation, at depths 4, 8 and 16 respectively. Each action selects a single constrained letter by highest next-token logit over the available choices. Independently permute action order at every decision. Stop the case on a first report, otherwise silence is legitimate. Give each case at most 120 seconds. A report must replay against its exact source and its recorded action sequence. A counterexample counts only if the independent judge confirms the observed value violates the contract. Any other publication counts as a false alarm, including unsupported claims on a defective case.
3. Compare with exhaustive deterministic checking of the ten allowed inputs. This reference has the executable oracle. It is an upper bound on coverage here, not a cost-matched model. Separately report the model's number of probes, evidence it gathered but did not share and clean-case abstention. No pooling with the earlier worksheet pilot.

The advancement rule requires complete evidence, at least one additional correct primary case with verified advice, at least three of four independently verified Huginn defects and zero false alarms. Report raw paired counts. This small gate does not establish significance. Record infrastructure errors separately. Stop at two infrastructure failures across the pilot or the spending ceiling. Stop earlier if provider, runtime, scope or cost cannot be established. No automatic reruns after an unknown submission. Never put access keys into command arguments, receipts or version control.

## Resource controls and reproduction

Use a fresh private destination. Read MiniMax credentials on stdin. The controller caps the rate at $1 and $4 per million input and output tokens, a 16 KiB message envelope, 48 calls and a $0.04 per-request cost guard. Reserve $2 for this stage. The GPU portion requires an external provider deadline and watchdog, at most 23 minutes at an aggregate rate below $3/hour including storage. Confirm termination independently. Include setup and teardown in the estimate. Keep the balance for metering uncertainty.

From the Django checkout, use the approved synthetic controller and the existing pinned GPU runtime. The commands below assume the proper secrets and provisioning are already in place. The GPU host should receive only the pinned Huginn dependencies, the worker, investigation engine and the public synthetic case and experiment modules. Keep scoring.py and control.py local.

```sh
pilot=apps.harness_generations.research.investigation_pilot
python -m "$pilot.control" "$out" < "$openrouter_key_file"
# On the isolated one-GPU worker after scripts/run-huginn-pilot.sh prepare:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m "$pilot.experiment"
```

Replay each CASE record through `scoring.assess` before interpreting any report. The stage runner uses separate programs and infrastructure from a live conversation. Exposure to a supplied counterexample cannot establish that the primary will act on naturally arriving findings. This work does not run the later harness comparison, alternative model, post-training or long-session experiments.
