# Three separate questions about recurrence

[Recurrent depth](https://arxiv.org/abs/2502.05171) changes how much neural computation refines a representation within a call. The workbench instead retains source-linked results between calls. Changes to a learned adapter or adopted composition across generations form a third experiment. More depth need not give an agent more evidence or memory.

## Specialization after the independent probe

[Ren et al., Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.669/) studied process-supervised GRPO at intermediate recurrent states. Their math results motivate testing a mechanism. They provide no estimate of code-review benefit. The [method](https://aclanthology.org/2025.findings-emnlp.669.pdf) grades decoded intermediate snapshots and combines process and final rewards. The paper's rank-eight adaptation and outcome-only comparison are useful controls. Ordinary supervised adapter training in this repository does not implement that algorithm.

A Theorem adaptation could project each selected recurrent depth onto permitted actions, using an isolated training-only fork to score the observable consequences of each action. Do not export hidden states or private reasoning from a live chat. Give credit for reaching the correct consumer, finding a new reproducible input, ruling out a false hypothesis and abstaining on an exhausted clean case. Repeated reads, verbosity, agreement with a grader or the number of findings should receive no inherent reward. Charge for wasted probes. Keep the final reward tied to independent reproduction, count false alarms, and separately test whether a model learns to maximize silence.

Compare frozen, supervised, outcome-only GRPO and process-supervised adapters with the same base, depth, exploration and compute limits. Split by program family before optimization, keep the holdout outside the training host and check retention on previously learned tasks. Do not reuse the pilot as an unseen evaluation. Preserve each adapter separately and require an independent admission decision. No weights were updated as part of this pilot.

## Later experiments

Compare identical source access and budgets with and without retained working objects, then with a small instruction-tuned model, a deterministic checker and extra primary compute. Test real 10–30 minute native tasks only after there is evidence that verified observations help and that an investigator can produce them. Measure evidence delivery, actual subsequent checks, defect resolution, false alarms, time to first useful discovery, cancellation and foreground latency. Vary observation order and action labels to detect position bias. Do not interpret the presence of a second process or a different prompt as useful diversity.
