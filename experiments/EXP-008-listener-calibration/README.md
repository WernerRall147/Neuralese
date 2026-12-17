# EXP-008: Does a calibrated listener change the hidden-card result?

| | |
| --- | --- |
| **Question** | Why did the English listener in [EXP-007](../EXP-007-hidden-card/README.md) score below chance? Does the comparison survive a copy cue and a change of model? |
| **Checkpoints** | SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, pinned by revision and fingerprint in [protocol.json](protocol.json) |
| **Methods** | Balanced position rotations, held-out English calibration, paired five-channel replay |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. Follow-up to [F-016](../../findings/F-016-reading-is-not-listening.md). [Report](results.md), [trials](results.json), [diagnostics](order.json), [F-017](../../findings/F-017-listener-prompt.md) |

## Results

*Measured.* The protocol was fixed in `3562df2`, the main run used `adc47c6`,
and the separate exploratory checks used `bf838c6`. The copy examples won on
calibration and passed the thresholds on fresh labels. The original SmolLM2
packets and all five channels' three-way probabilities matched EXP-007 exactly.

| Model | Validation English: original to copy | Replay English: original to copy | Replay residual: original to copy | Copy prompt, random vector | Blank |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M | 39 to 180 of 180 | 118 to 658 of 660 | 242 to 660 of 660 | 192/660 | 220/660 |
| Qwen2.5-0.5B | 32 to 179 of 180 | 74 to 660 of 660 | 322 to 660 of 660 | 173/660 | 220/660 |

*Measured, exploratory.* The first two slots each admit a next card. Of the
120 eligible fresh-label pairs per model, the original English listener selected
that next card in both arrangements for 107 pairs on SmolLM2 and 97 on Qwen.
With copy examples the count was zero on each model. Across the entire vocabulary,
the requested label was the highest-scoring next token on just 56/180 and 170/180
copy trials respectively. See [F-017](../../findings/F-017-listener-prompt.md).

*Interpreted.* The difference between channels depends heavily on what the
receiver is asked to do. Neither model demonstrates a general advantage for
vectors over English. The task rewards matching a familiar label among three
known alternatives, not generating a free-form message.

## Predeclared comparisons

*Hypothesis.* Repeating the same sentence after a list is ambiguous: another label
can be a plausible continuation. The original English prompt may suppress the target
and favour particular list positions. A request to copy should help. If the original
does as well across positions or the alternative fails on fresh words, this account
is weakened. These are behavioural tests, not a mechanism for reading intent.

1. **Calibration.** For every triple of the six calibration words, make three cyclic
   rotations in protocol order and try all three targets. That is 180 English trials
   per prompt and model. Measure the same scenes with the space-prefixed `x` token.
   Test the original sentence, a single added word (`same`), a copy instruction,
   two labelled copy examples and removal of the card list. Without the list, restrict
   scoring to the same three labels but never show them in the prompt.
2. **Choose once.** Only `same`, `instruction` and `examples` are eligible. Maximize
   the worse of the two models' English accuracies, then their sum, then prefer the
   earlier candidate in protocol order. No vector scores or other labels enter this
   choice. A shared listener passes only if both models score at least 80% overall
   and at least two thirds at every target position. Retain the winner even on
   failure and mark a failed calibration or validation exploratory. No retuning.
3. **Validation.** Run all five English prompts with the identical rotation rule on
   the six disjoint validation labels. Apply the same gate to the already chosen
   listener. The `same` contrast changes only the final clause. The `no_list`
   contrast removes the list but also changes prompt length. Neither is evidence
   of a specific internal mechanism.
4. **Paired replay.** Use the original [EXP-007 protocol](../EXP-007-hidden-card/protocol.json)
   and exact 660 ordered trials, with the original and chosen listeners on each
   checkpoint. These 12 labels are separate from calibration and validation, but
   the original SmolLM2 outcome was already known. Do not select on replay scores.
   Keep the sender and serialized messages identical between listener prompts.
   Use the literal label, expected embedding at layer 0, residual at layer 8,
   seeded matched-norm random control at layer 8, and blank. Layer 8 is an absolute
   block index, not the same fraction of either network. Never transfer vectors
   across checkpoints.

## Scoring and scope

Use the next-token probabilities of the space-prefixed cards. Record their total
mass before conditioning and their conditional probabilities. Select the largest,
breaking ties in display order. Report hits by target position, target probability,
how often it falls below blank, and changes in the selected label when rotating
the same scene and target. A blank listener must get exactly one in three right.
For paired replays report gains and losses on the same trials, not just the totals.

Use EXP-007's nearest input embedding, logit lens and context-mean readouts. For
both checkpoints build fresh float16 reference vectors from the eight EXP-006
carriers at the corresponding layer. They are study prototypes, **not** new
validated dictionary entries. Readers see the three candidates and the packet,
not the target or the listener choices. Measure recovery and KL in bits from the
packet-induced distribution to each English substitution, including oracle and
uniform baselines. Correct copying is not proof of understanding. Trials share
labels, vectors and scenes; do not treat them as independent observations.

## Reproduce

From a Git checkout with Python 3.11 or later:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-008-listener-calibration/run.py --output-dir ../exp008-replication
```

The first run caches the two pinned open models. Append `--offline` if both are
already cached. The runner checks the model name, revision and weight fingerprint
and refuses labels that split into multiple tokens. It loads one model at a time
on CPU. Use a separate output directory for a replication. With no output directory
the runner prints only the report. No training, sampling or model API is involved.

*Measured.* The Windows CPU run took 1,897.797 seconds for the main protocol
and 208.593 seconds for the probes, including cached model loads. The report
records the environment. This is one run by the original team, not an independent
replication.

## Reading the trial data

- `calibration` and `validation` contain English and blank trials grouped by
   checkpoint and prompt. `summary.selected` is chosen only from calibration.
- `replay` stores the exact wire messages once per checkpoint and the two sets
   of responses. Pair rows by `trace_id`, including the original EXP-007 run.
   The answer key and trace IDs never go into the listener prompt.
- `target`, `reads` and the positions of `p` and `kl_bits` use zero-based card
   order. `mass` is the sum of the three label probabilities before normalization;
   `mass * p[target]` recovers the full-vocabulary probability for that token.
   A high forced-choice score can coexist with very little probability on the cards.
- In the paired replay, `order_changes` is null: each scene has only its original
   order. Only the two English splits test rotations. The `dictionary` readout key
   is retained for compatibility with EXP-007 and denotes the study prototypes here.
- `provenance` records both protocols, the toolkit and source experiment commits,
   model details, a digest of the ordered scene schedule and runtime information.

## Exploratory order probe

After fixing the main protocol, inspecting the EXP-007 English confusion matrix
suggested an adjacent-card pattern. This additional test does **not** enter the
selection rule or the validation gate. It reuses the validation labels and is
not an independent confirmation.

For each checkpoint, run the three missing permutations of each validation
triple with the original listener and the selected listener. Pair each earlier
trial with the unique new order that keeps the target and its slot unchanged
but swaps the two distractors. For English and blank, count pairs where the
listener picked the target both times (`both_target`), followed the immediately
next slot both times (`both_next`) or changed the chosen word (`changed_word`).
There is no next slot after the final card. Never wrap to the first card.

For the historical EXP-007 checkpoint only, also repeat the same swaps on each
original English trial. This extra diagnostic was added after an interactive
check of those swaps. It uses a direct uncached forward pass on the whole rendered
prompt and stores the new probabilities, trace IDs and confusion matrix under
`exp007_swaps`. Do not count this as a new validation set.

**Exploratory full-vocabulary check.** After an interactive comparison, also
recompute every validation English trial for the original and selected prompts
without a prefix cache. Save the unrestricted top token ID and decoded token,
the target token ID, and the choice among the three labels. Score only an exact
next-token ID match (including the leading space). This is stricter than choosing
among the three labels and does not grade a full generated answer. It is not a
selection criterion. `different_from_cached` counts changes in the three-way
choice relative to the cached primary run.

```sh
python experiments/EXP-008-listener-calibration/order_probe.py --offline --results ../exp008-replication/results.json --output-dir ../exp008-replication
```

The probe saves the reversed trials and scores in `order.json` and records the
SHA-256 of its exact input file. That digest can differ with line endings.
