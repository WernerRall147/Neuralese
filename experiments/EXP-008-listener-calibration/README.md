# EXP-008: Does a calibrated listener change the hidden-card result?

| | |
| --- | --- |
| **Question** | Why did the English listener in [EXP-007](../EXP-007-hidden-card/README.md) score below chance? Does the comparison survive a copy cue and a change of model? |
| **Checkpoints** | SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, pinned by revision and fingerprint in [protocol.json](protocol.json) |
| **Methods** | Balanced position rotations, held-out English calibration, paired five-channel replay |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Follow-up protocol fixed after seeing [F-016](../../findings/F-016-reading-is-not-listening.md), before new scoring |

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
