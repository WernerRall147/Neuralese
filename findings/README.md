# Findings

Each finding is one claim, the evidence behind it, and how strong that evidence is. Read
the [evidence standard](../docs/evidence-standard.md) first. Levels run from 0
(observation) to 4 (causal), and every statement is labelled measured, interpreted,
self-reported or cited.

| ID | Finding | Level | Experiment |
|---|---|---:|---|
| [F-001](F-001-engine-matches-reference-runtimes.md) | A 300-line numpy engine reproduces SmolLM2-135M and SmolLM2-360M exactly, and Qwen2.5 and Qwen3 closely | 2 | [EXP-002](../experiments/EXP-002-engine-validation/README.md) |
| [F-002](F-002-logit-lens-reads-late.md) | The logit lens is uninformative for the first three-quarters of SmolLM2-135M | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-003](F-003-projection-fails-after-layer-0.md) | Nearest-embedding decoding fails from the first layer on | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-004](F-004-position-zero-attention-sink.md) | The first token becomes a massive-activation sink, 170× larger than its neighbours | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-005](F-005-self-verbalization-outlasts-projection.md) | The model can name tokens from its own residual stream long after projection fails, then loses them | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-006](F-006-analogy-exclusion-effect.md) | "King − man + woman" works, but most analogy success comes from excluding the inputs | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-007](F-007-injection-reveals-hidden-content.md) | Injected vectors steer behaviour at depths where every static readout fails | 1 | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md) |
| [F-008](F-008-runtime-backend-changes-transcripts.md) | Probability transcripts depend on the runtime backend, not just the model | 1 | [EXP-002](../experiments/EXP-002-engine-validation/README.md) |
| [F-009](F-009-no-runtime-exposes-hidden-states.md) | No serving runtime we tested exposes hidden states; logprob access varies | 1 | [EXP-002](../experiments/EXP-002-engine-validation/README.md), docs |
| [F-010](F-010-blas-threads.md) | Default BLAS threading makes small-model CPU research about 9× slower | 1 | [EXP-003](../experiments/EXP-003-cpu-threading/README.md) |
| [F-011](F-011-atlas-patterns-generalize.md) | The neuralese atlas: the SmolLM2-135M patterns recur in four models from two families | 1 | [EXP-004](../experiments/EXP-004-atlas/README.md) |
| [F-012](F-012-linear-shortcut-reads-early.md) | A linear shortcut reads the forming prediction far more faithfully than the logit lens | 1 | [EXP-005](../experiments/EXP-005-linear-readouts/README.md) |
| [F-013](F-013-identity-linearly-decodable-in-illegible-band.md) | The illegible band is not empty: token identity stays linearly decodable there, but mostly for familiar tokens | 1 | [EXP-005](../experiments/EXP-005-linear-readouts/README.md) |
| [F-014](F-014-dictionary-words-steer-like-the-word.md) | Context-averaged word vectors work as neuralese words: 88 of 90 dictionary entries steer like their gloss | 1 | [EXP-006](../experiments/EXP-006-dictionary/README.md) |
| [F-015](F-015-word-vectors-stop-working-in-the-band.md) | Word vectors stop working in the illegible band: behaviour reads them a little deeper than verbalization, then both fail | 1 | [EXP-006](../experiments/EXP-006-dictionary/README.md) |
| [F-016](F-016-reading-is-not-listening.md) | In a three-card task the dictionary identified 660/660 layer-8 targets, but the listener chose 242/660. Literal text scored below chance | 1 | [EXP-007](../experiments/EXP-007-hidden-card/README.md) |
| [F-017](F-017-listener-prompt.md) | Copy examples raised English choices from 118 to 658 of 660 on SmolLM2 and 74 to 660 on Qwen. These scores do not transfer directly to unrestricted predictions | 1 | [EXP-008](../experiments/EXP-008-listener-calibration/README.md) |
| [F-018](F-018-open-reconstruction.md) | Without a list of answers, layer-8 packets recovered 21 to 23 of 24 exact tokens across two checkpoints and two sender contexts. The last-example hypothesis failed its paired test | 1 | [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) |
| [F-019](F-019-derived-concepts.md) | With no answer word in either prompt, Qwen recovered the label on 11/48 trials and SmolLM2 on 0/48. The two-model prediction failed | 1 | [EXP-010](../experiments/EXP-010-derived-concepts/README.md) |
| [F-020](F-020-packet-reuse.md) | The same packets elicited the correct use first on 0/12 primary trials per checkpoint. Even written names often elicited another name | 1 | [EXP-011](../experiments/EXP-011-packet-reuse/README.md) |
| [F-021](F-021-use-calibration.md) | Qwen gave an accepted use for 10/10 held-out written names, but no accepted use first on the eight primary packet trials whose written names worked. SmolLM2 missed the gate | 1 | [EXP-012](../experiments/EXP-012-use-calibration/README.md) |
| [F-022](F-022-injection-control.md) | At the same Qwen answer position, written-word states gave 0/8 accepted uses and later answer-colon states gave 4/8. Each negative control scored zero | 1 | [EXP-013](../experiments/EXP-013-injection-control/README.md) |

## Adding a finding

1. Run an experiment that commits its script and raw output (see
   [`experiments/`](../experiments/README.md)).
2. Copy [`TEMPLATE.md`](TEMPLATE.md) to `F-NNN-short-name.md`, using the next free number.
3. Keep the claim to what the evidence shows, with denominators.
4. Add a row to the table above and open a pull request.

## Replicating a finding

Rerun the linked experiment and compare your output with its `results.md`. Then add a row
to the finding's **Replications** table, or open a **Replication** issue. A matching
independent replication raises a finding from level 1 to level 2. A failed one is just as
valuable: it lowers the level or narrows the claim.
