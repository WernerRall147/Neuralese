# F-016: The dictionary identified 660/660 layer-8 targets, but the listener chose 242/660

| | |
| --- | --- |
| **Evidence level** | 1: measured, not replicated |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` at `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| **Weights SHA-256** | `d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759` |
| **Experiment** | [EXP-007: The hidden card](../experiments/EXP-007-hidden-card/README.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-16 |

## Claim

*Measured.* A sender transmitted the residual at the target token after block 8.
Among the three visible labels, cosine to same-layer dictionary entries identified
the target in 660/660 trials. The same model in a separate listener role, with the
received vector replacing a placeholder, chose the target in 242/660 trials. Its
choice was the most likely of the three label tokens after the prompt suffix.

## Evidence

*Measured.* Extract from the [raw report](../experiments/EXP-007-hidden-card/results.md).
Chance is 220/660. Each trial used the actual serialized message, not the pre-quantized vector.

| Channel | Listener correct | Mean message bytes |
| --- | ---: | ---: |
| text | 118/660 | 5.33 |
| expected | 127/660 | 1778.67 |
| residual | 242/660 | 1787.67 |
| random | 220/660 | 1779.67 |
| blank | 220/660 | 0.00 |

*Measured.* Each reader proposed an English label without seeing the listener's
output. KL measures the change in the listener's three-way distribution when that
label replaces the packet. The oracle supplies the true label. The uniform baseline
averages the three possible substitutions. Listener only counts correct listener
choices missed by the reader.

| Channel | Reader | Correct | Listener only | Mean KL | Oracle KL | Uniform KL | Beats uniform |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| residual | nearest | 314/660 | 146 | 0.698384 | 0.230402 | 0.890144 | yes |
| residual | lens | 251/660 | 154 | 0.821447 | 0.230402 | 0.890144 | yes |
| residual | dictionary | 660/660 | 0 | 0.230402 | 0.230402 | 0.890144 | yes |

## Interpretation

*Interpreted.* Naming the target, preserving the receiver's response and making
the receiver select the right card are different objectives. In particular, an
English substitution can match the oracle exactly even when the listener fails.
The literal English baseline itself scored below chance. This is not evidence
that vector messages are generally better than English.

## Limitations

One checkpoint, one prompt pair, 12 familiar single-token labels. Each target has
one message per channel, reused across 55 scenes. The dictionary reader had a
reference for every candidate and did not search an open vocabulary. The random
control also reuses one direction per label. No independent participants, learned
protocol or inference about private reasoning. The recorded choices measure
next-token behaviour in this task only.

## Related work

*Cited.* [F-014](F-014-dictionary-words-steer-like-the-word.md) measured steering
using the reference dictionary itself. Here the sender used a different single
context and the dictionary served only as a readout.

## Open questions

**Follow-up:** [F-017](F-017-listener-prompt.md) tests the prompt explanation with
held-out labels and a second model family. The gap nearly disappears in the
three-way task, but unrestricted next-token predictions still differ. The results
above describe the original listener and have not been replaced.

Does the gap persist with a listener prompt that first passes an English-only
calibration on separate labels, new sender contexts and an independent checkpoint?

## Replications

No independent replication yet.
