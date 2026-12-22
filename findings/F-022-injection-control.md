# F-022: Qwen gave an accepted use for 0/8 word states and 4/8 answer-colon states

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Model** | Qwen2.5-0.5B-Instruct at `7ae55760`. [Full revision and weights fingerprint](../experiments/EXP-013-injection-control/results.md#provenance) |
| **Experiment** | [EXP-013](../experiments/EXP-013-injection-control/README.md), following [F-021](F-021-use-calibration.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-22 |

## Claim

*Measured.* At the same layer and receiver position, the state captured on
`compass` gave `. (empty)` while the state captured four tokens later, at
the colon of `Used for:`, gave `navigation`. Across eight written objects,
the first intervention elicited an accepted use on 0/8 and the second on 4/8.
The [primary test failed and the separate positive control passed](../experiments/EXP-013-injection-control/README.md#predictions).

## Same receiver, different source

*Measured.* We kept the [EXP-012 receiver](../experiments/EXP-012-use-calibration/calibration.json)
and its demonstrations frozen. The written source ended in `Item: compass. Used for:`.
A single causal forward pass, with no logits or generated answer, supplied
two residuals after block 16 of 24. The earlier state was taken at the final
name token. The later state had also processed `. Used for:`. We did not feed
the source the answer `navigation`.

*Measured.* In separate fresh calls the receiver saw `Item: unknown. Used for:`
after the same demonstrations. Each packet contained just one float16 vector
and its standard model, shape, layer and format fields. We replaced either
the final colon at position 75 (answer) or `unknown` at 71 (description),
never both. Each written name counts once. The last piece of `toothbrush`
and its colon were one position later in the source than for the other names.

## Evidence

*Measured.* Compass rows from the [generated report](../experiments/EXP-013-injection-control/results.md).
`empty` is the first complete alphabetic word, not a missing observation.
Rank and probability are for the space-prefixed lowercase `navigation` token
over the full vocabulary. Unrounded uses the source float32 vector directly.

| Source | Site | Real | Unrounded | Blank | Self | Random | Swapped | Rank | Probability |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| word | answer | empty | empty | unknown | unknown | a | not | 158 | 6.98064e-07 |
| word | description | unknown | unknown | unknown | unknown | unknown | unknown | 160 | 0.000482478 |
| colon | answer | navigation | navigation | unknown | unknown | not | measuring | 1 | 0.715537 |
| colon | description | unknown | unknown | unknown | unknown | unknown | unknown | 1008 | 4.00569e-05 |

*Measured.* All four unrounded compass continuations matched their packet
token IDs. The blank, the receiver's own round-tripped state, a norm-matched
random vector and a swapped real packet each scored 0/8 accepted uses in
every condition. Below, strict means the canonical use first, named counts
the object name first, agreement counts the written first word and conditional
restricts accepted hits to the six written successes.

| Source | Site | Channel | Accepted | Strict | Named | Agreement | Conditional |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| word | answer | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | answer | real | 4/8 | 2/8 | 0/8 | 3/8 | 3/6 |
| colon | description | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |

*Measured.* With matching colons the exact hits were `sleeping` for pillow
and `navigation` for compass. The frozen phrase list also accepted `protecting`
for umbrella and `measuring` for thermometer. The misses were `cleaning` for
scissors, `washing` for toothbrush, `reading` for telescope and `studying` for
microscope. No credit was added after scoring. Direct written names scored
6/8 accepted and 3/8 strict. [Every continuation and packet](../experiments/EXP-013-injection-control/results.json).

## Interpretation and limits

*Interpreted.* The positive control rules out a blanket claim that layer-16
replacement at the answer colon can never elicit an appropriate use. It does
not show that a name state encodes only a word or that the original clue packet
lacks information. The later source differs in both token role and available
context. It may carry an already forming use prediction. Replacing a single
state also leaves other positions and the earlier attention history untouched.
The scoring vocabulary is finite, the sample is small, and both roles used the
same checkpoint. This is not a demonstration of a general concept language.

## Open question

With the receiver fixed at the answer colon, where along `. Used for:` does
the change first appear, and does a length-matched neutral suffix show it too?
