# F-017: Copy examples raised English choices from 118 to 658 of 660 on SmolLM2 and 74 to 660 on Qwen

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`. [Full revisions and weight fingerprints](../experiments/EXP-008-listener-calibration/protocol.json) |
| **Experiment** | [EXP-008](../experiments/EXP-008-listener-calibration/README.md), following [F-016](F-016-reading-is-not-listening.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-16 |

## Claim

*Measured.* Changing the listener prompt almost eliminated the apparent advantage
of a layer-8 residual over literal English. The original repeated sentence often
elicited the **next card in the list**. With two demonstrations of copying, both
channels nearly saturated this three-way choice task on both models. Ranking
three labels correctly is not the same as predicting the requested next token.

## Evidence

*Measured.* We fixed the listener options and thresholds before scoring, then
selected one prompt using six calibration labels. Both checkpoints scored
180/180 on those labels with the copy examples. The prompt stayed fixed on six
different validation labels and the original twelve replay labels. The sender,
packets and ordered trials did not change between prompts within a checkpoint.

| English prompt on the fresh validation labels | SmolLM2-135M | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Original repeated sentence | 39/180 | 32/180 |
| Add the word `same` | 63/180 | 37/180 |
| Direct copy instruction | 175/180 | 179/180 |
| Two copy examples (selected) | 180/180 | 179/180 |
| Original sentence without the list (diagnostic only) | 180/180 | 180/180 |

*Measured.* Correct choices in the paired replay, out of 660 per cell. The
highest-probability of the three label tokens wins. The [report](../experiments/EXP-008-listener-calibration/results.md)
includes gains and losses, position breakdowns, probability mass, observer scores
and KL. The [raw trials](../experiments/EXP-008-listener-calibration/results.json)
include the actual float16 messages.

| Model and prompt | English | Expected embedding | Layer-8 residual | Random vector | Blank |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 original | 118 | 127 | 242 | 220 | 220 |
| SmolLM2 copy examples | 658 | 660 | 660 | 192 | 220 |
| Qwen original | 74 | 76 | 322 | 242 | 220 |
| Qwen copy examples | 660 | 660 | 660 | 173 | 220 |

## Exploratory checks

*Measured after examining errors.* The original SmolLM2 listener picked slot two
when the target was first in 200/220 trials, and slot three when the target was
second in 195/220. Holding the target fixed and swapping the two other cards,
it picked the next slot **in both orders** on 358/440 eligible pairs. The word
in that slot changed. A final-position target has no successor.

The same [swap diagnostic](../experiments/EXP-008-listener-calibration/order.json)
on the validation labels compared English with the unchanged placeholder. The
last column checks exact token identity across the entire vocabulary, using
the original validation orders without a prefix cache.

| Model and prompt | Both next, English | Both next, blank | Exact top token, English |
| --- | ---: | ---: | ---: |
| SmolLM2 original | 107/120 | 13/120 | 38/180 |
| SmolLM2 copy examples | 0/120 | 2/120 | 56/180 |
| Qwen original | 97/120 | 29/120 | 32/180 |
| Qwen copy examples | 0/120 | 2/120 | 170/180 |

*Measured.* On SmolLM2 all 124 unrestricted misses with examples were the
space-prefixed token `blue`, the last demonstration answer. The mean probability
assigned to the three candidate words was 0.33028, despite 180/180 correct choices
among them. The direct and cached three-way decisions agreed throughout.

## Interpretation

*Interpreted.* The results fit list continuation competing with copying. Removing
the list helps even though the final sentence stays the same. Explicit copying
helps even with the list present. The distractor swap makes a fixed preference
for one word an insufficient explanation. These tests do not identify a particular
neural mechanism. The copy examples also introduce a new candidate outside the
scored set. The original comparison is highly prompt-sensitive.

## Limitations

The three-way task is closed and near ceiling after calibration. Trials reuse
words, packets and scenes. There is one random direction per word, not independent
noise per trial. Both roles share weights within each checkpoint. Layer 8 is
not the same relative depth in the two models. The order and unrestricted checks
were added after seeing data and do not change the selection rule. An exact
next-token match does not measure complete generated answers or meaning.

## Open questions

Would changing the final demonstration from `blue` to another word move the
unrestricted errors with it? Can a listener selected on unrestricted outputs
transfer to unseen sender contexts without demonstrations?

## Replications

No independent replication yet.
