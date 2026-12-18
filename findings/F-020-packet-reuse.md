# F-020: Neither checkpoint gave the correct use first on any of 12 primary packet trials

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`. [Full revisions and weights](../experiments/EXP-010-derived-concepts/protocol.json) |
| **Experiment** | [EXP-011](../experiments/EXP-011-packet-reuse/README.md), using the original [EXP-010 packets](../experiments/EXP-010-derived-concepts/results.json) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-18 |

## Claim

*Measured.* One Qwen vector had elicited `compass` when the receiver was asked
to name the object in [EXP-010](F-019-derived-concepts.md). Given the identical
bytes and asked what the object is used for, the receiver said `telescope`.
SmolLM2 stopped immediately on its own packet. Neither receiver produced
`navigation`. Both failed the [precommitted prediction](../experiments/EXP-011-packet-reuse/README.md#prediction).

## Same packet, different question

*Measured.* The original sender saw `an instrument with a magnetic needle that
points north`. Its pre-answer state was recorded before any word was generated.
The new receiver saw only the fixed text below and one unannotated float16
packet. There was no new sender run. Both calls used the same checkpoint.

```text
Description: unknown
Question: What is this object used for? Answer in one word.
Answer:
```

*Measured.* The primary intervention replaced the final colon at layer 16/24
on Qwen, 20/30 on SmolLM2. A separate diagnostic replaced `unknown` before the
question. For compass A the space-prefixed `navigation` token ranked 320 on
Qwen and 2,626 on SmolLM2 in the primary condition. At the earlier site the
first lines were `Unknown` and `a tool`. The second compass description literally
said `navigation`, so it was excluded from the primary set. Its packets also
failed: Qwen returned `telescope` and SmolLM2 stopped. See the [raw responses,
wire hashes and token scores](../experiments/EXP-011-packet-reuse/results.json).

## Evidence

*Measured.* Primary rows from the [generated report](../experiments/EXP-011-packet-reuse/results.md).
Of 16 descriptions for eight objects, 12 omitted the canonical use word and
four included it. Strict means an exact first complete word on line one.
Mention includes prespecified related phrases on that line. Named counts the
object name first. Best of eight ranks the eight use tokens offline; it never
restricts the receiver's vocabulary. Word, label and clue are separate text
inputs: the old prediction, the correct object name and the full description.

Qwen2.5-0.5B:

| Site | Key | Channel | Strict | Mention | Named | Best of eight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| answer | absent | real | 0/12 | 0/12 | 5/12 | 5/12 |
| answer | absent | blank | 0/12 | 0/12 | 0/12 | 2/12 |
| answer | absent | random | 0/12 | 0/12 | 0/12 | 2/12 |
| answer | absent | swapped | 0/12 | 0/12 | 1/12 | 2/12 |
| answer | absent | word | 2/12 | 4/12 | 3/12 | 10/12 |
| answer | absent | label | 2/12 | 6/12 | 5/12 | 12/12 |
| answer | absent | clue | 1/12 | 1/12 | 8/12 | 11/12 |

SmolLM2-135M:

| Site | Key | Channel | Strict | Mention | Named | Best of eight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| answer | absent | real | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | blank | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | random | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | swapped | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | word | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | label | 0/12 | 0/12 | 12/12 | 12/12 |
| answer | absent | clue | 0/12 | 0/12 | 8/12 | 10/12 |

*Measured.* Qwen correctly named the object in 7 of the 12 prior trials;
0 of those 7 packets now yielded the use first. SmolLM2 had no first word in
any of those 12 prior trials, so its word-only condition fell back to blank
every time. Both models scored 0/4 on the literal-key packets. Moving the patch
earlier gave 0/16 strict hits on each checkpoint. No real packet at either
site matched even a prespecified phrase on line one.

## Interpretation and limits

*Interpreted.* These receivers did not demonstrate a switch from naming to
use. A ranking among eight words can look encouraging even when the receiver
never says one of them. For example, with the correct written name SmolLM2
ranked the use first among eight on 12/12 trials but actually repeated the
name on 12/12. The weak text controls prevent attributing the failure to the
vector alone. Replacing the answer state may also erase information about the
question. The earlier site is a different intervention, not a clean test of why.

*Interpreted.* These are paired descriptions of eight familiar objects, not
independent trials. The uses are not unique, the phrase list is finite, and
the two checkpoint runs are not independent replications. Even a correct use
could follow from an internal word prediction rather than a reusable concept.

## Open question

Can a listener calibrated on unrelated objects reliably answer use questions
from written names, then transfer that ability to the frozen packets?
