# F-019: Clue-only packets recovered the word on 11 of 48 Qwen trials and no SmolLM2 trials

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Models** | Qwen2.5-0.5B-Instruct at `7ae55760` and SmolLM2-135M-Instruct at `12fd25f7`. [Full revisions and weight fingerprints](../experiments/EXP-010-derived-concepts/protocol.json) |
| **Experiment** | [EXP-010](../experiments/EXP-010-derived-concepts/README.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-18 |

## Claim

*Measured.* Neither prompt contained any answer word. A sender read a description
and sent one float16 residual from the final colon of `Answer:` before generating
anything. A fresh receiver with the same weights saw `Description: unknown` and
replaced its own final colon state with the packet. Its first complete word
matched the key on 11/48 Qwen trials at layer 16 of 24 and 0/48 SmolLM2 trials
at layer 20 of 30. **The joint prediction failed.** Only Qwen beat every control
and recovered a label from both of its clues.

## Evidence

*Measured.* Primary rows from the [generated report](../experiments/EXP-010-derived-concepts/results.md).
Strict counts first-word matches. Both counts concepts named for both clues.
Article permits one leading article. Shared hits count matches among directly
solved clues. Direct generation used the full clue in a separate call after
all packet responses. It was never input to the receiver.

Qwen2.5-0.5B:

| Depth | Layer | Channel | Strict | Both | Article | Shared hits |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| primary | 16 | direct | 31/48 | 13/24 | 31/48 | 31/31 |
| primary | 16 | real | 11/48 | 4/24 | 11/48 | 10/31 |
| primary | 16 | blank | 0/48 | 0/24 | 0/48 | 0/31 |
| primary | 16 | random | 0/48 | 0/24 | 0/48 | 0/31 |
| primary | 16 | swapped | 0/48 | 0/24 | 0/48 | 0/31 |

SmolLM2-135M:

| Depth | Layer | Channel | Strict | Both | Article | Shared hits |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| primary | 20 | direct | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | real | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | blank | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | random | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | swapped | 0/48 | 0/24 | 0/48 | n/a |

*Measured.* For the original clue `a yellow fruit that grows in bunches`,
Qwen's primary packet produced `Pinecone`, its direct answer was `apple`,
and its blank answer was `Unknown`. The second banana clue also produced
`Pinecone` and `apple`. SmolLM2 stopped immediately on the first clue both
directly and with the real packet. Across all clues its first token was a
stop on 45/48 direct and 47/48 primary real runs. Neither condition yielded
a first-line word. [Raw continuations and packets](../experiments/EXP-010-derived-concepts/results.json).

*Measured.* Qwen named `compass`, `microscope`, `pillow` and `telescope` from
both clues, and `bicycle`, `umbrella` and `volcano` from one apiece. Its one
packet hit outside the 31 direct successes was the second `volcano` clue:
the direct first word was `vent`. At the diagnostic layers Qwen recovered
0/48 at block 8 and 13/48 at block 20, with only 3/24 pairs at block 20.
Neither layer changes the precommitted decision.

## Interpretation and limits

*Interpreted.* Unlike [F-018](F-018-open-reconstruction.md), the sender could
not copy a supplied label. On Qwen, changing which clue supplied the state
changed which words the receiver recovered. That is evidence of clue-specific
information in this task. It does not distinguish an abstract concept from an
already forming next-word prediction. The models never exchanged packets with
each other. SmolLM2's direct-clue failure means its zero cannot isolate a
failure of transfer.

*Interpreted.* These are two fixed wordings for each of 24 English labels, not
48 independent concepts. Strict scoring rejects synonyms and later lines.
The controls are deterministic comparisons, not a significance test. This run
does not establish translation across models or independent replication.

## Open question

Can a receiver use the same packet to answer a different question about the
object, such as what it is used for, without being asked to name it?
