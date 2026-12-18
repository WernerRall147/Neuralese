# F-021: Qwen passed 10/10 written validation cases but gave the exact use first on 0/12 packets

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Models** | Qwen2.5-0.5B-Instruct at `7ae55760` and SmolLM2-135M-Instruct at `12fd25f7`. [Full revisions and fingerprints](../experiments/EXP-010-derived-concepts/protocol.json) |
| **Experiment** | [EXP-012](../experiments/EXP-012-use-calibration/README.md), following [F-020](F-020-packet-reuse.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-18 |

## Claim

*Measured.* The selected Qwen prompt produced an accepted use on all ten
held-out written names. It also gave an accepted use on six of the eight
distinct study names. Among the 12 primary clue trials, eight had an accepted
written-name answer. On **those same eight trials**, the unchanged packets
gave an accepted use first on **0/8**. The two exact written-name successes
in that set became 0/2 exact packet successes. SmolLM2 did not qualify for replay.

## Compass

*Measured.* The sender originally saw `an instrument with a magnetic needle
that points north`. Its layer-16 final-colon packet had elicited `compass` in
[EXP-010](../experiments/EXP-010-derived-concepts/README.md) and `telescope`
in [EXP-011](../experiments/EXP-011-packet-reuse/README.md). We replayed the
same float16 bytes at the final colon of Qwen's frozen activity prompt with
`Item: unknown. Used for:`. The first word was `radio`, not `navigation`.
The new receiver produced `navigation` for the written name, the previous
first word alone and the full clue. The first two text inputs were identical,
not independent successes. The second clue already said `navigation` and was
excluded from the primary set. Its packet produced `broom`.

## Evidence

*Measured.* We selected among six fixed prompts per checkpoint using only ten
unrelated written names. Only the winning prompt saw a second set of ten.
Neither set overlapped the demonstrations or the test objects. A leading use
or preregistered phrase counted for the 8/10 written gates. Strict required
the canonical word first. The following winning rows are from the [report](../experiments/EXP-012-use-calibration/results.md),
in SmolLM2 then Qwen order. [Every written response](../experiments/EXP-012-use-calibration/calibration.json)
was committed before packet inference.

| Prompt | Selection | Strict | Validation | Strict |
| --- | ---: | ---: | ---: | ---: |
| pairs | 8/10 | 5/10 | 7/10 | 7/10 |
| activity | 10/10 | 7/10 | 10/10 | 7/10 |

*Measured.* SmolLM2 missed `fork`, `refrigerator` and `clock` in validation.
It has no packet score. Qwen's noncanonical validation answers included
`making calls`, `storing food` and `telling time`. Qwen's eight distinct
written study names scored 3/8 strict and 6/8 accepted. The following primary
comparison instead counts **clue trials**, including repeated names. It excludes
the four clues containing their exact use key. Both columns count exact uses first.

| Channel | EXP-011 | Frozen receiver |
| --- | ---: | ---: |
| real | 0/12 | 0/12 |
| blank | 0/12 | 0/12 |
| random | 0/12 | 0/12 |
| swapped | 0/12 | 0/12 |
| word | 2/12 | 2/12 |
| label | 2/12 | 2/12 |
| clue | 1/12 | 3/12 |

*Measured.* Word uses the old first word, label uses the correct object name
and clue uses the full description. For real packets, the two primary phrase
mentions were both thermometer trials. They started with `thermometer` and
only later said `measuring temperature`. None of the seven primary packets
that previously elicited the correct name switched to the exact use. Patching
the earlier placeholder yielded 0/16 strict hits across all clues.

*Measured, diagnostic only.* The use token ranked first among eight fixed keys
on 7/12 primary packets, versus 5/12 in EXP-011 and 2/12 for each new negative
control. The ranking was computed after generation; it was not a choice the
receiver made. [Raw continuations, ranks, controls and wire hashes](../experiments/EXP-012-use-calibration/results.json).

## Interpretation and limits

*Interpreted.* The compass contrast rules out a simple explanation that this
receiver could not answer the written question. It does not tell us whether
the state lacks information about use or the intervention prevents the receiver
from applying the question. A name in the prompt and a replaced residual are
different inputs. Calibration helped on unrelated names, but strict performance
on the study's written-name trials stayed at 2/12. The finite key list can reject
reasonable answers such as `sheltering from rain`. The prior trials were known,
clues repeat objects, and only one checkpoint qualified. Neither a higher
restricted rank nor a later phrase establishes reusable conceptual transfer.

## Open question

Can a matched positive control, a state from the written object at the same
layer and receiver location, elicit the intended use through this intervention?
