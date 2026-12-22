# P-005: Reading the messages of agents that talk in vectors

| | |
|---|---|
| **Status** | In progress: [EXP-007](../experiments/EXP-007-hidden-card/README.md) tested two roles with shared weights. [EXP-008](../experiments/EXP-008-listener-calibration/README.md) calibrated the prompts. [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) removed the candidate list. [EXP-010](../experiments/EXP-010-derived-concepts/README.md) gave the sender only a description. [EXP-011](../experiments/EXP-011-packet-reuse/README.md) asked a different question of the same packets. [EXP-012](../experiments/EXP-012-use-calibration/README.md) validated the use question on unrelated names before replay. Independent observers are still needed |
| **Difficulty** | Medium–hard |
| **Compute** | CPU |
| **Builds on** | [P-003](P-003-belief-matching-benchmark.md), [F-007](../findings/F-007-injection-reveals-hidden-content.md) |

## Why it matters

Multi-agent systems are starting to communicate in vectors instead of words, because it is
faster and carries more information. If humans, or other agents, cannot read those
messages, agent collaboration becomes unauditable. This is the core worry of the
chain-of-thought monitorability position paper, applied to communication.

## What we know

- *Cited.* Latent channels help task performance:
  - [CIPHER](https://arxiv.org/abs/2310.06272) sends the probability-weighted average of
    token embeddings;
  - [Ramesh & Li](https://arxiv.org/abs/2501.14082) report up to 27% better results with
    under a quarter of the compute;
  - [LatentMAS](https://arxiv.org/abs/2511.20639) and
    [Interlat](https://arxiv.org/abs/2511.09149) go further.
- *Cited.* [Korbak et al. (2025)](https://arxiv.org/abs/2507.11473) warn that latent
  reasoning "might not need to verbalize any of their thoughts".
- *Measured.* In SmolLM2, static readouts miss content that behaviour reveals
  ([F-007](../findings/F-007-injection-reveals-hidden-content.md)).
- *Measured.* A same-checkpoint receiver named the object from a pre-answer state
  on 11/48 Qwen trials and 0/48 SmolLM2 trials. No control recovered a label
  ([F-019](../findings/F-019-derived-concepts.md)).
- *Measured.* Qwen did not switch to the intended use on any of the seven
  primary trials where that same packet had yielded the correct name. The
  written-name control scored only 2/12 ([F-020](../findings/F-020-packet-reuse.md)).
- *Measured.* After written calibration, Qwen answered `navigation` for the name
  and the original compass clue but `radio` for the unchanged packet. It gave
  no accepted use first on the eight primary trials with accepted written-name
  answers ([F-021](../findings/F-021-use-calibration.md)).
- *Measured.* [EXP-013](../experiments/EXP-013-injection-control/README.md)
  used the same receiver with new packets from written names. At the receiver's
  final colon, the name states yielded 0/8 accepted uses and the states at the
  source's own answer colon yielded 4/8 ([F-022](../findings/F-022-injection-control.md)).

## Suggested approach

1. Build two agents on SmolLM2-135M or Qwen2.5-0.5B that cooperate on a small task, for
   example one describes a hidden item and the other guesses it.
2. Run three channels:
   - plain text;
   - CIPHER-style expected embeddings;
   - raw residual vectors at one layer.
3. Log every message as a `neuralese-packet/1` with a trace ID.
4. Transcribe the logged packets with the lab's readouts.
5. Ask an independent observer (a human panel or a third agent) to recover the content.

## Success criteria

- Task success for each channel over at least 100 episodes.
- Observer recovery accuracy for each channel and readout, compared with chance.
- A clear statement of which latent messages stay readable and which do not.

## Getting started

- `neuralese.lab.communicate.inject` and `encode` cover writing and reading vectors.
- `neuralese.lab.packet` provides the wire format with model provenance.
