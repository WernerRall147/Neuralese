# P-003: A belief-matching translation benchmark

| | |
|---|---|
| **Status** | In progress: [EXP-007](../experiments/EXP-007-hidden-card/README.md) tested three readers in 220 scenes. [EXP-008](../experiments/EXP-008-listener-calibration/README.md) calibrated two closed-choice listeners. [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) measured full-vocabulary KL and unrestricted token recovery. Next: grounded multi-token messages |
| **Difficulty** | Research |
| **Compute** | CPU |
| **Builds on** | [Andreas et al. (2017)](https://aclanthology.org/P17-1022/), [F-007](../findings/F-007-injection-reveals-hidden-content.md) |

## Why it matters

"Translating neuralese" has a precise meaning in the paper that named it. A vector message
and an English sentence mean the same thing if they induce the same *beliefs* in a
listener. None of our current readouts (nearest token, logit lens, verbalization) are
evaluated that way. Without a benchmark, "translation" is a matter of taste.

## What we know

- *Cited.* [Andreas, Dragan & Klein](https://aclanthology.org/P17-1022/) define
  translation quality as the expected KL divergence between the listener beliefs induced
  by the two messages, and choose the English candidate that minimizes it. The criterion
  needs a grounded world and a model of the listener.
- *Cited.* Latent communication between LLM agents is real and useful:
  [CIPHER](https://arxiv.org/abs/2310.06272),
  [activation communication](https://arxiv.org/abs/2501.14082),
  [Cache-to-Cache](https://arxiv.org/abs/2510.03215) and
  [LatentMAS](https://arxiv.org/abs/2511.20639).
- *Measured.* Behaviour reveals content that static readouts miss
  ([F-007](../findings/F-007-injection-reveals-hidden-content.md)), which is a hint that
  belief-based evaluation is necessary.

## Suggested approach

1. **The game.** Build a small grounded referential game, for example scenes of three
   objects with colours and shapes. A speaker model sees the target and emits a message,
   either a residual vector at a fixed layer or English text. A listener model, given the
   message and the scene, produces a distribution over objects (its belief).
2. **Candidates.** Generate candidate English messages, with templates or from the speaker
   itself.
3. **Scoring.** Score each translator (nearest-token, logit lens, verbalization, or
   injection followed by verbalization) by the KL between the beliefs its English output
   induces and those induced by the original vector.
4. **Data.** Publish the dataset, the evaluation script and baseline numbers.

## Success criteria

- A deterministic benchmark with at least 200 scenes and a fixed listener model.
- Baseline scores for at least three translators, plus an oracle (the speaker's own English
  message).
- A documented answer to whether any training-free translator beats a random English
  candidate.

## Getting started

- `neuralese.lab.communicate.inject` patches a vector into a template and generates. The
  listener's belief can come from the next-token log-probabilities over object names.
- Keep everything small enough to run on SmolLM2-135M and Qwen2.5-0.5B on a CPU.
