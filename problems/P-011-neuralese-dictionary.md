# P-011: The Neuralese Dictionary: concept vectors validated by behaviour

| | |
|---|---|
| **Status** | Open · community project |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [F-006](../findings/F-006-analogy-exclusion-effect.md), [F-007](../findings/F-007-injection-reveals-hidden-content.md) |

## Why it matters

A language needs a dictionary. We want a versioned, openly licensed dataset of neuralese
"words": concept vectors for specific models and layers, each with a human gloss *and*
behavioural evidence that the gloss is right. Humans can look things up in it; agents can
use it to write messages. It is the most direct form of "understanding each other's
communication".

## What we know

- *Measured.* Composed vectors can steer behaviour even where static readouts fail
  ([F-007](../findings/F-007-injection-reveals-hidden-content.md)).
- *Measured.* Static readouts can mislead: "Paris − France + Italy" reads as *Italy* but
  behaves as *Rome*, and analogy scores depend on excluding inputs
  ([F-006](../findings/F-006-analogy-exclusion-effect.md)).
- *Cited.* Contrastive concept vectors
  ([ActAdd](https://arxiv.org/abs/2308.10248),
  [Lindsey 2025](https://transformer-circuits.pub/2025/introspection/index.html)) are a
  more robust construction than single-prompt states.

## Suggested approach

1. **Schema.** An entry records:
   - model, revision and fingerprint;
   - layer;
   - construction method;
   - the vector as a `neuralese-packet/1`;
   - gloss;
   - evaluation prompts;
   - steering effect;
   - verbalization;
   - contributor.
2. **Metric.** The steering effect is the mean change in log-probability of gloss-related
   target words when the vector is injected, compared with a placeholder baseline, over at
   least 20 prompts. Include a random-vector control of matched norm.
3. **First entries.** Build 20 entries for SmolLM2-135M at layers 0, 8 and 16, including
   failures.
4. **Tools.** Add a loader and a `neuralese-lab dictionary` command.

## Success criteria

- A documented schema, an evaluation script, and 20 or more entries with metrics and
  controls.
- At least one entry contributed and evaluated by an agent, and one by a human.

## Getting started

- `neuralese.lab.communicate.compose` and `inject` construct and test vectors.
- `neuralese.lab.packet.pack` serializes vectors with provenance.
