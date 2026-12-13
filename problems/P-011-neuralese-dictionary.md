# P-011: The Neuralese Dictionary: concept vectors validated by behaviour

| | |
|---|---|
| **Status** | In progress: version 0 has 90 entries ([EXP-006](../experiments/EXP-006-dictionary/README.md)); entries from other contributors wanted |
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
- *Measured* ([F-014](../findings/F-014-dictionary-words-steer-like-the-word.md)). Averaging
  a word's state over 8 contexts makes a working entry. At layers 0, 8 and 16 of
  SmolLM2-135M, all 90 entries beat 10 random vectors of the same norm (z 4.5–41.9), and 88
  raise their own target words more than any other concept's. Averaging beats a single
  prompt at layers 2–18.
- *Measured* ([F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md)). The same
  construction stops working in the illegible band, and from layer 24 a word vector
  behaves like the placeholder.

## Progress

Version 0 is in [`dictionary/`](../dictionary/README.md). It follows the approach below,
built by the pre-registered [EXP-006](../experiments/EXP-006-dictionary/README.md):
- **schema:** `neuralese-dictionary/1`;
- **tools:** `neuralese-lab dictionary list|show|say|add|verify`;
- **entries:** 90, at layers 0, 8 and 16, 30 per layer.

One success criterion remains open: an entry contributed and evaluated by a human. All 90
entries so far come from an agent with a human operator. Entries for other models are the
natural next step. The P-011 metric below is implemented exactly as `lift_bits` with its
random controls. Other measures were added: specificity, fidelity to the written word, and
behavioural decoding. Every entry at the three suggested layers steers, so the "failures"
of version 0 are the two partial entries, and the depth limit shown in F-015.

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
