# P-004: Translating packets between models

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [Neuralese packets](../docs/toolkit.md#communicating-in-neuralese), [F-005](../findings/F-005-self-verbalization-outlasts-projection.md) |

## Why it matters

A neuralese packet is only meaningful to the exact weights that wrote it, and the lab
refuses mismatched fingerprints. Agents built on different models will need a way to
translate. A good map between two residual spaces is also evidence about how much
structure the spaces share.

## What we know

- *Cited.* [Ramesh & Li (ICML 2025)](https://arxiv.org/abs/2501.14082) exchange
  activations between same-family models.
- *Cited.* [Cache-to-Cache](https://arxiv.org/abs/2510.03215) learns a projector for
  each model pair.
- *Cited.* [LatentMAS](https://arxiv.org/abs/2511.20639) maps hidden states back to input
  space with W_a ≈ W_out⁺ W_in.

## Suggested approach

1. Start with SmolLM2-135M → SmolLM2-360M. They share a tokenizer, so residual states
   align token by token.
2. Collect paired states at chosen layers over a few thousand sentences, and fit
   least-squares linear maps.
3. Translate EXP-001's packets and read them in the receiver with self-verbalization and
   injection.
4. Compare against baselines: an untranslated vector after zero-padding or truncation,
   random maps, and the W_a-style analytic map.
5. Then try a pair with different tokenizers, such as SmolLM2 → Qwen2.5-0.5B, aligning on
   word boundaries.

## Success criteria

- Receiver verbalization accuracy for translated layer-4 packets of at least 50% on
  EXP-001's 52 tokens, against single digits for the baselines.
- Injection of translated composed vectors reproduces the sender-side behaviour change,
  judged with a quantitative metric.

## Getting started

- `neuralese-lab encode` and `decode --allow-mismatch` already handle packets.
- The models are listed by `neuralese-lab models`.
