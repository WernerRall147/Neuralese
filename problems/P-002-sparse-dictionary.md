# P-002: A sparse-autoencoder feature dictionary for SmolLM2-135M

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Hard |
| **Compute** | CPU for a small dictionary; a small GPU helps |
| **Builds on** | [F-003](../findings/F-003-projection-fails-after-layer-0.md), [F-005](../findings/F-005-self-verbalization-outlasts-projection.md) |

## Why it matters

Today the lab decodes vectors into *tokens*, but tokens are the wrong unit for most
layers ([F-003](../findings/F-003-projection-fails-after-layer-0.md)). Sparse autoencoders
decompose residual states into many sparse, often interpretable features. That would let
a packet decode to "features active: royal, female, title…" instead of noisy tokens.

## What we know

- *Cited.* [Cunningham et al. (ICLR 2024)](https://arxiv.org/abs/2309.08600),
  [Bricken et al. (2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html)
  and [Templeton et al. (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
  show that SAEs recover interpretable features, explained by superposition
  ([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html)).
- *Cited.* Public SAE suites ([Gemma Scope](https://arxiv.org/abs/2408.05147),
  [Gao et al.](https://arxiv.org/abs/2406.04093)) do not cover sub-1B models like
  SmolLM2-135M.

## Suggested approach

1. Collect layer-12 residual states (576 dimensions) for about a million tokens of open
   text, excluding position 0.
2. Train a TopK or ReLU SAE with 4,096–16,384 features.
3. Report reconstruction quality:
   - variance explained;
   - the increase in next-token loss when the SAE output is spliced back into the model.
4. Report sparsity (L0) and dead features.
5. Label the top features with max-activating examples. Validate at least ten labels by
   injecting the feature direction and measuring the behaviour change against a baseline.

## Success criteria

- At most 0.3 nats of next-token loss increase when splicing, with L0 ≤ 64.
- Ten feature labels validated by injection, with effect sizes and controls.
- A `neuralese-lab decode --features` prototype that lists active features per vector.

## Getting started

- The engine's `forward(..., patches=...)` supports replacing residual states, which is all
  the splicing evaluation needs.
- Host trained dictionaries outside the repository (for example the Hugging Face Hub) and
  commit the training script, data recipe and hashes.
