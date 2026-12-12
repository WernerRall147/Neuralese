# P-007: What can hosted-API logprobs reveal about internal computation?

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [F-002](../findings/F-002-logit-lens-reads-late.md), [F-005](../findings/F-005-self-verbalization-outlasts-projection.md), [F-009](../findings/F-009-no-runtime-exposes-hidden-states.md) |

## Why it matters

For closed models, per-token log-probabilities (top 20 at most) are the only neuralese
anyone outside the developer can see ([F-009](../findings/F-009-no-runtime-exposes-hidden-states.md)).
We should know exactly what they can and cannot tell us. Open models let us calibrate
this, because there we can see both the output distribution and every layer.

## What we know

- *Measured.* The lab computes, from logprobs alone, an entropy lower bound, branch points
  and "superposition text" for each token.
- *Measured.* On SmolLM2, the final prediction forms late (layer 24 or later), and some
  positions converge much earlier than others (`convergence_layer` in
  `neuralese-lab lens`).
- *Cited.* [Wu et al.](https://arxiv.org/abs/2508.03440) find that models fed soft token
  mixtures mostly follow the top-1 token.

## Suggested approach

1. On open models, collect both views for many prompts:
   - probability transcripts: entropy, margin, rank of the chosen token;
   - layer transcripts: convergence layer, KL trajectory, verbalization success.
2. Measure how well output-only features predict internal ones, for example "did this
   token converge early or late?", and report effect sizes.
3. Repeat across model sizes. If the relationship is stable, it suggests what hosted
   logprobs might reveal about closed models. Label that as interpretation, not
   measurement.

## Success criteria

- Correlations or AUCs, with confidence intervals, between output-only features and
  internal measures, on at least 1,000 tokens and two models.
- A short, honest list of what probability transcripts can and cannot indicate.

## Getting started

- `neuralese-lab talk --lens --json` returns both transcripts for the same generation.
- `neuralese.lab.transcript.analyze` and `neuralese.lab.lens.layer_transcript` are the
  building blocks.
