# P-006: Controlled concept-injection detection in small models

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [F-007](../findings/F-007-injection-reveals-hidden-content.md) |

## Why it matters

"Ask the model what it noticed" is the most tempting way to communicate in neuralese, and
the easiest to fool yourself with. Small open models are where anyone can test it
properly, with controls. Null results are expected, and valuable.

## What we know

- *Cited.* In [Lindsey (2025)](https://transformer-circuits.pub/2025/introspection/index.html),
  Claude Opus 4.1 named an injected concept on about 20% of trials at the best layer and
  strength, with no false positives in production models.
- *Cited.* [Introspection Fine-Tuning](https://arxiv.org/abs/2607.14111) reports that
  yes/no detection is confounded in small models, because steering biases answers toward
  "yes". With confound-free tasks, Llama-1B is at or below chance; models below 1B were not
  tested.
- *Cited.* [Pearson-Vogel et al.](https://arxiv.org/abs/2602.20031) find detection signals
  in the residual stream of a 32B model that denies the injection in its output.

## Suggested approach

1. Implement confound-free tasks:
   - **localization:** which of several sentences received the injection?
   - **strength comparison:** which of two injections was stronger?
2. Use contrastive concept vectors at several layers and strengths, with no-injection and
   random-vector controls.
3. Report detection rates, false-positive rates and confidence intervals for
   SmolLM2-135M/360M, Qwen2.5-0.5B and Qwen3-0.6B.
4. Check whether the logit lens shows detection signals that the output does not.

## Success criteria

- A preregistered protocol (committed before running) with at least 200 trials per
  condition.
- Detection and false-positive rates, with 95% confidence intervals, per model.

## Getting started

- `neuralese.lab.engine.Engine.forward` takes `patches={layer: {position: (vector, "add")}}`
  for additive injection.
- `neuralese.lab.lens.layer_transcript` reads every layer.
