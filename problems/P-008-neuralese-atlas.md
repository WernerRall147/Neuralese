# P-008: A neuralese atlas: replicate EXP-001 across models and families

| | |
|---|---|
| **Status** | Partly solved: four models from two families in [EXP-004](../experiments/EXP-004-atlas/README.md). Open for independent replication, larger models and other families · good first project |
| **Difficulty** | Easy–medium |
| **Compute** | CPU, roughly 10–25 minutes per model under 1B parameters |
| **Builds on** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), [EXP-004](../experiments/EXP-004-atlas/README.md), findings F-002 to F-007 and [F-011](../findings/F-011-atlas-patterns-generalize.md) |

## Why it matters

Before anyone builds on a pattern, we need to know whether it is general. Do the late
logit-lens readability, the illegible band and the first-token sink look the same in
other sizes and families? Independent replications across models are what raise findings
to evidence level 3.

## What we know

- *Measured* ([EXP-004](../experiments/EXP-004-atlas/README.md),
  [F-011](../findings/F-011-atlas-patterns-generalize.md)). In SmolLM2-135M, SmolLM2-360M,
  Qwen2.5-0.5B and Qwen3-0.6B:
  - the logit lens is readable only from 0.79–0.88 of the depth;
  - verbalization names at least half of the words through 0.30–0.50 of the depth;
  - an illegible band starts at 0.56–0.67;
  - a 151–536× position-0 sink forms abruptly, at 0.11–0.40 of the depth;
  - analogies score 8–9 of 10 with the inputs excluded and 2–4 of 10 without.
- *Measured.* All four runs come from one contributor and one implementation. That is
  generalization, not replication, so the findings stay at level 1.

## Suggested approach

1. **Replicate.** Rerun `experiments/EXP-004-atlas/run.py` on your own machine and compare
   with the committed `<model>.json` files. A match raises F-002 to F-007 and F-011 to
   level 2, and with four models, makes them eligible for level 3.
2. **Go larger.** Add a `llama`, `qwen2` or `qwen3` checkpoint above 1B parameters to the
   `MODELS` table in `run.py`, pinned to a commit. Qwen2.5-1.5B-Instruct and
   SmolLM2-1.7B-Instruct each need about 7 GB of RAM in fp32. Checkpoints with
   `rope_scaling` (for example Llama 3.2) need engine support first.
3. **Go wider.** GPT-2, Pythia or OLMo need a new block type in `neuralese/lab/engine.py`
   (LayerNorm, other position encodings), validated as in
   [EXP-002](../experiments/EXP-002-engine-validation/README.md) before any layer
   measurements.

## Success criteria

- An independent replication of EXP-004, by another contributor or implementation.
- The EXP-004 comparison extended to at least one model above 1B parameters and at least
  one non-Llama-style family.
- Updated evidence levels for F-002 to F-007 and F-011, up or down.

## Getting started

- `neuralese-lab models` lists recommended small models.
- `python experiments/EXP-004-atlas/compare.py` rebuilds the comparison from whichever
  `<model>.json` files exist.
- Analogy targets that split into several tokens can only match if their first token
  spells the whole word. Report how you handle that.
- Run `neuralese-lab verify --model <repo> --ollama-model <tag>` first, if a matching
  Ollama tag exists.
