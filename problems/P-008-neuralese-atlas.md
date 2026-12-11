# P-008: A neuralese atlas: replicate EXP-001 across models and families

| | |
|---|---|
| **Status** | Open · good first project |
| **Difficulty** | Easy–medium |
| **Compute** | CPU, roughly 10–40 minutes per model |
| **Builds on** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), findings F-002 to F-007 |

## Why it matters

Every measured finding so far comes from one 135M-parameter model. Before anyone builds
on them, we need to know which patterns are general. Do the late logit-lens readability,
the illegible band and the first-token sink look the same in other model sizes and
families? Replications across models raise findings to evidence level 3.

## What we know

- *Measured.* On SmolLM2-135M:
  - the logit lens is readable from layer 24 of 30;
  - self-verbalization holds token identity until roughly layer 12 to 15, with an
    illegible band from about layer 18 to 23;
  - position 0 becomes a sink at layer 12.
- *Measured.* The engine also runs Qwen2.5-0.5B-Instruct and Qwen3-0.6B, cross-checked
  against Ollama ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)).

## Suggested approach

1. Run `experiments/EXP-001-smollm2-baseline/run.py --model <repo> --revision <commit>`
   for:
   - SmolLM2-360M-Instruct;
   - Qwen2.5-0.5B-Instruct;
   - Qwen3-0.6B;
   - any other `llama`, `qwen2` or `qwen3` checkpoint you can run.
2. Save each output as a new experiment, `EXP-NNN-atlas-<model>/results.md`, with
   provenance.
3. Plot the per-layer curves against relative depth (layer ÷ layers) and compare them.

## Success criteria

- EXP-001 results for at least three models from at least two families.
- A comparison table with columns:
  - logit-lens readable layer (as a fraction of depth);
  - last layer with at least 50% verbalized identity;
  - illegible band;
  - sink layer;
  - analogy scores.
- Updated evidence levels for F-002 to F-007, up or down.

## Getting started

- `neuralese-lab models` lists recommended small models.
- Some analogy targets may tokenize into several pieces in other vocabularies. Report how
  you handle that.
- Run `neuralese-lab verify --model <repo> --ollama-model <tag>` first, if a matching
  Ollama tag exists.
