# EXP-004: The neuralese atlas: EXP-001 on four models from two families

| | |
|---|---|
| **Question** | Which SmolLM2-135M findings (F-002 to F-007) hold in other model sizes and families, at the same relative depth? |
| **Models** | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) @ `12fd25f7` (llama, 30 layers) · [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) @ `a10cc151` (llama, 32 layers) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) @ `7ae55760` (qwen2, 24 layers) · [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) @ `c1899de2` (qwen3, 28 layers) |
| **Methods** | The EXP-001 protocol, unchanged except for a depth sweep at relative depth and machine-readable output; `compare.py` lines the models up by relative depth |
| **Supports** | [F-011](../../findings/F-011-atlas-patterns-generalize.md), and the "Across models" sections of F-002 to F-007 |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete. Comparison in [`results.md`](results.md); per-model tables in `results-<model>.md`; every measurement in `<model>.json` |

## Protocol

Each model runs [EXP-001's `run.py`](../EXP-001-smollm2-baseline/run.py) with the same
sentences, analogies, prompts and greedy decoding. Two things change:

- **Depth sweep.** The composition and injection sweep uses 10 evenly spaced layers,
  round(k × layers / 10) for k = 0 to 9, instead of layers 0, 4, …, 24. That puts every
  model's sweep at the same relative depths.
- **JSON.** `--json` writes every measurement. It adds one measurement that the markdown
  does not show: the logit lens's agreement with the final layer, and its KL divergence,
  on the six identity sentences.

[`compare.py`](compare.py) reads the JSON files and reports, at relative depth (layer ÷
number of layers):

- where the logit lens becomes readable;
- how long verbalization and the nearest embedding name the current word;
- the **illegible band**: layers where verbalization names under 10% of words *and* the
  logit lens agrees with the final layer on under 50% of positions;
- the position-0 sink: where its norm first reaches 10× the other positions, and its peak;
- the analogy scores;
- for each depth-sweep layer, whether the verbalization names the expected answer and
  whether the injected continuation is steered.

Steering is detected with fixed keyword lists, printed in `results.md`. A continuation is
steered if it mentions a keyword and the placeholder baseline does not.

**What was decided when.** The thresholds and keyword lists were written after seeing
SmolLM2-135M's EXP-001 output, and before the other three models ran. One rule was
amended after seeing Qwen2.5's output. Its continuations end in "…I visited the Colos",
because the 10-token limit cuts "Colosseum" short, so a final word of four or more letters
that begins a keyword now counts. The keyword lists were not changed.

## Run it

```sh
pip install -e ".[local]"
python experiments/EXP-004-atlas/run.py --jobs 2 --threads 4
python experiments/EXP-004-atlas/compare.py > experiments/EXP-004-atlas/results.md
```

`run.py` downloads about 3.2 GB of weights for the three new models (each pinned and
SHA-256 verified) and takes about 40 minutes with two models at a time on an 8-core laptop.
Per model: 430 s (SmolLM2-135M), 927 s (SmolLM2-360M), 1,099 s (Qwen2.5-0.5B) and
1,325 s (Qwen3-0.6B). `run.py smollm2-360m` runs a single model.

**Self-check.** The SmolLM2-135M run reproduces every EXP-001 table exactly, except the
depth sweep, whose layers changed. The run used 4 BLAS threads instead of 8, and only the
timestamp and thread count differ.

## Results

The full comparison is in [`results.md`](results.md). Relative depths in brackets.

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| Logit lens agrees with final on ≥50% (profile sentence), from | 24 (0.80) | 27 (0.84) | 21 (0.88) | 22 (0.79) |
| Nearest embedding names ≥50% of words, through | 0 | 0 | 0 | 0 |
| Verbalization names ≥50% of words, through | 9 (0.30) | 15 (0.47) | 12 (0.50) | 12 (0.43) |
| Illegible band | 0.60–0.80 | 0.56–0.94 | 0.67–0.92 | 0.57–0.86 |
| Position-0 sink from | 12 (0.40) | 4 (0.12) | 3 (0.12) | 3 (0.11) |
| Peak sink ratio | 172× | 197× | 151× | 536× |
| Analogies: inputs excluded / allowed / verbalized (of 10) | 9 / 4 / 4 | 9 / 3 / 3 | 8 / 2 / 4 | 8 / 2 / 3 |

*Measured.* What holds in all four models:

- **The logit lens reads late.** It agrees with the final layer on half the positions of
  the profile sentence only from 0.79–0.88 of the depth.
- **Projection fails early.** The nearest input embedding names the current word for 100%
  of words at layer 0 and at most 34% from layer 1 on (0–4% in three models).
- **The model names its own tokens for longer.** Verbalization names at least half of the
  words through 0.30–0.50 of the depth.
- **An illegible band exists in every model**, starting at 0.56–0.67 of the depth.
- **A position-0 sink forms abruptly.** In one layer its norm jumps from at most 1.7× to
  80–536× the other positions; Qwen2.5's doubles once more in the next layer. It then
  stays within 4% until the last one to three layers.
- **Excluding the inputs flatters analogies:** 8–9 of 10 with the inputs excluded, 2–4 of
  10 with them allowed.

What varies:

- The sink forms at 0.11–0.12 of the depth in three models but at 0.40 in SmolLM2-135M.
- Before the lens becomes readable, its KL divergence from the final layer is 19–29 bits
  in SmolLM2-135M but 4–22 bits in the larger models.
- **Steering outlasts verbalization in three models.** `king − man + woman` still steers
  continuations toward female words at layers where the model no longer verbalizes it as
  "queen":

  | | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
  |---|---|---|---|---|
  | deepest "queen" verbalization | 0.60 | 0.50 | 0.29 | 0.21 |
  | deepest steering | 0.80 | 0.69 | 0.79 | 0.29 |
  | depths steered (of 10) | 9 | 8 | 7 | 2 |

  In Qwen3-0.6B, steering is sparse.
- `Paris − France + Italy` is never verbalized as "Rome" in any model. Yet it steers
  toward Rome (the Vatican, the Colosseum, "the city of Rome") at some depth in all four:
  4, 4, 4 and 1 of 10 depths.

## Caveats

- Small samples: one profile sentence (19–20 tokens), 52–53 word tokens in six sentences,
  ten analogies, two depth-sweep expressions and one template each.
- Thresholds (50%, 10%, 10×) are conventions, chosen before the three new models ran.
- The keyword lists miss some steering, so the counts are lower bounds:
  - SmolLM2-360M's "the Uffizi Gallery" (Florence) at layers 0–6;
  - Qwen2.5's "Col…" at layer 0 (too short to count);
  - "a white dress" (Qwen2.5) and "a blue dress" (Qwen3) at layer 0: the list has no
    "dress". Qwen3's "a red dress" at layer 8 counts only because "She was a woman" follows.
- Tokenizers differ. Each model reads its own word tokens (52 or 53). The analogies compare
  the expected word with the first letters-only word of the top-1 token. A target that
  splits into several tokens can only match if its first token spells the whole word, so
  it counts as a miss.
- Same contributor and same implementation for all four models. Under the
  [evidence standard](../../docs/evidence-standard.md), this generalizes the findings but
  does not replicate them, so they stay at level 1 until someone reruns them.

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | AMD Ryzen AI 7 PRO 350, Windows | Python 3.11.9, numpy 2.4.6 | Original run, 2026-12-11 |

Add your row with a pull request or a **Replication** issue.
