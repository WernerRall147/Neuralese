# F-011: The neuralese atlas: the SmolLM2-135M patterns recur in four models from two families

| | |
|---|---|
| **Evidence level** | 1 · measured on four models. Eligible for level 3 once independently replicated |
| **Models** | SmolLM2-135M-Instruct @ `12fd25f7`, SmolLM2-360M-Instruct @ `a10cc151` (llama); Qwen2.5-0.5B-Instruct @ `7ae55760` (qwen2); Qwen3-0.6B @ `c1899de2` (qwen3) |
| **Experiment** | [EXP-004](../experiments/EXP-004-atlas/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* The EXP-001 protocol, run unchanged on four models from two families, finds
the same shape of neuralese at the same relative depths (layer ÷ number of layers):

1. **Projection fails at once.** The nearest input embedding names 100% of words at
   layer 0. From layer 1 on it names at most 4% in three models, and at most 34% in
   Qwen3-0.6B.
2. **The model names its own tokens for longer.** Its verbalization names at least half of
   the words through 0.30–0.50 of the depth.
3. **An illegible band follows.** From 0.56–0.67 of the depth, verbalization names under
   10% of words while the logit lens still agrees with the final layer on under half of
   the positions.
4. **The logit lens reads late.** It reaches 50% agreement with the final layer on the
   profile sentence only at 0.79–0.88 of the depth.
5. **A position-0 sink forms abruptly.** In one layer its norm jumps from at most 1.7× to
   80–536× the mean of the other positions; Qwen2.5's doubles once more in the next layer.
   From then on it stays within 4% until the last one to three layers, where it collapses.
   The ratio falls with depth only because the other positions grow.
6. **Analogies depend on excluding the inputs:** 8–9 of 10 with the inputs excluded,
   2–4 of 10 with them allowed.

## Evidence

From [`results.md`](../experiments/EXP-004-atlas/results.md). Depths are `layer (relative
depth)`.

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| Layers, d_model | 30, 576 | 32, 960 | 24, 896 | 28, 1024 |
| Logit lens ≥50% agreement (profile), from | 24 (0.80) | 27 (0.84) | 21 (0.88) | 22 (0.79) |
| Nearest embedding ≥50%, through | 0 | 0 | 0 | 0 |
| Verbalization ≥50%, through | 9 (0.30) | 15 (0.47) | 12 (0.50) | 12 (0.43) |
| Illegible band | 18–24 (0.60–0.80) | 18–30 (0.56–0.94) | 16–22 (0.67–0.92) | 16–24 (0.57–0.86) |
| Sink ≥10×, from | 12 (0.40) | 4 (0.12) | 3 (0.12) | 3 (0.11) |
| Peak sink ratio | 172× | 197× | 151× | 536× |
| Analogies: excluded / allowed / verbalized | 9 / 4 / 4 | 9 / 3 / 3 | 8 / 2 / 4 | 8 / 2 / 3 |

The six identity sentences, read by verbalization (first number) and by logit-lens
agreement with the final layer (second), at the nearest measured relative depth:

| relative depth | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---:|---|---|---|---|
| 0.0 | 81% / 0% | 94% / 0% | 100% / 0% | 98% / 0% |
| 0.2 | 65% / 5% | 87% / 3% | 85% / 0% | 81% / 3% |
| 0.4 | 44% / 19% | 79% / 2% | 79% / 0% | 57% / 5% |
| 0.6 | 6% / 19% | 10% / 2% | 17% / 0% | 2% / 15% |
| 0.8 | 0% / 31% | 0% / 21% | 0% / 22% | 0% / 41% |
| 1.0 | 0% / 100% | 0% / 100% | 0% / 100% | 0% / 100% |

## Interpretation

*Interpreted.* These four small models share a three-phase layout:

1. An early phase, in which the current token is still nameable by the model but already
   invisible to projection.
2. A late-middle illegible band, roughly 0.6 to 0.85 of the depth.
3. A final phase in which the output vocabulary takes over.

This matches the input, concept and output phases that Wendler et al. describe in
Llama-2. The band is a property of these models and our readouts, not a quirk of one
checkpoint. [EXP-005](../experiments/EXP-005-linear-readouts/README.md) asks whether it
is a limit of the readouts or of the representation.

Larger models in the atlas keep words nameable to a relatively later depth (0.43–0.50
against 0.30), but four models cannot establish a trend.

## Limitations

- All four models are under 1B parameters, and three are instruction-tuned. Two families
  share the Llama-style block design (RMSNorm, RoPE, gated MLP).
- The samples are small: one profile sentence, 52–53 word tokens, ten analogies.
- One contributor and one implementation, so this is generalization without replication.
- The thresholds (50%, 10%, 10×) are conventions. They were fixed before the three new
  models ran.

## Related work

*Cited.*

- Wendler et al., [Do Llamas Work in English?](https://aclanthology.org/2024.acl-long.820/)
  (ACL 2024): input-space, concept-space and output-space phases in the logit lens of
  Llama-2.
- Sun et al., [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762)
  (COLM 2024): in LLaMA2-7B and 13B, massive activations "emerge very rapidly from one
  layer of computation", stay largely constant through the middle layers and diminish in
  the last few. They sit on the starting token, and in some models on delimiters. The
  atlas shows the same profile at position 0 in all four models.

## Open questions

- Does the band move with scale? Run the protocol on 1–8B models (it needs more memory,
  not new code).
- Why does SmolLM2-135M form its sink at 0.40 of the depth when the others form theirs
  near 0.12?
- Do the patterns hold for a non-Llama-style family, such as GPT-2 or Pythia (LayerNorm,
  learned or rotary positions)? The engine would need a new block type.

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original, 2026-12-11 |
