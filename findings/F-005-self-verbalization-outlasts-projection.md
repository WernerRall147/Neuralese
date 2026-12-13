# F-005: The model can name tokens from its own residual stream long after projection fails, then loses them

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), section "Token identity across depth"; across models: [EXP-004](../experiments/EXP-004-atlas/README.md); linear probes: [EXP-005](../experiments/EXP-005-linear-readouts/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10, reproduced 2026-12-11 |

## Claim

*Measured.* For each of 52 word tokens, the residual vector is patched into a few-shot
"repeat the token" prompt (`cat -> cat`, `1135 -> 1135`, `hello -> hello`, `x ->`) at its
own layer. The model then names the original word for:

- 73% of tokens at layer 4;
- 44% at layer 12;
- 6% at layer 18;
- none from layer 21.

Nearest-embedding decoding succeeds for 0–4% from layer 1. The logit lens predicts the
actual next token for at most 8% of positions until layer 21, and 29% at layer 30.

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md):

| layer | nearest embedding | verbalized by the model | logit lens = actual next token |
|---:|---:|---:|---:|
| 0 | 100% | 81% | 0% |
| 1 | 0% | 81% | 0% |
| 2 | 4% | 75% | 2% |
| 4 | 0% | 73% | 2% |
| 6 | 0% | 65% | 2% |
| 9 | 0% | 63% | 2% |
| 12 | 0% | 44% | 6% |
| 15 | 0% | 27% | 4% |
| 18 | 0% | 6% | 4% |
| 21 | 0% | 0% | 8% |
| 24 | 0% | 0% | 17% |
| 27 | 0% | 0% | 17% |
| 30 | 0% | 0% | 29% |

The 29% at layer 30 is the model's own top-1 next-token accuracy on these sentences: the
ceiling for that column.

## Across models

*Measured* in [EXP-004](../experiments/EXP-004-atlas/README.md) with the same sentences
and prompt. Relative depth in brackets.

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| Word tokens | 52 | 52 | 53 | 53 |
| Verbalized at layer 0 | 81% | 94% | 100% | 98% |
| Verbalized ≥50%, through | 9 (0.30) | 15 (0.47) | 12 (0.50) | 12 (0.43) |
| Illegible band (verbalized <10%, lens agreement <50%) | 18–24 (0.60–0.80) | 18–30 (0.56–0.94) | 16–22 (0.67–0.92) | 16–24 (0.57–0.86) |
| Nearest embedding, best layer after 0 | 4% | 2% | 0% | 34% |

Every model reads its own tokens long after projection fails, and every model has an
illegible band starting at 0.56–0.67 of its depth.

## Interpretation

*Interpreted.* The model reads its own neuralese far better than projection does. Token
identity stays recoverable by the model's own computation through the first third of the
network, then fades as the stream turns toward predicting what comes next.

Between roughly layers 18 and 23, neither readout recovers much. In that **illegible
band**, the stream no longer says what was read and does not yet say what will be written.
It is where training-free tools see least, and where better translators are most needed.

The verbalizations are *self-reported* behaviour. A correct answer shows the information is
present and usable by the model. It does not show how the model represents it.

## Limitations

- 52 word tokens in six short sentences. Exact-word matching ignores near misses such as
  plurals or capitalisation.
- One verbalization prompt. Patchscopes shows that the target prompt matters, so a better
  prompt might extend the curve.
- At layer 0 the vector is just the input embedding, so 81% is the prompt's own ceiling.

## Related work

*Cited.*

- Ghandeharioun et al., [Patchscopes](https://arxiv.org/abs/2401.06102) (ICML 2024): a
  few-shot token-identity target prompt beats vocabulary projection from layer 10 upward
  on larger models.
- Chen et al., [SelfIE](https://arxiv.org/abs/2403.10949) (ICML 2024): models interpret
  their own embeddings by replacing a placeholder.
- Li et al., [Do Activation Verbalization Methods Convey Privileged Information?](https://arxiv.org/abs/2509.13316):
  verbalizers can reflect their own knowledge rather than the target's internals.

## Open questions

- Can other target prompts, multi-layer patching or a larger "reader" model shrink the
  illegible band? See [P-009](../problems/P-009-verbalization-prompts.md).
- Is the band empty, or only unreadable by training-free tools? See
  [F-013](F-013-identity-linearly-decodable-in-illegible-band.md).
- Where is the band in models above 1B parameters? See
  [P-008](../problems/P-008-neuralese-atlas.md).

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original; identical rerun 2026-12-11 |
