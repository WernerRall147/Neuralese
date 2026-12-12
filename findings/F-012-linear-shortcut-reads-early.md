# F-012: A linear shortcut reads the forming prediction far more faithfully than the logit lens

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-005](../experiments/EXP-005-linear-readouts/README.md), section "Reading the next-token prediction" |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* For each layer, one affine map from the residual state to the final residual
state was fitted in closed form (ridge regression) on 30,226 positions from the first 80%
of *Alice's Adventures in Wonderland*. It was then read through the model's own final norm
and unembedding. On 7,620 held-out positions from the book's last chapters:

- **KL divergence.** Through layers 1–23, the shortcut stays 1.2–3.7 bits from the final
  distribution, against 18.6–25.8 bits for the logit lens.
- **Agreement.** The shortcut's top-1 matches the final layer's on at least half of the
  positions from **layer 22**. The logit lens gets there only at layer 28.
- **Shape.** At layer 0 the shortcut already agrees on 28%, which is what the current token
  alone predicts. Agreement rises slowly to 41% at layer 18, then quickly: 54% at layer 23
  and 80% at layer 29.
- **Out of domain.** On 7,620 positions of *The Adventures of Sherlock Holmes*, the same
  maps reach 50% agreement at layer 23 (logit lens: layer 28), within 1.5–4.6 bits through
  layer 23.

## Evidence

From [`results.md`](../experiments/EXP-005-linear-readouts/results.md), held-out Alice:

| layer | logit lens agrees | shortcut agrees | logit lens KL (bits) | shortcut KL (bits) | shortcut next-token accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 3% | 28% | 153.76 | 3.96 | 19% |
| 6 | 5% | 35% | 21.23 | 3.02 | 22% |
| 12 | 12% | 38% | 24.86 | 2.57 | 24% |
| 18 | 14% | 41% | 25.53 | 2.11 | 25% |
| 22 | 24% | 51% | 20.67 | 1.39 | 28% |
| 24 | 31% | 58% | 14.84 | 0.96 | 31% |
| 28 | 50% | 76% | 5.02 | 0.35 | 36% |
| 30 | 100% | 100% | 0.00 | 0.00 | 38% |

The model's own next-token accuracy on this text is 38%.

## Interpretation

*Interpreted.* Much of the logit lens's blindness ([F-002](F-002-logit-lens-reads-late.md))
is a basis problem, not an absence of information. A linear change of basis brings the
distribution within a few bits at every layer. But the *decision* still forms late. Linear
maps add only 13 points of agreement over the current token alone by layer 18, and the
remaining 59 points appear in the last third of the network, starting in the illegible
band ([F-005](F-005-self-verbalization-outlasts-projection.md)). So the band is where the
prediction is being assembled. The same layers still carry the current token
([F-013](F-013-identity-linearly-decodable-in-illegible-band.md)).

Against the success criteria of [P-001](../problems/P-001-tuned-lenses.md), the KL
criterion (under 5 bits at layers 1–23) is met. The agreement criterion (50% by layer 12)
is not: the shortcut reaches 38% there.

## Limitations

- One model, one training text and two test texts (Victorian fiction), with 128-token
  chunks.
- Fitted by mean squared error on RMS-normalized states, not by KL divergence as in the
  tuned lens. A KL-trained lens may do better.
- 30,226 training positions for 577 × 576 parameters per layer, with the ridge strength
  chosen on 23 validation chunks before the final refit.
- Position 0 is excluded throughout.

## Related work

*Cited.*

- Din et al., [Jump to Conclusions: Short-Cutting Transformers With Linear Transformations](https://arxiv.org/abs/2303.09435)
  (LREC-COLING 2024): linear maps from hidden to final representations "far exceed" the
  logit lens on GPT-2 and BERT.
- Belrose et al., [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112):
  affine translators trained by distillation.

## Open questions

- Does a KL-trained tuned lens reach 50% agreement by layer 12?
- Do the shortcuts transfer across the atlas models at the same relative depth?
- Where does the late rise come from? Patching or ablation in layers 18–30 could tell.

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original, 2026-12-11 |
