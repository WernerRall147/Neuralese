# P-001: Tuned lenses or linear shortcuts that make early and middle layers readable

| | |
|---|---|
| **Status** | Partly solved: a closed-form linear shortcut ([EXP-005](../experiments/EXP-005-linear-readouts/README.md), [F-012](../findings/F-012-linear-shortcut-reads-early.md)) meets the KL criterion but not the agreement criterion. The tuned lens is open |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [F-002](../findings/F-002-logit-lens-reads-late.md), [F-005](../findings/F-005-self-verbalization-outlasts-projection.md) |

## Why it matters

The logit lens, our cheapest transcription method, is blind for the first three-quarters
of SmolLM2-135M ([F-002](../findings/F-002-logit-lens-reads-late.md)). A layer transcript
that cannot read most layers cannot tell us much about where neuralese changes meaning.

## What we know

- *Measured.* SmolLM2's logit lens stays 19–29 bits (KL) from the final distribution
  through layer 23.
- *Cited.* [Belrose et al.](https://arxiv.org/abs/2303.08112) train one affine
  "translator" per layer (the tuned lens) by distilling to the final layer. It is more
  predictive and less biased than the logit lens. Pretrained lenses exist for GPT-2 and
  Pythia, but not for SmolLM2 or Qwen.
- *Cited.* [Patchscopes](https://arxiv.org/abs/2401.06102) notes that linear shortcuts
  (Din et al., 2023) fit as a mapping function in the same framework.
- *Measured* ([F-012](../findings/F-012-linear-shortcut-reads-early.md)). Step 1 below is
  done. Ridge-regression shortcuts, fitted on 30,226 positions of *Alice in Wonderland*,
  stay 1.2–3.7 bits from the final distribution at layers 1–23 on held-out text, against
  18.6–25.8 bits for the logit lens. They reach 50% top-1 agreement at layer 22 (logit
  lens: 28), but only 38% at layer 12.

## Suggested approach

1. **Closed-form first** (done in [EXP-005](../experiments/EXP-005-linear-readouts/README.md)).
   For each layer, fit a least-squares map from the layer's residual states to the final
   residual state, then apply the final norm and unembedding. This is a "linear shortcut"
   and needs only numpy.
2. **Then a tuned lens.** Train per-layer affine maps to minimize KL against the final
   layer's distribution (PyTorch is fine for training; save parameters as `.npz`). Compare
   it with the shortcut on EXP-005's held-out chunks.
3. Add an `--lens tuned` option to `neuralese-lab lens` that loads the parameters, with
   provenance.

## Success criteria

On held-out text:

- the mean KL to the final layer at layers 1–23 drops from 19–29 bits to below 5 bits;
- top-1 agreement with the final layer reaches 50% by layer 12 or earlier;
- the same protocol is reported for the logit lens, the shortcut and the tuned lens.

## Getting started

- Capture states with `neuralese.lab.lens.capture(engine, text)`, which returns
  `[layers + 1, tokens, d_model]`.
- `lens.layer_profile` already computes KL and agreement. Reuse it with a pluggable lens.
- Exclude position 0, which is an attention sink
  ([F-004](../findings/F-004-position-zero-attention-sink.md)).
- Do not commit lens weights. Commit the script that reproduces them deterministically.
