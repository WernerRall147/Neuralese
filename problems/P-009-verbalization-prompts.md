# P-009: Read the illegible band with better verbalization

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium |
| **Compute** | CPU |
| **Builds on** | [F-005](../findings/F-005-self-verbalization-outlasts-projection.md), [F-007](../findings/F-007-injection-reveals-hidden-content.md) |

## Why it matters

In SmolLM2-135M, layers ~18–23 are nearly unreadable by every training-free tool. Our
verbalization recovers 6% of tokens at layer 18 and none at layer 21, and the logit lens
manages 4–8% ([F-005](../findings/F-005-self-verbalization-outlasts-projection.md)).
Yet vectors from those depths still steer behaviour
([F-007](../findings/F-007-injection-reveals-hidden-content.md)). The information is there;
we cannot read it yet.

## What we know

- *Measured.* One identity prompt (`cat -> cat`, `1135 -> 1135`, `hello -> hello`, `x ->`)
  with single-position replacement at the vector's own layer.
- *Measured* ([F-013](../findings/F-013-identity-linearly-decodable-in-illegible-band.md)).
  The information is there. At layers 18–24, a linear identity probe fitted on book text
  names 41–48% of the EXP-001 words at positions 1 and later, where verbalization names
  0–7%. On held-out book text it names 74–75% of tokens in the band. A probe is a
  supervised reader, not the model's own, so it does not meet the success criterion below.
- *Measured* ([F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md)). Reading
  by **behaviour** is a training-free reader that uses the model itself. It asks which of
  100 written words makes the model behave most like the vector. On context-averaged word
  vectors it names 80% at layer 18, 40% at layer 20 and 3% at layer 22 (top 5: 100%, 90%,
  57%). The identity prompt names 73%, 10% and 0% of the same vectors. That is a step
  deeper, but still not through the band. `neuralese.lab.behaviour` implements it.
- *Cited.* [Patchscopes](https://arxiv.org/abs/2401.06102) shows that the target prompt,
  target layer and target model all matter, and that a larger model can explain a
  smaller one's representations.
- *Cited.* [SelfIE](https://arxiv.org/abs/2403.10949) and
  [Activation Oracles](https://arxiv.org/abs/2512.15674) use other interpretation prompts.
  Activation Oracles inject with norm-matched addition rather than replacement.

## Suggested approach

Vary one thing at a time:

- **Target prompt:** description prompts ("x: a word meaning"), cloze prompts, or several
  placeholders.
- **Target layer:** patch a layer-L vector into an *earlier* layer of the target prompt. This
  also tells apart the two explanations F-015 leaves open: whether band vectors have lost
  the word, or whether too few layers remain after them to read it.
- **Injection mode:** replace versus norm-matched addition.
- **Reader model:** a larger reader, with a map from [P-004](P-004-cross-model-packets.md).

Report every variant on EXP-001's 52-token set, with a no-vector control to show that the
answer is not coming from the prompt.

## Success criteria

- At least 50% identity accuracy at layers 18–24 on the EXP-001 token set, with controls.
- Or: a well-documented negative result showing which variants were tried.

## Getting started

- `neuralese.lab.communicate.verbalize` is ten lines, so copy it and vary the prompt and
  layer.
- `engine.generate(ids, patches={layer: {position: (vector, mode)}})` supports `"replace"`
  and `"add"`.
