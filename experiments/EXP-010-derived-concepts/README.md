# EXP-010: Can a receiver name a concept from a clue-derived vector?

| | |
| --- | --- |
| **Question** | Can a listener recover a label that was never supplied to the sender? |
| **Models** | SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct. [Pinned weights, prompts and answer key](protocol.json) |
| **Methods** | Pre-answer residual transfer, matched distractor swaps, blank and random controls |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. [Report](results.md), [raw data](results.json), [F-019](../../findings/F-019-derived-concepts.md). Follow-up to [EXP-009](../EXP-009-open-reconstruction/README.md) |

## Results

*Measured.* The two-checkpoint prediction **failed**. Qwen passed its criterion:
11/48 correct first words at layer 16, including 4/24 concepts named from both
clues. Blank, random and swapped inputs each scored 0/48. With the clue in
plain text Qwen scored 31/48; the packet recovered 10 of those 31. SmolLM2
scored 0/48 directly and 0/48 in every packet condition. It emitted an immediate
stop token for 45 of 48 direct clues, leaving no directly solved subset.

*Measured.* Neither model named `banana` from `a yellow fruit that grows in
bunches`. At the primary depth Qwen emitted `Pinecone`; the separate direct
response began with `apple`. SmolLM2 stopped immediately on both calls.

## Reproduce

From a Git checkout with Python 3.11 or later:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-010-derived-concepts/run.py --output-dir ../exp010-replication
```

Add `--offline` for cached checkpoints. The first online run needs about 1.3 GB of
weights. Use a fresh directory: the [runner](run.py) refuses to overwrite either
output. To audit the committed records without the models or optional packages:

```sh
python -B -S -m unittest discover -s tests -p test_derived_concepts.py
```

*Measured.* The design was published at `1cc5581` before scoring. The run at
`e475e91` took 418.141 seconds including cached model loads on a 16-logical-CPU
AMD machine with eight BLAS threads. The JSON contains the full protocol,
checkpoint identities, token IDs, decoded continuations and 576 packets. Each
row's `swapped_from` is a zero-based index into that checkpoint's trials.

## Prediction

At two thirds of model depth, the real packet will produce more correct first
words than **each** control and will recover at least one concept from both of
its clues. Require both conditions on each checkpoint separately. If either
checkpoint fails, the two-model prediction fails. Do not select a better layer
after scoring. This is a descriptive criterion, not a significance test.

## Protocol

1. For each of 24 fixed English labels use two different clues, in file order.
   The first is `a yellow fruit that grows in bunches`. The answer `banana` is
   an evaluation key, never part of a prompt. Check all rendered prompts against
   all answer strings, case-insensitively, before inference. No demonstrations,
   answer list, answer embeddings, dictionary lookup or generated sender answer.
2. Feed only the clue in the fixed sender template. Capture the final colon of
   `Answer:` in one forward pass without requesting logits. It is the same token
   for every clue within a checkpoint. No answer token has yet been sampled or
   appended. Serialize one residual vector at a time as a float16 `NL1:` packet,
   without a note or any per-trial metadata. Do not send the prompt or KV cache.
3. The two roles use the same checkpoint, with fresh state for each call.
   The receiver always sees the identical text with `Description: unknown`.
   Replace its final colon's state at the packet's own layer. Decode greedily
   from the entire output vocabulary. Do not reuse a state across checkpoints.
   Score layer 20/30 on SmolLM2 and 16/24 on Qwen as primary. Block 8 and
   five-sixths depth (25/30 and 20/24) are diagnostic, not fallback choices.
   Never transmit the final layer or the sender's next-token distribution.
4. **Blank:** the unchanged receiver. **Random:** replace with a seeded Gaussian
   direction matched to the source norm before float16 rounding. Use seed 10010
   plus `3 * trial_index + depth_index`, indexed from zero in protocol order.
   **Swapped:** use the next concept's real packet cyclically within each block
   of four labels, at the same depth and clue index. The receiver is deterministic,
   so score the donor's already recorded output against the original key.
   **Direct clue:** separately generate from the sender prompt, without patching,
   as a diagnostic of clue solvability, never a message to the receiver.

## Scoring

- Primary hit: first complete ASCII alphabetic word on the first generated line,
  lowercased, exactly equals the key. A leading article counts as the first word.
  Secondary: allow one leading `a`, `an` or `the`. No synonym or substring credit.
  Greedy decoding stops at an end token or eight generated tokens. A trailing
  fragment without a boundary at the cap receives no credit. No credit for a
  target on a later line. Do not require a word to be a single model token.
- Report all 48 trials per depth per checkpoint, both-clue hits out of 24, and
  the real-packet hits among cases solved directly. Keep failures. Record output
  token IDs, continuations and all packets so controls can be checked offline.
- Clues and controls repeat concepts. They are not 48 independent discoveries.
  The test concerns one-word naming with shared weights, not cross-model
  translation, general reasoning, or concepts unknown to the pretrained model.
