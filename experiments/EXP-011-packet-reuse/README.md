# EXP-011: Can the same packet answer a different question?

| | |
| --- | --- |
| **Question** | Can a receiver say what an object is used for from the exact vector previously used to name it? |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`. [Revisions and weights](../EXP-010-derived-concepts/protocol.json) |
| **Methods** | Replay one frozen residual, unrestricted use question, matched controls and a word-only comparison |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Protocol fixed before asking the use question. [Inputs and keys](protocol.json) |

## Prediction

For each checkpoint, predict that the original compass A packet produces
`navigation` as the first complete word, none of blank, random or swapped does
so on that trial, **and** real packets beat each of these controls in strict
hits on the 12 clues without the literal use key. Test at the final `Answer:`
colon only. A tie fails. Report the checkpoints separately; the prediction
across both requires both to pass. This is a descriptive test, not a significance
test. A different placement, synonym or favourable ranking cannot rescue a miss.

## Fixed sample

Use the unmodified [EXP-010 archive](../EXP-010-derived-concepts/results.json)
from `2083448`. Verify its SHA-256 after normalizing line endings to LF. The
archive pins every checkpoint and contains the original prompts, outputs,
random vectors and donor schedule. No sender pass or new naming request.

Take the two contiguous four-object groups with distinct everyday functions:
umbrella through pillow and compass through microscope. These are source rows
24 through 39, zero-based, two clues per object. Do not select on naming
success. Food, vehicles and musical instruments share common uses within
their groups; natural phenomena need not have a purpose. The prior naming
results were known, including Qwen's success on both compass clues. This is a
follow-up on those packets, not a blind sample of fresh concepts.

Compass A is `an instrument with a magnetic needle that points north`.
Compass B says `a navigation tool with a rotating needle showing the cardinal
directions`. B **already contains the answer**. Keep B, both scissors clues
and pillow B out of the primary set because their own canonical use appears as
a whole ASCII word, ignoring case. Report those four separately and retain all
16. The filter excludes literal keys, not related words, stems or meanings.

## Receiver and controls

1. Replay the exact compact `primary` packets at layer 20/30 on SmolLM2 and
   16/24 on Qwen. Verify one unannotated float16 vector, dimensions, model,
   fingerprint and layer. Record the SHA-256 of each ASCII wire, without a
   newline. Never re-encode, re-quantize or move a packet across checkpoints.
2. For every packet use the same prompt below. Replace only the final colon's
   residual at the packet's own layer, as in EXP-010. As a diagnostic repeat
   with the **same bytes and prompt**, replacing only the earlier `unknown`
   token (including its leading space), so the question follows the intervention. Positions are
   zero-based. Use fresh states and caches. No object, clue, examples, use key,
   answer list or archived prediction goes into a packet receiver.

   ```text
   Description: unknown
   Question: What is this object used for? Answer in one word.
   Answer:
   ```

3. **Blank:** unmodified prompt. **Random:** the corresponding archived
   norm-matched packet. **Swapped:** the archived cyclic donor from the same
   four-object block and clue index, scored against the recipient's key.
   Reuse deterministic donor responses at the same position, never their scores.
4. Separate, unpatched text comparisons replace `unknown` with the original
   **clue**, the correct **object** label, or just the old packet receiver's
   normalized first **word** (fall back to blank and flag it when absent).
   These check whether the prompt elicits a use at all and how much the old
   prediction alone can explain. They never feed the packet runs.

## Scoring

- Greedy decoding over the full vocabulary, temperature zero, stop token or
  12 new tokens. Decode all generated IDs together without a terminal stop.
  Strict hit: first complete ASCII alphabetic word of line one, lowercased,
  exactly equals the canonical use. No article skipping, substring or later
  line credit. Discard an unfinished trailing word at the cap.
- Secondary: record a mention if the key or a preregistered related phrase
  occurs as consecutive complete words on that line. This is a literal check,
  not semantic grading. Count object-name outputs separately. Report strict
  switches (previously named the object, now gave the use) and hits missed by
  the word-only comparison. Neither proves the vector is independent of a name.
- Diagnostic only: score the eight lowercase, space-prefixed single-token use
  keys from the unfiltered first-step distribution. Record log probabilities
  in natural logs and ranks across the vocabulary. Count a restricted win only
  when the target strictly outranks all seven others. This is not generation.
- Keep every continuation, token ID, failure and comparison. Both roles share
  weights. Clue pairs, swapped outcomes and reused baselines are dependent.
  A correct use could follow from a predicted noun and ordinary word association;
  a failed use prompt does not prove that the vector lacks information.
