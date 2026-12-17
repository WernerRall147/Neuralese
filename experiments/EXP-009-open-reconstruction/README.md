# EXP-009: Can a listener reconstruct a word without a list of answers?

| | |
| --- | --- |
| **Question** | Does the listener follow the message or repeat the final demonstration? Can it recover a held-out word from a packet without seeing candidates? |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`, full revisions and fingerprints in [protocol.json](protocol.json) |
| **Contributors** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. [Report](results.md), [raw data](results.json), [F-018](../../findings/F-018-open-reconstruction.md). Follow-up to [F-017](../../findings/F-017-listener-prompt.md) |

## Results

*Measured.* Both checkpoints got all six calibration words right with the direct
instruction and with `pen_desk`. The earlier variant, `instruction`, won the
predeclared tie-break. No demonstration or answer list appears in that prompt.
Layer-8 packets recovered 21 to 23 exact first tokens and 22 to 24 first words
out of 24 in each model/context combination. They beat both negative controls
on exact recovery and mean KL to English in all four conditions. See the
[complete tables](results.md) for all variants, including failures.

*Measured.* The final-example prediction failed. Among SmolLM2's 124 archived
misses, 70 followed the new last example after reversing `red` and `blue`,
but only 49 followed `pen` when it replaced `blue`. Both needed a majority.

## Reproduce

From a Git checkout with Python 3.11 or later:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-009-open-reconstruction/run.py --output-dir ../exp009-replication
```

Add `--offline` if both pinned models are cached. The first online run can
download roughly 1.3 GB. The runner loads one checkpoint at a time and refuses
to overwrite an existing report or trial file. The protocol was published at
`3ae7f4c` before scoring; the runner was `333d176`. The original CPU run took
748.062 seconds including cached loads. See the report for the full environment.

In `results.json`, `models[slug].bridge` follows the archived EXP-008 order.
`calibration` follows the six protocol words. In `trials`, each `prompt`,
`context`, `target` triple identifies one row of channel responses. The wire
packet is `messages[context][target][channel]`. Only the packet goes into the
receiver, not the lookup key. English uses the literal word; blank keeps the
placeholder. Scores use the model-specific space-prefixed ID in `tokens`.
No independent replication has been reported.

## Predictions and scope

*Hypothesis.* Some of SmolLM2's `blue` errors follow the last example, rather
than a fixed preference for blue. Among the original misses, count switches to
`red` on reversing the examples and to `pen` on replacing just `blue`. Support
requires a strict majority in **both** contrasts. Report the same contrasts on
Qwen, the unrelated pair in both orders, and both no-example controls.

*Hypothesis.* With no answer list, a same-checkpoint layer-8 residual will recover
more exact target tokens than both blank and random, and its mean full-vocabulary
KL to the English response will be lower than both controls. Test these two
criteria separately in each model and sender context under the locked listener.
Do not pool contexts or treat reused messages as independent trials. Low KL is
evidence of response similarity, not proof of semantic equivalence.

## Fixed protocol

1. **Historical check (English only).** Replay the 180 ordered validation rows
   per model from [EXP-008](../EXP-008-listener-calibration/README.md), including
   the card list, under all seven variants. Rank the entire output vocabulary.
   Confirm that `red_blue` reproduces the archived unrestricted predictions.
   This check is the only place a candidate list is shown. It never selects a prompt.
2. **Lock a listener.** Drop the list. On the six EXP-008 calibration labels use
   English only. Maximize the worse checkpoint's exact-token count, then the sum,
   then prefer earlier entries in `examples` order. Require at least five hits on
   each checkpoint or flag all primary comparisons exploratory. Do not retune.
3. **Reconstruct.** Use all 24 fixed test words, both sender contexts and all
   seven listener variants on both models. These single-token words are absent
   from the EXP-006 decoding vocabulary, EXP-007 and EXP-008 labels and all
   examples. They are not claimed to be novel to the pretrained models. The
   receiver sees only its own template and message. No dictionary lookup,
   candidate filter, shared state, target metadata or cross-model vector transfer.
4. **Channels.** Send literal English, the expected input embedding over the
   sender's **entire** next-token distribution after its suffix (temperature 1,
   float32 weighted sum, layer 0), the target token's residual after block 8,
   a Gaussian vector matched to its norm before quantization at block 8, or
   nothing (the unchanged space-prefixed `x` placeholder). The random seed is
   `seed + context_index * number_of_targets + target_index`, zero based.
   Serialize every vector once as a float16 `NL1:` message without a note.
   Replace the placeholder state with the round-tripped vector at its own layer.
   Use the same bytes for every listener variant. English and blank do not depend
   on the sender context. Block 8 is a different fraction of each model's depth.

## Measurements

- **Primary:** exact full-vocabulary top-1 ID match to the space-prefixed target
  at the first output position. Also record target probability and rank, and any
  exact first/last example token matches. Ties use the lower token ID.
- **Word recovery:** greedily decode at most six tokens. Score only the first
  complete ASCII letter sequence on the first line, lowercased. Stop at a word
  boundary, newline or end-of-sequence. A word still unfinished at the cap is
  not credited. No substring search or later-answer credit.
- **Response comparison:** KL in bits from the channel's full next-token
  distribution to the English distribution for the same prompt and word. Keep
  exact scores and word recovery separate; matching a wrong answer is possible.
- Record every outcome, including failed controls, prompts, checkpoint IDs,
  target IDs, top IDs, greedy continuations, packets, environment and source commit.
  No claim here concerns arbitrary messages, private reasoning or free-form meaning.
