# EXP-012: Calibrate the use question before replaying the packet

| | |
| --- | --- |
| **Question** | Can a receiver that reliably answers use questions from written names do the same with unchanged pre-answer vectors? |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`. [Revisions and fingerprints](../EXP-010-derived-concepts/protocol.json) |
| **Methods** | Disjoint written calibration and validation, then locked same-checkpoint replay |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. [Design](protocol.json), [written freeze](calibration.json), [report](results.md), [raw replay](results.json), [F-021](../../findings/F-021-use-calibration.md). Follow-up to [F-020](../../findings/F-020-packet-reuse.md) |

## Results

*Measured.* Qwen's `activity` receiver gave an accepted use first on 10/10
selection and 10/10 held-out names, including 7/10 exact canonical words on
each. SmolLM2's `pairs` scored 8/10 and 7/10. It missed the second gate, so
we did not replay its packets. Both decisions were frozen at `507ca2c`.

*Measured.* With the frozen Qwen receiver, the written name `compass`, the
magnetic-needle clue and the old prediction `compass` each yielded `navigation`.
The unchanged layer-16 packet instead began with `radio`. Exact use recovery
remained 0/12, as in EXP-011. Among the eight primary trials on which the written
name elicited an accepted use, the packet started with an accepted use on 0/8.
The transfer and joint predictions failed.

## Reproduce

Use a Git checkout, Python 3.11 or later, and a fresh output directory. First
run **only** the written phase:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-012-use-calibration/run.py calibrate --output-dir ../exp012-replication
```

Preserve the resulting `calibration.json` before replay. Pass the printed LF
SHA-256, not the hash of another run, to the second command:

```sh
python experiments/EXP-012-use-calibration/run.py replay --output-dir ../exp012-replication --sha256 YOUR_PRINTED_DIGEST
```

Add `--offline` to both commands for cached models. The first online run needs
about 1.3 GB of weights. To replay the published receiver directly instead of
reselecting a prompt, supply the committed freeze explicitly:

```sh
python experiments/EXP-012-use-calibration/run.py replay --output-dir ../exp012-frozen --calibration experiments/EXP-012-use-calibration/calibration.json --sha256 602f2085449687352d1f173be3ac1a3ff028dcd7fbfb2714d1b770c42c845cfc
```

The [runner](run.py) refuses existing output files. To check the committed
results and archive equality without model libraries or downloads:

```sh
python -B -S -m unittest discover -s tests -p test_use_calibration.py
```

*Measured.* The design was published at `8112b0c`, code at `efb5bc0`, and the
written freeze at `507ca2c` before packet inference. Written calibration took
177.938 seconds and replay took 189.765 seconds including cached loads, on a
16-logical-CPU AMD machine with eight BLAS threads. `source_row` indexes EXP-010;
`swapped_from` indexes the current checkpoint's trial array, both zero-based.

## Prediction

Predict that each checkpoint will qualify on unrelated written names. For
qualifying receivers, predict that calibration will increase strict real-packet
hits over [EXP-011](../EXP-011-packet-reuse/results.md) and pass that study's
original compass and control rule. Report the two decisions separately. A
checkpoint that fails calibration gets **no packet run**, not a score of zero.
The joint prediction requires both to qualify and both to pass. These are
descriptive thresholds, not significance tests.

## Written gate

1. Use the fixed `demonstrations`, `selection` and `validation` groups in
   [protocol.json](protocol.json). They contain six, ten and ten different
   objects. None of their names or accepted uses is an evaluation name or use.
   Do not insert the calibration or validation answers into a prompt. Do not
   use vectors, test-object scores or the validation set to choose a prompt.
2. Per checkpoint, try all six candidates on **only** the ten selection names.
   Concatenate the prefix, each rendered demonstration in order (none for an
   empty example template), and the query with the written name as input. The
   first candidate is the unchanged EXP-011 listener. No training or weight
   changes. Use fresh greedy generation, no answer list, temperature zero, EOS
   or 12 new tokens. Use EXP-011's complete ASCII words on the first line,
   ignoring case and dropping an unfinished word at the cap.
3. A written answer passes when it **starts** with the canonical use or a
   preregistered related word or phrase, compared as complete words. No article
   skipping or later mentions. Also record exact canonical first-word hits.
   Select once by most accepted answers, then most canonical first words, then
   earliest candidate in file order. No reranking or changing the phrase lists.
4. Apply just that winner to the ten untouched validation names, once. Require
   at least **8/10 on selection and 8/10 on validation**, separately for each
   checkpoint. Keep all failed rows, including a winner that fails validation.
   Freeze the choices, identities, prompts, token positions and written outputs
   in a separate committed calibration record before any packet replay.

## Frozen replay

1. Verify the calibration digest, selection, gates, exact prompt, checkpoint,
   and the [EXP-011 protocol](../EXP-011-packet-reuse/protocol.json) and recorded
   result digests. All file hashes use UTF-8 and LF line endings. Change only
   the selected receiver template per checkpoint. Use the existing EXP-011
   runner's receiver, intervention, generation, scoring and donor logic.
2. Replay the same 16 descriptions of eight objects from EXP-010 rows 24 to 39.
   Verify both the compact real and random wires and their ASCII SHA-256 against
   EXP-011. No sender rerun, repacking, layer change, training, cross-checkpoint
   transfer or shared cache. The packet prompt uses `unknown`, never an object,
   clue or use key. The final answer colon is primary. The earlier placeholder
   is diagnostic. Layers are 20/30 for SmolLM2 and 16/24 for Qwen.
3. Preserve blank, matched random and same-block swapped controls, plus the
   separate old-word-only, written-name and full-clue baselines. Report the
   12 trials without the literal use key separately from the four containing
   it. Compass A (magnetic needle pointing north) is primary. Compass B already
   says `navigation`. No new prompts or fallback choices after seeing scores.
4. Keep the EXP-011 strict test: `navigation` must be the first complete word
   for compass A with the real packet but no negative control, and real packets
   must beat **each** control in strict hits across the 12. Report changes from
   EXP-011, switches from correct naming, related mentions and offline ranking
   among eight uses. Neither a phrase nor a restricted ranking rescues a miss.
5. As diagnostics, score the frozen receiver on the eight distinct written test
   names by the same leading-use rule as calibration. Also report strict packet
   hits conditional on a strict written-name hit, and leading-use packet hits
   conditional on an accepted written name, among the 12 primary trials. Use
   `n/a` for empty denominators. These text checks cannot change the receiver.

## Limits

The prior packet outcomes and eight target objects were known before design.
Only the unrelated validation names are held out from prompt selection. Names
can suggest a use by morphology; scoring lists are finite. A listener can pass
on unrelated objects and fail these particular names. Replacing the final
state may disrupt the question itself. A successful or failed replay alone
does not locate all information in the vector or prove a causal mechanism.
