# EXP-007: The hidden card

| | |
| --- | --- |
| **Question** | Does the listener pick the target, and does substituting an observer's English label preserve the listener's behaviour? |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` at `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| **Methods** | Fixed three-card choice task, vector intervention and English substitution |
| **Problems** | [P-003](../../problems/P-003-belief-matching-benchmark.md), [P-005](../../problems/P-005-latent-agent-messages.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. Protocol fixed in `1dad4ea`, runner `50b4022`. [Report](results.md), [raw trials](results.json), [F-016](../../findings/F-016-reading-is-not-listening.md) |

## Protocol

Use [protocol.json](protocol.json) and all unordered triples of its 12 single-token labels.
Shuffle each triple's display order with a seeded Python RNG and test all three targets
in each scene: 220 scenes, 660 trials per channel. The listener sees the three labels
and a message, never the answer key. The sender sees only the target. Both roles use
the same frozen weights with separate forward passes and no shared conversation state.

For each label, feed the speaker prefix, the space-prefixed target token and the suffix.
Make these messages once, reusing them in every scene containing that target:

- **English:** the literal target, not a generated description.
- **Expected embedding:** average the 12 input embeddings using the sender's next-token
  probabilities restricted to those labels after the suffix, at temperature 1. Inject at layer 0.
- **Residual:** capture the target token's layer-8 residual before the suffix, in a context
  different from the dictionary's carrier prompts. Do not transmit dictionary entries.
- **Random control:** one Gaussian direction per label with the residual's norm before
  quantization, using the seed plus the label index. Inject at layer 8.

Transmit vectors as float16 `NL1:` packets without notes or labels. Read the actual
round-tripped vectors. Replace the placeholder at the message position of the listener
template and score the next token after the suffix. Include a **blank** control with the
placeholder unchanged. Normalize over just the three space-prefixed labels; take the
highest probability, breaking ties in display order. Record UTF-8 message bytes without
the surrounding trace envelope. No sampling or prompt selection after scoring.

## Scoring

Report correct choices out of all trials, including failures. Chance is one third.
For each vector channel, three fixed observers choose among the visible labels without
seeing the target, trace ID or listener output: cosine to input embeddings, logit lens,
and cosine to the layer-matched EXP-006 dictionary. Report each reader's accuracy and
the mean KL in bits from the listener's packet distribution to its distribution under
the proposed English label. Lower KL means closer behaviour, not necessarily a correct
answer. Compare with substituting the true label (oracle) and the exact mean over
uniformly random English labels. A reader beats random on this task if its mean KL is
strictly lower. Report the count of listener successes missed by each reader.

This is a closed set of labels, not unrestricted dialogue. Each label is reused 55 times;
the trials are not independent. The observers are fixed algorithms, not an independent
human study. A dictionary hit is a geometric comparison, not a translation guarantee.

## Run it

From the repository root, with Python 3.11 or later and Git:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-007-hidden-card/run.py --output-dir ../exp007-replication
```

The first run needs the pinned 269 MB model. Add `--offline` to use only cached
weights. With no output directory the script just prints the report. Input digests
cover the exact local file bytes, including line endings. Compare the embedded
protocol as JSON if a checkout changes CRLF to LF.

## Results

*Measured.* On the original Windows CPU run, scoring took 270.408 seconds excluding
model loading. The listener selected the correct label in 242/660 residual trials,
118/660 English trials and 220/660 blank trials. The dictionary reader recovered
660/660 residual targets among the three candidates. Its English substitutions
gave mean KL 0.230402 bits, versus 0.890144 for uniform English. All three readers
beat uniform on the residuals. None beat it on the random vectors.

*Interpreted.* The English prompt is a weak control for successful communication:
the listener scored below chance on the literal label. Matching that behaviour
does not imply doing the task well. See [F-016](../../findings/F-016-reading-is-not-listening.md).

## Replay format

In `results.json`, each `trials[]` row carries `trace_id`, the ordered `cards`,
the zero-based `target`, and one result per channel. `p` and `kl_bits` follow card
order. Each `reads` value is the index of a proposed English label. The byte string
sent is `messages[cards[target]][channel]`; only this string goes to the listener.
The shared message table stores each packet once. The answer key and trace IDs
are evaluation metadata, never inputs to the observers.

## Replications

No independent replication yet. Compare the report and submit the new raw run,
including failures and differences, without replacing the original files.
