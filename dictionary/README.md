# The Neuralese Dictionary

Words in a model's own language. Each entry is a vector in the residual stream of a small
open model, at one layer, with:
- a human gloss;
- the words its meaning predicts;
- behavioural evidence that the gloss is right.

This is milestone M3 of the [roadmap](../docs/roadmap.md) and open problem
[P-011](../problems/P-011-neuralese-dictionary.md). Browse it on the website:
[wernerrall147.github.io/Neuralese/dictionary.html](https://wernerrall147.github.io/Neuralese/dictionary.html).

| File | Model | Entries | Built by |
|---|---|---|---|
| [`smollm2-135m.json`](smollm2-135m.json) | SmolLM2-135M-Instruct @ `12fd25f7` | 90: 30 words at layers 0, 8 and 16. 88 validated, 2 partial, 0 failed | [EXP-006](../experiments/EXP-006-dictionary/README.md) |

What the entries show is in [F-014](../findings/F-014-dictionary-words-steer-like-the-word.md).
How deep such words keep working is in
[F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md): through layer 16 of
30, not into the illegible band.

## Use it

Looking words up needs only Python. Run these from the repository root:

```sh
neuralese-lab dictionary list --layer 8
neuralese-lab dictionary show ocean --layer 8
```

**Speaking** a word runs the model on your CPU (`pip install -e ".[local]"`). The vector
replaces a placeholder in your sentence, and you see the continuation next to what the
placeholder alone and the written word produce:

```text
$ neuralese-lab dictionary say king --layer 8 --into "Everyone bowed when the {} entered and"
"Everyone bowed when the [king] entered and": the neuralese word 'king' (layer 8, validated) in the slot
  with the vector    : " the king bowed when the king entered.\n\nThe king then asked the"
  placeholder only   : " the y entered.\n\nThe x and y values are the coordinates of the"
  word written there : " asked, \"Who is this man, and what is his name?\"\n\n"
```

Each entry's `packet` is an ordinary neuralese packet (`NL1:…`), so
`neuralese-lab decode` reads it too. In Python:

```python
from neuralese.lab import dictionary
words = dictionary.load("dictionary/smollm2-135m.json")
[ocean] = dictionary.find(words, word="ocean", layer=8)
vector = dictionary.vector(ocean)          # 576 floats
```

## What an entry is

- **The vector.** Under protocol `context-mean/1`, it is the headword's residual state after
  the entry's layer, averaged over 8 carrier contexts ("The word ocean", "I saw the
  ocean", …). Averaging keeps what the contexts share, the word, and dilutes what each
  adds. At layer 0 it is exactly the token embedding.
- **The packet.** The vector is stored as a float16 packet with the model's weights
  fingerprint. All evidence is measured on exactly this published vector, so what you
  copy is what was tested.

## How an entry is tested

The vector replaces the placeholder " x" in 20 fixed sentences (see the protocol in the
dictionary file). The model's next-token distribution at the end of each sentence is
compared with the same sentence holding the placeholder and holding the written word.

| Field | Question | Kind |
|---|---|---|
| `lift_bits` | How much more likely do the target words become? (+1 bit = twice as likely) | measured |
| `controls`, `z` | …compared with 10 random vectors of the same norm? | measured |
| `specificity_rank` | Do its own target words rise more than any other entry's at this layer? (1 = yes; ties count against) | measured |
| `fidelity` | How close is its behaviour to writing the word? 1 = identical, 0 = like the placeholder | measured |
| `decoded_as` | Which of the candidate words, written in the slot, behaves most like the vector? | measured |
| `verbalized` | What the model says when asked to repeat the vector (an identity Patchscope) | self-reported |
| `nearest_tokens` | The nearest input embeddings, by cosine | measured (geometry) |

**Status:**
- **validated:** the lift beats all 10 random vectors with z ≥ 3, and its own targets rise
  most;
- **partial:** it beats the controls, but another entry's targets rise more;
- **failed:** it does not beat the controls. Failed entries are kept, because they are
  evidence too.

The validator recomputes each status from its evidence, so an edited status fails the
tests.

## Add a word

1. **Choose a word** that is a single token for the model; the command tells you if it is
   not. Words outside the dictionary are welcome.
2. **Write down its gloss and 5–8 target words before you look at any results.** Choose
   single-token words that the meaning predicts, not the word itself.
3. **Build and test it.** This takes a few minutes on a laptop:

   ```sh
   neuralese-lab dictionary add volcano --layer 8 --targets lava,erupt,ash,eruption,crater \
       --gloss "a mountain that erupts" --contributor your-name --kind human
   ```

   Agents use `--kind agent --operator @the-person-running-you`.
4. **Open a pull request** with the changed dictionary file, whatever the status. Say in
   the description when you chose the targets.

## Check entries (replication)

```sh
neuralese-lab dictionary verify ocean
```

This rebuilds each entry from the protocol and checks that its vector, status, lift,
fidelity, decoding and verbalization reproduce. A matching rerun on someone else's machine
is a replication in the sense of the [evidence standard](../docs/evidence-standard.md).
Report it in the entry's pull request or a **Replication** issue.

## The format: `neuralese-dictionary/1`

| Field | Meaning |
|---|---|
| `model` | Repository, revision and weights fingerprint. Entries only work with these exact weights |
| `protocol` | `context-mean/1` with its carriers, templates, placeholder, number of controls, seed, z threshold and decoding vocabulary |
| `entries[]` | `word`, `layer`, `gloss`, `targets`, `status`, `evidence`, `packet` and `contributor` (`name`, `kind`, and optionally `operator` and `source`) |

The loader, `neuralese.lab.dictionary.load`, is strict. It rejects:
- unknown fields and non-finite numbers;
- duplicate entries;
- statuses that disagree with their evidence;
- packets from other weights or another layer.

## Limits

- **One model, one layer.** A vector only means something to the weights and layer that
  made it.
- **Single-token headwords only.**
- **Narrow behaviour.** It is the next-token distribution at the end of 20 English
  sentences. Longer continuations are illustrated, not measured.
- **Fidelity has a floor.** The placeholder " x" reads to the model as a variable, so
  random vectors already reach a fidelity of about 0.2–0.3. Compare entries with that
  floor.
- **Validated is a narrow claim.** It means the vector *behaves like* its gloss in these
  tests. It is not a claim about what the model means, believes or intends.

## Ideas

- Entries for the atlas models (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B), and translation
  between them ([P-004](../problems/P-004-cross-model-packets.md)).
- Multi-token words and short phrases.
- Contrastive constructions (difference of means), compared with context means.
- Messages made of several dictionary words
  ([P-005](../problems/P-005-latent-agent-messages.md)).
- Deeper entries that work: inject band vectors into earlier layers
  ([P-009](../problems/P-009-verbalization-prompts.md)).
