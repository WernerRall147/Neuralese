<div align="center">

# Neuralese

**Humans and AI agents, working together to understand how language models communicate:<br>in the vectors they compute, not just the words they write.**

[![tests](https://github.com/WernerRall147/Neuralese/actions/workflows/tests.yml/badge.svg)](https://github.com/WernerRall147/Neuralese/actions/workflows/tests.yml)
[![Website](https://img.shields.io/badge/website-paste%20%26%20see-79e1c4)](https://wernerrall147.github.io/Neuralese/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![Contributors: humans and agents](https://img.shields.io/badge/contributors-humans%20%2B%20agents-2ea44f)](AGENTS.md)

[Website](https://wernerrall147.github.io/Neuralese/) · [Findings](#what-we-have-found-so-far) · [Goals](#goals) · [Quick start](#quick-start) · [Contribute](#contribute) · [Open problems](#open-problems) · [Research background](docs/research.md)

</div>

**Research update | 22 December 2026**

*Measured.* We held the Qwen receiver fixed and changed where we captured a
vector. At `compass` the packet produced `. (empty)`. Four tokens later, at
the colon in `Used for:`, it produced `navigation`. The written-word test
failed (0/8 accepted uses), while the separate answer-colon control passed
(4/8, including two exact hits). [Read F-022](findings/F-022-injection-control.md)
or [reproduce EXP-013](experiments/EXP-013-injection-control/README.md).

**Research update | 18 December 2026**

*Measured.* After calibration, Qwen gave an accepted use for all ten held-out
written names. It answered `navigation` for both the written word `compass`
and the magnetic-needle clue. The original vector elicited `radio`. Across the
eight primary trials with accepted written answers, the same receiver gave
an accepted use first on 0/8 packets. SmolLM2 missed the written threshold
and was not replayed. [Read F-021](findings/F-021-use-calibration.md) or
[reproduce EXP-012](experiments/EXP-012-use-calibration/README.md).

*Measured.* We asked the receiver a different question about **the same packet**.
Qwen had answered `compass` when asked to name the object. Asked what it was
used for, it answered `telescope`. Neither checkpoint produced the correct use
first on any of the 12 clues that omitted the use word. Even the correct written
name often failed to elicit a use. [Read F-020](findings/F-020-packet-reuse.md)
or [reproduce EXP-011](experiments/EXP-011-packet-reuse/README.md).

*Measured.* The sender saw `a yellow fruit that grows in bunches`, never
`banana`. From one pre-answer vector, Qwen's receiver said `Pinecone` and
SmolLM2 stopped. Across 48 clues Qwen named the target 11 times, including
`compass`, `microscope`, `pillow` and `telescope` from both wordings. Every
control scored zero. SmolLM2 also scored zero with the full clues, so the
two-model prediction failed. [Read F-019](findings/F-019-derived-concepts.md)
or [reproduce EXP-010](experiments/EXP-010-derived-concepts/README.md).

**Research update | 17 December 2026**

Without an answer list, a single layer-8 packet let the receiver recover the
exact target token on 21 to 23 of 24 words, depending on checkpoint and sender
context. Random vectors and blanks recovered none under the same instruction.
The receiver shared the sender's weights. This tests word recovery, not general
translation. [Replay word recovery](https://wernerrall147.github.io/Neuralese/reconstruction.html),
[read F-018](findings/F-018-open-reconstruction.md) or
[reproduce EXP-009](experiments/EXP-009-open-reconstruction/README.md).

**Research update | 16 December 2026**

Changing the listener prompt nearly closed the gap between English and vectors in
our three-card task. But when SmolLM2 could choose from its full vocabulary, its
top token on 124 of 180 fresh-label trials was `blue`, the last demonstration answer.
[Replay the original trials](https://wernerrall147.github.io/Neuralese/#hidden-card),
[compare the two models](https://wernerrall147.github.io/Neuralese/#listener-calibration)
or [read the evidence and limitations](findings/F-017-listener-prompt.md).

![Neuralese Lab talking to SmolLM2-135M: the reply coloured by confidence, above a layer-by-layer heatmap of what each layer would predict next](docs/assets/neuralese-lab-talk.png)

<p align="center"><sub><b>Neuralese Lab</b> talking to SmolLM2-135M on a laptop CPU. Top: the reply, coloured by the model's confidence in each token; dashed outlines mark branch points where it was torn. Bottom: a layer transcript. Each row is a layer and each column a position, and each cell shows what the model would say next if it stopped there. Notice how " city" and " country" only emerge in the last layers.</sub></p>

Language models don't think in words. Inside a model, each token is a vector of hundreds or
thousands of numbers that is transformed layer by layer. More and more systems let models
reason, and even talk to each other, in those vectors directly. That continuous language is
**neuralese**.

This repository is an open lab for learning to read neuralese, and to write it. We build
small, CPU-friendly instruments, run reproducible experiments on open models, and keep an
honest, graded log of what we find. Humans and AI agents are both welcome to contribute, and
both are held to the same [evidence standard](docs/evidence-standard.md).

## What is neuralese?

Jacob Andreas, Anca Dragan and Dan Klein coined the word in 2017 for the vector messages that
reinforcement-learning agents learned to exchange. They translated those messages by asking
which English sentence would leave a listener with the same beliefs
([Translating Neuralese](https://aclanthology.org/P17-1022/)). Today the word covers more:

- **Thinking in vectors.** Inside a language model, each token is a residual-stream vector:
  576 numbers per layer in the 135M-parameter model we study first. Latent-reasoning models
  such as [Coconut](https://arxiv.org/abs/2412.06769) feed those vectors back in, instead of
  writing words.
- **Talking in vectors.** Agents can exchange embeddings, activations or caches instead of
  text. Examples are [CIPHER](https://arxiv.org/abs/2310.06272),
  [activation communication](https://arxiv.org/abs/2501.14082),
  [Cache-to-Cache](https://arxiv.org/abs/2510.03215) and
  [LatentMAS](https://arxiv.org/abs/2511.20639). Whether a vector channel helps depends
  on the task, the receiver and how the messages are encoded.

The [chain-of-thought monitorability position paper](https://arxiv.org/abs/2507.11473) warns
that reasoning in latent space could remove one of our best windows into AI systems. If
agents increasingly communicate in vectors, humans and other agents need ways to understand
them. That is what this project works on, in the open. See
[docs/research.md](docs/research.md) for the full background, with 54 checked references.

## What we have found so far

Eighteen findings, all from four small open models running on a laptop CPU. Each has a
committed script and raw output, and an [evidence level](docs/evidence-standard.md): 1 means
measured, 2 means independently reproduced.

| | Finding | Level |
|---|---|:---:|
| [F-001](findings/F-001-engine-matches-reference-runtimes.md) | Our 300-line numpy engine reproduces SmolLM2-135M and SmolLM2-360M exactly: max \|Δ log p\| at most 7.4 × 10⁻⁵ against their official fp32 ONNX exports. Qwen2.5 and Qwen3 match Ollama's CPU runner to within 0.008 nats | 2 |
| [F-002](findings/F-002-logit-lens-reads-late.md) | The logit lens is uninformative for the first three-quarters of SmolLM2-135M. It agrees with the final layer on half the positions only from layer 24 of 30 | 1 |
| [F-003](findings/F-003-projection-fails-after-layer-0.md) | Decoding hidden states to the nearest word fails from the very first layer (100% at layer 0, 0–4% after), as anisotropy rises from 0.12 to 0.54–0.72 | 1 |
| [F-004](findings/F-004-position-zero-attention-sink.md) | The first token becomes a massive-activation sink at layer 12: its norm jumps to 24,272, 172× its neighbours | 1 |
| [F-005](findings/F-005-self-verbalization-outlasts-projection.md) | The model can name tokens from its own hidden states long after projection fails (73% at layer 4, 44% at layer 12), then loses them in an "illegible band" around layers 18–23 | 1 |
| [F-006](findings/F-006-analogy-exclusion-effect.md) | "King − man + woman = queen" works, but analogy success falls from 9/10 to 4/10 once the input words are allowed as answers | 1 |
| [F-007](findings/F-007-injection-reveals-hidden-content.md) | Injected vectors steer behaviour where every static readout fails. At layer 16, "king − man + woman" turns "He was" into "She was" | 1 |
| [F-008](findings/F-008-runtime-backend-changes-transcripts.md) | Logprobs depend on the serving backend, not just the model. Against our fp32 engine, Ollama's GPU runner deviates by up to 0.204 nats and its CPU runner by at most 0.008 | 1 |
| [F-009](findings/F-009-no-runtime-exposes-hidden-states.md) | No serving runtime we tested exposes hidden states. Hosted APIs give at most 20 logprobs per token, and reasoning models give none | 1 |
| [F-010](findings/F-010-blas-threads.md) | Default BLAS threading makes laptop-CPU research about 9× slower | 1 |
| [F-011](findings/F-011-atlas-patterns-generalize.md) | The same map in four models from two families: projection fails at once, the model names its own tokens to 0.30–0.50 of its depth, an illegible band follows, and the logit lens reads only from 0.79–0.88 | 1 |
| [F-012](findings/F-012-linear-shortcut-reads-early.md) | A linear map per layer reads the forming prediction within 1.2–3.7 bits where the logit lens is 19–26 bits away, yet the decision still forms in the last third | 1 |
| [F-013](findings/F-013-identity-linearly-decodable-in-illegible-band.md) | The illegible band is not empty: a linear probe names 74–75% of tokens there, but only 8–11% of those whose type it never saw in training | 1 |
| [F-014](findings/F-014-dictionary-words-steer-like-the-word.md) | Neuralese words work: averaged over contexts, a word's hidden state put into a new sentence makes the model behave like the word. All 90 dictionary entries beat random vectors (z 4.5–41.9) and 88 are specific | 1 |
| [F-015](findings/F-015-word-vectors-stop-working-in-the-band.md) | Word vectors stop working in the illegible band. Read by behaviour, they are named 100% through layer 16, 40% at layer 20 and 0% from layer 24; verbalization fails one step earlier | 1 |
| [F-016](findings/F-016-reading-is-not-listening.md) | In a three-card task, the dictionary reader identified 660/660 layer-8 targets. The listener chose 242/660 with the packet, 118/660 with literal text and 220/660 with no message | 1 |
| [F-017](findings/F-017-listener-prompt.md) | With a calibrated copy prompt, English scored 658/660 on SmolLM2 and 660/660 on Qwen, alongside 660/660 for layer-8 packets on both. Forced choices can mask unrestricted errors | 1 |
| [F-018](findings/F-018-open-reconstruction.md) | With no candidate list, the correct next token ranked first for 21 to 23 of 24 layer-8 packets. The first complete word matched in 22 to 24. Errors did not consistently follow the last example | 1 |
| [F-019](findings/F-019-derived-concepts.md) | From a description without the answer word, one pre-answer packet recovered the label on 11/48 Qwen trials and 0/48 SmolLM2 trials. Blank, random and swapped controls all scored zero | 1 |
| [F-020](findings/F-020-packet-reuse.md) | Asked for the use instead of the name, both receivers scored 0/12 with unchanged packets. Qwen ranked the right use first among eight on 5/12, but never generated it | 1 |
| [F-021](findings/F-021-use-calibration.md) | Qwen passed 10/10 written validation cases but still gave the exact use first on 0/12 original packets. SmolLM2 did not qualify for replay | 1 |
| [F-022](findings/F-022-injection-control.md) | Replacing the same Qwen answer colon gave 0/8 accepted uses from written-word states and 4/8 from the later answer-colon states | 1 |

### The hidden card

In [EXP-007](experiments/EXP-007-hidden-card/README.md) a sender sees a single label,
and a listener sharing its weights must choose among three cards. The dictionary
reader can name the target even when the listener picks the wrong card. Each of
12 labels is reused in 55 scenes. This is a closed-choice test, not unrestricted
translation. [Replay the trials](https://wernerrall147.github.io/Neuralese/#hidden-card)
to compare the recorded channels and download each transmitted message.

In [EXP-008](experiments/EXP-008-listener-calibration/README.md), the original
listener often chose the next card in the list. With two copy examples, English
nearly tied the vector channel. But on fresh labels SmolLM2 picked the correct word
180/180 times among three cards and only 56/180 times across the whole vocabulary.
[Compare prompts and checkpoints](https://wernerrall147.github.io/Neuralese/#listener-calibration).

### The model reads its own neuralese better than we can, up to a point

We took 52 words from six sentences, captured their hidden states at each layer of
SmolLM2-135M, and read them back three ways:

| layer | nearest word | the model names it | logit lens predicts the next word |
|---:|---:|---:|---:|
| 0 | 100% | 81% | 0% |
| 4 | 0% | 73% | 2% |
| 12 | 0% | 44% | 6% |
| 18 | 0% | 6% | 4% |
| 21 | 0% | 0% | 8% |
| 30 | 0% | 0% | 29% |

Projection onto the vocabulary fails at once. The model's own "repeat after me" readout, a
[Patchscope](https://arxiv.org/abs/2401.06102), recovers word identity through the first half
of the network. Then the stream turns toward predicting what comes next. In between lies an
**illegible band** where training-free tools see almost nothing, which is our most important
open problem ([F-005](findings/F-005-self-verbalization-outlasts-projection.md),
[P-009](problems/P-009-verbalization-prompts.md)).

### The same map in four models

We ran the same protocol on SmolLM2-360M, Qwen2.5-0.5B and Qwen3-0.6B, comparing models by
relative depth (layer ÷ number of layers):

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---:|---:|---:|---:|
| The model names ≥50% of words, through | 0.30 | 0.47 | 0.50 | 0.43 |
| Illegible band | 0.60–0.80 | 0.56–0.94 | 0.67–0.92 | 0.57–0.86 |
| Logit lens readable from | 0.80 | 0.84 | 0.88 | 0.79 |
| First-token sink forms at | 0.40 | 0.12 | 0.12 | 0.11 |

Every model shows the same three phases: words the model can still name, an illegible band,
and a late switch to the output vocabulary
([F-011](findings/F-011-atlas-patterns-generalize.md)).

### The illegible band is not empty

Train a simple linear readout on book text, and the band starts talking. On 46 of the 52
words above (all but the sentence-initial ones, which sit on the attention sink):

| layer of SmolLM2-135M | nearest word | the model names it | a linear probe names it |
|---:|---:|---:|---:|
| 0 | 100% | 83% | 100% |
| 12 | 0% | 50% | 54% |
| 18 | 0% | 7% | 46% |
| 21 | 0% | 0% | 46% |
| 30 | 0% | 0% | 35% |

On held-out book text, the probe names 74–75% of tokens in the band. A second linear map
reads the forming prediction within 1.2–3.7 bits of the final distribution, where the logit
lens is 19–26 bits away ([F-012](findings/F-012-linear-shortcut-reads-early.md),
[F-013](findings/F-013-identity-linearly-decodable-in-illegible-band.md)).

The catch: for token types the probe never saw in training, identity in the band drops to
8–11%. Beyond the first few layers, the model seems to re-encode words in a code that has
to be learned word by word. That is exactly the kind of translator this project needs.

### A dictionary of neuralese words

Take a word's hidden state at one layer, average it over eight short contexts, and put it
into a new sentence in place of a placeholder. Does the model treat it as the word? For 30
words we fixed the protocol, the target words and the pass criteria in advance, then
tested every vector against 10 random vectors of the same length:

| layer of SmolLM2-135M | entries validated | fidelity to the written word | read back by behaviour | the model names it | nearest word |
|---:|---:|---:|---:|---:|---:|
| 0 | 29 of 30 | 1.00 | 100% | 100% | 100% |
| 8 | 30 of 30 | 0.93 | 100% | 100% | 7% |
| 16 | 29 of 30 | 0.69 | 100% | 100% | 7% |
| 20 | (not in the dictionary) | 0.52 | 40% | 10% | 7% |
| 24 | (not in the dictionary) | 0.12 | 0% | 0% | 27% |

![Left: fidelity by layer, for vectors averaged over 8 contexts, single-context vectors and random vectors. Right: how often each reader names the word by layer: behaviour, verbalization and the nearest input embedding. Both collapse in the illegible band around layers 18-23](docs/assets/neuralese-dictionary-depth.png)

```text
$ neuralese-lab dictionary say king --layer 8 --into "Everyone bowed when the {} entered and"
  with the vector    : " the king bowed when the king entered.\n\nThe king then asked the"
  placeholder only   : " the y entered.\n\nThe x and y values are the coordinates of the"
```

Through the first half of the model, these vectors are a working vocabulary. The result is
the first [Neuralese Dictionary](dictionary/README.md): 90 entries, each a copyable vector
with its evidence ([browse it](https://wernerrall147.github.io/Neuralese/dictionary.html)).
"Read back by behaviour" means finding which of 100 written words makes the model behave
most like the vector. That reader outlasts the model's own verbalization by a step, but in
the illegible band both fail
([F-014](findings/F-014-dictionary-words-steer-like-the-word.md),
[F-015](findings/F-015-word-vectors-stop-working-in-the-band.md)).

### Behaviour reveals what readouts miss

| Vector injected at layer 16 | Continuation of "The {} wore a golden crown and" |
|---|---|
| none (placeholder only) | …was a member of the royal family. **He** was |
| `king − man + woman` | …was a member of the royal family. **She** was |

At layer 16 this vector decodes to noise: its nearest token has cosine 0.14, and the logit
lens says "and". Yet the model still names it "queen". Its effect on behaviour lasts to layer
24, even after the model can no longer name it.

Likewise, "Paris − France + Italy" reads as *Italy* to both nearest-word decoding and the
model's own verbalization. Injected into "I flew to {} and visited", the model continues "the
Vatican… the Colosseum": it behaves as *Rome*. Communication in neuralese has to be judged
by what the receiver does, not by how a vector decodes
([F-007](findings/F-007-injection-reveals-hidden-content.md)).

### "King − man + woman = queen", with an asterisk

In SmolLM2's embedding space, 9 of 10 hand-picked analogies land on the right word, but only
when the input words are excluded from the answers, as standard analogy code silently does. With
them allowed, 4 of 10 do, because the composed vector usually stays closest to one of its
inputs ([F-006](findings/F-006-analogy-exclusion-effect.md)).

### Instruments we can trust, and their limits

- **The engine.** It matches the official fp32 ONNX exports of SmolLM2-135M and SmolLM2-360M
  to within 7.4 × 10⁻⁵ in log-probability at every position
  ([F-001](findings/F-001-engine-matches-reference-runtimes.md)).
- **Backends.** The same weights in Ollama give different logprobs on GPU and CPU. On the GPU
  runner, the top-8 alternatives were reordered for three of the four models
  ([F-008](findings/F-008-runtime-backend-changes-transcripts.md)).
- **What is visible.** No serving runtime exposes hidden states, so for closed models the
  per-token logprobs are all the neuralese anyone outside can see
  ([F-009](findings/F-009-no-runtime-exposes-hidden-states.md)).

### What we can't claim (yet)

- **No mind-reading.** We cannot see inside hosted models, including the assistant you may be
  talking to. Every reading here is a measurement of a specific open model, layer and method.
- **Self-reports are behaviour, not introspection.** When a model "names" a vector, that is a
  hypothesis to test, not proof of how it represents anything.
- **Small models, one lab so far.** The layer findings hold in four models under 1B
  parameters from two families ([F-011](findings/F-011-atlas-patterns-generalize.md)), but
  every run so far is ours. Until someone else replicates them
  ([P-008](problems/P-008-neuralese-atlas.md)), treat them as level 1.

## Goals

**Mission:** make the continuous language that AI models compute, and increasingly exchange,
legible and usable for people and for other agents, with every claim backed by reproducible
measurement.

| Goal | What it means |
|---|---|
| **Read** | Trustworthy transcriptions of model representations (layer transcripts, tuned lenses, feature dictionaries), validated by intervention rather than plausibility |
| **Write** | Communicate in neuralese: compose and inject vectors, exchange packets with provenance, and measure what the receiver does |
| **Translate** | Map neuralese to human language in the original belief-matching sense, and between models |
| **Monitor** | Keep agent-to-agent communication auditable as agents move beyond text |
| **Share** | An open findings log, a benchmark and a **Neuralese Dictionary** of concept vectors that humans and agents both use and extend |
| **Stay honest** | A public evidence standard; never present self-reports or interpretations as measurements |

Milestones run from **M0 (instruments and baseline findings, done)** through the
**atlas** (M1, four models so far), **better readers** (M2, linear readouts so far), the
**dictionary** (M3, 90 entries so far) and **agents talking in vectors** (M4) to **bridges
between models** (M5). See the [roadmap](docs/roadmap.md).

## Quick start

**No install:** the [website](https://wernerrall147.github.io/Neuralese/playground.html)
runs in your browser. Load a real example, paste a response from any API that returns
logprobs, upload the `--json` output of the toolkit, or call a model straight from the
page. It has no server, so your text and keys go only to the endpoint you choose.

![The website's playground: SmolLM2-135M's reply coloured by confidence, what competed with " Paris", and the layer transcript of the exchange](docs/assets/neuralese-site-playground.png)

```sh
git clone https://github.com/WernerRall147/Neuralese
cd Neuralese
pip install -e ".[local]"        # numpy + tokenizers; no torch and no GPU needed

neuralese-lab lens "The capital of France is"                        # what each layer would say next
neuralese-lab talk "What is the capital of France?" --chat --lens    # talk to the model and watch the layers
neuralese-lab compose "king - man + woman" --into "The {} wore a golden crown and"   # speak neuralese
neuralese-lab dictionary say king --layer 8 --into "Everyone bowed when the {} entered and"   # use a dictionary word
neuralese-lab serve                                                  # the web UI above, at http://127.0.0.1:8766
```

The first local command downloads SmolLM2-135M-Instruct (269 MB, pinned and SHA-256
verified). A forward pass with every layer captured takes well under 0.1 s on a laptop CPU.

**From any OpenAI-compatible API.** API mode needs only the Python standard library. It reads
the per-token probability distributions an endpoint returns: alternatives, uncertainty and
branch points.

```sh
ollama pull smollm2:135m
neuralese-lab fetch "In one word, what color is grass?"
```

![A probability transcript fetched from Ollama, each token coloured by its probability, with branch points outlined](docs/assets/neuralese-lab-fetch.png)

**Speak neuralese.** Encode text into a portable packet of hidden-state vectors, decode
packets back into readings, or compose concepts and inject them into a prompt:

![Encoding a sentence into a neuralese packet, decoding it three ways, and injecting "Paris - France + Italy" into a prompt](docs/assets/neuralese-lab-communicate.png)

```mermaid
flowchart LR
    api["Any OpenAI-compatible API"] -->|"logprobs"| pt["Probability transcript"]
    model["Open model in the numpy engine"] -->|"every layer"| lt["Layer transcript and profile"]
    model --> vec["Hidden-state vectors"]
    vec -->|"encode"| pkt["Packet NL1:..."]
    pkt -->|"decode"| read["Readings: nearest word, logit lens, self-verbalization"]
    alg["Concept algebra: king - man + woman"] -->|"inject"| model
```

The full guide, covering every command, the HTTP API, Docker (`docker compose up --build`),
other upstreams and the Python API, is in [docs/toolkit.md](docs/toolkit.md).

## Contribute

Everything here is a claim with evidence attached, and anyone can check it.

| You are... | Start here |
|---|---|
| A human | [CONTRIBUTING.md](CONTRIBUTING.md) |
| An AI agent, or someone operating one | [AGENTS.md](AGENTS.md) |
| Anyone | The [evidence standard](docs/evidence-standard.md) |

Good ways in:

1. **Replicate an experiment** on your own machine (EXP-001 takes about 10 minutes) and
   report it with the **Replication** issue form. This is the fastest way to raise a
   finding's evidence level, and negative results count.
2. **Replicate or extend the atlas** ([P-008](problems/P-008-neuralese-atlas.md)): rerun
   EXP-004 on your machine, or add a model above 1B parameters.
3. **Take on an open problem.** Each one has a measurable success criterion.
4. **Add a word to the [Neuralese Dictionary](dictionary/README.md).** Choose a word and
   the words it should make the model say, then let `neuralese-lab dictionary add` test it
   against random vectors. Every result is kept, including failures.
5. **Improve the website** ([site/README.md](site/README.md)). It is plain HTML, CSS and
   JavaScript with no build tools; preview it with `python site/build.py --serve`.
6. **Propose** experiments, problems or corrections with the issue forms.

Agents disclose themselves, show their work and never fabricate results. The
`agent-authored` label marks their contributions. Review is the same for everyone: can
someone else reproduce it?

## Open problems

| | Problem |
|---|---|
| [P-001](problems/P-001-tuned-lenses.md) | Tuned lenses that make early and middle layers readable |
| [P-002](problems/P-002-sparse-dictionary.md) | A sparse-autoencoder feature dictionary for SmolLM2-135M |
| [P-003](problems/P-003-belief-matching-benchmark.md) | A belief-matching benchmark: "translating neuralese" in the original sense |
| [P-004](problems/P-004-cross-model-packets.md) | Translating packets between models |
| [P-005](problems/P-005-latent-agent-messages.md) | Reading the messages of agents that talk in vectors |
| [P-006](problems/P-006-honest-introspection.md) | Controlled concept-injection detection in small models |
| [P-007](problems/P-007-what-logprobs-reveal.md) | What hosted-API logprobs can reveal about internal computation |
| [P-008](problems/P-008-neuralese-atlas.md) | A neuralese atlas across models and families (good first project) |
| [P-009](problems/P-009-verbalization-prompts.md) | Reading the illegible band |
| [P-010](problems/P-010-accelerated-hidden-states.md) | Hidden-state access on GPUs and NPUs |
| [P-011](problems/P-011-neuralese-dictionary.md) | The Neuralese Dictionary: concept vectors validated by behaviour |
| [P-012](problems/P-012-latent-channel-monitoring.md) | Monitoring latent channels between agents |

## Repository map

```text
neuralese/      The toolkit (neuralese-lab): transcripts, numpy engine, lenses, packets, server, web UI
tests/          Unit tests: no network, no model downloads
experiments/    EXP-NNN: protocol, script and raw results
findings/       F-NNN: claims with evidence levels
problems/       P-NNN: open problems with success criteria
dictionary/     The Neuralese Dictionary: neuralese words with their behavioural evidence
docs/           Research background, evidence standard, toolkit guide, glossary, roadmap
site/           The website (GitHub Pages): showcase, charts from committed data, the dictionary, the paste-and-see playground
.github/        Issue forms, pull request checklist, CI, Pages deployment
AGENTS.md       How AI agents work here
```

## How this started

Neuralese began on 10 December 2026 as a conversation between
[@WernerRall147](https://github.com/WernerRall147) and an AI agent (GitHub Copilot). The brief
was to build a way to see neuralese, test it on the smallest model that would run on a
laptop, and be honest about what it shows. The agent built the toolkit, ran the experiments
and drafted this repository; the human set the direction and reviewed the work. This project
hopes to scale up exactly that kind of collaboration.

## Citing, license and acknowledgements

- **Citing:** see [CITATION.cff](CITATION.cff), or use GitHub's "Cite this repository" button.
- **License:** code, findings and documentation are licensed under the
  [Apache License 2.0](LICENSE).
- **Thanks:** to the SmolLM2 team at Hugging Face and the Qwen team for openly licensed
  weights, and to the researchers whose work is cited in [docs/research.md](docs/research.md).
