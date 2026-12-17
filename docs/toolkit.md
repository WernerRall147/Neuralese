# Toolkit guide: `neuralese-lab`

The toolkit captures neuralese two ways and keeps them separate:

| Mode | Needs | What it reads |
|---|---|---|
| **API mode** | Python 3.11+ standard library | Per-token probability distributions (`logprobs`) from any OpenAI-compatible or Ollama endpoint |
| **Local mode** | `pip install -e ".[local]"` (numpy and tokenizers; no torch or GPU) | Every residual-stream state of a small open model, run by the lab's own numpy engine |
| **Browser** | Nothing: the [website](https://wernerrall147.github.io/Neuralese/playground.html) | API mode's transcripts, computed in the page, plus the `--json` output of both modes |

Every reading is a model-specific measurement, not a literal thought. See the
[evidence standard](evidence-standard.md).

## In your browser

The website's [playground](https://wernerrall147.github.io/Neuralese/playground.html)
runs API mode's analysis in JavaScript. [`tests/test_site.py`](../tests/test_site.py)
checks that it gives the same results as `neuralese-lab parse`. In the playground you can:

- open real examples of every output type;
- paste or upload a response with logprobs, a file saved with `fetch --save`, or the
  `--json` output of `fetch`, `parse`, `talk`, `lens` or `profile`. That output is pure
  ASCII, so files saved with `>` upload cleanly on any platform;
- call an endpoint from the page, then download the evidence as a `neuralese-fetch/1` file
  that `neuralese-lab parse` reads.

Browsers only let a page call endpoints that allow it (CORS):

- **Ollama** trusts only local origins by default. Set
  `OLLAMA_ORIGINS=https://wernerrall147.github.io` and restart Ollama; the playground shows
  the commands for each platform. Chromium-based browsers may also ask before letting the
  page reach your computer.
- **OpenAI's API** accepted the site's CORS preflight request when tested on 2026-12-12.

API keys stay in the page's memory and go only to the endpoint you choose. The site itself
has no server. See [`site/README.md`](../site/README.md) for how it is built.

### Replay a recorded message

The [hidden-card replay](https://wernerrall147.github.io/Neuralese/#hidden-card)
uses committed measurements, with no API key or model download. Select a trial and
switch between the English label, expected embedding, residual, random vector and
blank. With **All trials** selected, the trace ID stays the same across channels.
The listener's choice and the observers' guesses are different measurements.

Expand **Transmitted packet** to download the message envelope. Its `payload` is
the exact compact `NL1:` string; pass that field, not the entire envelope, to
`neuralese-lab decode` with matching weights. The blank control has no message.
The [trial format](../experiments/EXP-007-hidden-card/README.md#replay-format)
explains how to look up the corresponding raw measurements.

The [listener comparison](https://wernerrall147.github.io/Neuralese/#listener-calibration)
shows what changed when the listener prompt changed. Switch checkpoints to compare
the same task, not the same vectors. The replay uses 660 trials per channel. The
exploratory check scores the same 180 fresh-label trials twice: once among the
three cards and once against the entire vocabulary.

### Compare receivers without an answer list

The [word recovery replay](https://wernerrall147.github.io/Neuralese/reconstruction.html)
loads the recorded [EXP-009 responses](../experiments/EXP-009-open-reconstruction/results.json).
The target selector is for browsing the archive, not an answer list shown to the
model. For an example chosen after scoring, keep SmolLM2, the card sender and
`airport` fixed. Change **Direct instruction** to **red then blue**. The same
layer-8 packet elicited `Airport` in the first condition and `blue` in the second.
The former counts as a recovered word but not an exact lowercase token.

The comparison table shows all five channels. The packet menu downloads a residual,
expected embedding or random control. A Qwen packet needs the matching Qwen weights;
matching vector length alone is not sufficient. See [F-018](../findings/F-018-open-reconstruction.md)
for the calibration, demonstration swaps and limits.

## Install

```sh
git clone https://github.com/WernerRall147/Neuralese
cd Neuralese
pip install -e ".[local]"      # or: pip install -e .   (API mode only)
```

`python -m neuralese.lab` works without installing, from the repository root.

## API mode: probability transcripts

```sh
ollama pull smollm2:135m
neuralese-lab fetch "In one word, what color is grass?"
```

```text
Probability transcript: smollm2:135m (openai-chat, 6 tokens)
perplexity 2.48 | mean entropy >= 1.58 bits | visible mass 73% | branch points 2

    #  token                  p  H>=bits  alternatives
*   0  "The"               0.16     1.97  "That" 0.13  "I" 0.09  "G" 0.04
    1  " color"            0.56     1.73  " answer" 0.21  " most" 0.03  " word" 0.02
  ...
*   5  " a"                0.13     1.95  " green" 0.11  " usually" 0.09  " not" 0.05

* branch point. Superposition text ({chosen|alternatives} where the model was torn):
{The|That|I|G} color of grass is{ a| green| usually| not}
```

`--save evidence.json` keeps the raw response, and `neuralese-lab parse evidence.json`
transcribes it again later. `parse` also accepts any saved OpenAI chat, OpenAI legacy
completions or Ollama response that contains logprobs.

### Upstreams

`fetch` and `serve` speak OpenAI chat completions with `logprobs` and `top_logprobs` (at
most 20). `--style ollama-generate` sends raw prompts to Ollama's native API.

| Upstream | Example |
|---|---|
| Ollama (default) | `--base-url http://127.0.0.1:11434/v1 --model smollm2:135m` |
| Docker Model Runner | `docker desktop enable model-runner --tcp 12434`, `docker model pull ai/smollm2:135m-f16`, then `--base-url http://localhost:12434/engines/v1 --model ai/smollm2:135m-f16` |
| OpenAI | `--base-url https://api.openai.com/v1 --model gpt-4o-mini --api-key-env OPENAI_API_KEY` |
| Azure OpenAI | `--base-url https://<resource>.openai.azure.com/openai/v1 --model <deployment> --api-key-env AZURE_OPENAI_API_KEY --key-header api-key` |
| llama.cpp, vLLM | their OpenAI-compatible `/v1` base URL |

Rules for API keys and endpoints:

- API keys are read only from an environment variable you name.
- Keys are sent only over HTTPS or to loopback, and are never saved.
- Redirects are refused.
- Reasoning models return no logprobs; the upstream's HTTP error is shown as is.

If Ollama answers `model runner has unexpectedly stopped`, its model runner crashed. On the
reference laptop this happened on both its GPU and CPU runners
([F-009](../findings/F-009-no-runtime-exposes-hidden-states.md)); retrying usually works,
and `ollama stop <model>` resets it.

For logprobs closest to the fp32 reference, use Ollama's CPU runner. Its numbers are within
0.008 nats of the reference, against up to 0.204 on the GPU runner
([F-008](../findings/F-008-runtime-backend-changes-transcripts.md)):

```sh
printf 'FROM smollm2:135m\nPARAMETER num_gpu 0\n' > Modelfile.cpu   # PowerShell: "FROM smollm2:135m`nPARAMETER num_gpu 0" | Set-Content Modelfile.cpu
ollama create smollm2-cpu -f Modelfile.cpu
```

Record which backend you used.

## Local mode: layer transcripts

```sh
neuralese-lab lens "The capital of France is" --stride 5
```

```text
layer | The              |  capital         |  of              |  France          |  is
   30 | \n          0.04 |  of         0.35 |  the        0.19 | ,           0.32 |  Paris      0.47
   25 |  a          0.03 |  of         0.51 |  the        0.97 | ,           0.94 |  the        0.46
   20 |  a          0.03 | ,           0.72 | " "         0.94 | ,           0.83 | " "         0.94
    5 | ,           0.42 | ,           0.91 | ,           0.32 | -           0.76 | .           0.29
    0 | The         1.00 |  capital    1.00 |  of         1.00 | <filename>  1.00 |  is         1.00
converges at layer: 30 25 23 30 30
```

Each cell shows what the model would predict next if it stopped at that layer. In this
model, " Paris" appears only in the last layers; early layers read as punctuation
([F-002](../findings/F-002-logit-lens-reads-late.md)).

The first run downloads SmolLM2-135M-Instruct (269 MB). Downloads are:

- pinned to a commit;
- verified against the hub's SHA-256 (weights) and git SHA-1 (small files);
- cached in `~/.cache/neuralese` (override with `NEURALESE_CACHE`).

`HF_TOKEN` is sent only to the hub host, never to download CDNs. `--model` also accepts a
local directory.

## Communicating in neuralese

| Direction | Command | What happens |
|---|---|---|
| Text → neuralese | `encode "text" --layer 4` | Captures the residual vectors one layer writes for the text, as a portable packet (`NL1:…` string or JSON) |
| Neuralese → text | `decode NL1:…` | Three readings per vector: nearest input embedding, logit lens, and a Patchscopes-style verbalization in which the model says what the vector is |
| Speak it directly | `compose "Paris - France + Italy" --into "I flew to {} and visited"` | Builds a vector by concept algebra and injects it into a prompt, compared with a placeholder-only baseline |
| Use a dictionary word | `dictionary say king --layer 8 --into "Everyone bowed when the {} entered and"` | Injects a tested word from the [Neuralese Dictionary](../dictionary/README.md), next to what the placeholder alone and the written word produce |

```text
$ neuralese-lab compose "king - man + woman" --into "The {} wore a golden crown and"
nearest tokens, inputs excluded: " queen" 0.72  " Queen" 0.63  " princess" 0.62 ...
verbalized by the model       : "queen"
Injected into "The {} wore a golden crown and" at layer 0:
  with vector      : " a golden crown of jewels, and was a queen of the land. She was"
  placeholder only : " was a member of the royal family. He was a skilled warrior and had fought"
```

Packets (`neuralese-packet/1`) carry:

- the vectors, as float16, or float32 when values exceed the float16 range;
- the model name and layer;
- a SHA-256 fingerprint of the weights.

Decoding refuses vectors from different weights unless you pass `--allow-mismatch`. The
compact form is about 1.5 kB per token for SmolLM2. Expressions accept coefficients and
quoted phrases, for example `0.5*"new york" - city`, and are parsed, never evaluated as code.

### The Neuralese Dictionary

[`dictionary/`](../dictionary/README.md) holds neuralese words that have been tested. Each
entry is a word's vector at one layer, averaged over 8 contexts, with its evidence:
- target words that rise against random vectors of the same norm;
- specificity among all entries;
- fidelity to the written word;
- the word it behaves like, among 100 candidates.

```sh
neuralese-lab dictionary list --layer 8              # stdlib: browse entries and evidence
neuralese-lab dictionary show ocean --layer 8        # stdlib: one entry, with its NL1: packet
neuralese-lab dictionary say king --layer 8 --into "Everyone bowed when the {} entered and"
neuralese-lab dictionary add volcano --layer 8 --targets lava,erupt,ash,eruption,crater \
    --gloss "a mountain that erupts" --contributor your-name --kind human
neuralese-lab dictionary verify ocean                # rebuild entries and check they reproduce
```

`say` puts the vector in place of the placeholder " x" in your sentence (the slot must
follow a space). It shows three continuations: with the vector, with the placeholder alone,
and with the word written there. `add` and `verify` take a few minutes. Their decoding step
compares the vector's behaviour with 100 written words, about 0.4 GB of next-token
distributions.

## Commands

| Command | Needs | Purpose |
|---|---|---|
| `fetch PROMPT` | stdlib | Ask an endpoint and show its probability transcript (`--save` keeps the raw evidence) |
| `parse FILE` | stdlib | Transcribe a saved response that contains logprobs |
| `lens TEXT` | local | Layer transcript (logit lens), with the convergence layer per token |
| `profile TEXT` | local | Per-layer token identity, next-token rank, KL to final, norms and anisotropy |
| `talk PROMPT` | local | Generate locally and show the reply's probability transcript (`--lens` adds the layer transcript) |
| `encode` / `decode` | local | Write and read neuralese packets |
| `compose EXPR` | local | Concept algebra, with optional `--into` injection |
| `dictionary list` / `show` | stdlib | Browse the [Neuralese Dictionary](../dictionary/README.md) and its evidence |
| `dictionary say` / `add` / `verify` | local | Speak an entry in a sentence, add and test a new word, or check that entries reproduce |
| `verify` | local and Ollama | Cross-check the engine against Ollama serving the same weights |
| `models` | stdlib | Recommended small models and the local cache |
| `serve` | stdlib (+ local) | Loopback HTTP API and web UI; `--no-local` for API mode only |

Every command accepts `--json`. Run `neuralese-lab <command> --help` for options.

## Web UI and HTTP API

`neuralese-lab serve` binds to `127.0.0.1:8766` and prints a bearer token. Open the address
and paste the token. Set `NEURALESE_LAB_TOKEN` to reuse a token (at least 24 ASCII
characters without whitespace).

| Endpoint | Body | Result |
|---|---|---|
| `GET /api/lab/info` | | Loaded local model, configured upstream |
| `POST /api/lab/fetch` | `{"prompt", "max_tokens"?, "top_logprobs"?, "temperature"?, "system"?, "model"?}` | Probability transcript plus the raw response |
| `POST /api/lab/parse` | `{"response": {...}}` | Probability transcript of a saved response |
| `POST /api/lab/lens` | `{"text", "top_k"?}` | Layer transcript |
| `POST /api/lab/profile` | `{"text"}` | Layer profile |
| `POST /api/lab/talk` | `{"prompt", "chat"?, "max_tokens"?, "lens"?}` | Local generation with transcripts |
| `POST /api/lab/encode` | `{"text", "layer"?, "dtype"?}` | Packet as JSON plus the compact `NL1:` string |
| `POST /api/lab/decode` | `{"packet", "verbalize"?, "allow_mismatch"?}` | Readings per vector (409 on a fingerprint mismatch) |
| `POST /api/lab/compose` | `{"expression", "layer"?, "into"?}` | Composed vector readout and optional injection |

```sh
curl -s http://127.0.0.1:8766/api/lab/lens -H "Authorization: Bearer $NEURALESE_LAB_TOKEN" \
  -H "Content-Type: application/json" -d '{"text": "The capital of France is"}'
```

The server's security posture:

- it binds to loopback by default and checks Host and Origin headers;
- request bodies are strict JSON of at most 1 MiB;
- it logs no requests and stores nothing;
- the upstream URL and API key are fixed at startup, so requests cannot point the server at
  other hosts.

**Do not expose it through port forwarding, tunnels or proxies.**

## Docker

```sh
docker compose up --build        # then: docker compose logs lab   (prints the token)
```

The container serves the lab API on `127.0.0.1:8766`, uses Ollama on the host as the
upstream, and keeps the model cache in a named volume. If your network blocks
`files.pythonhosted.org`, set `PIP_INDEX_URL` to your package mirror before building.

## Supported models and speed

The engine implements `llama`, `qwen2` and `qwen3` safetensors checkpoints in about 300
lines of numpy. It captures and patches every residual-stream state.

| Model | Download | Validation |
|---|---:|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (default) | 0.27 GB | Official fp32 ONNX export and Ollama ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 0.72 GB | Official fp32 ONNX export and Ollama ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)) |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.99 GB | Ollama F16 ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)) |
| `Qwen/Qwen3-0.6B` | 1.5 GB | Ollama F16 ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)) |

On an 8-core laptop CPU, SmolLM2-135M runs a 9-token forward pass, with every state
captured, in 48–74 ms ([F-010](../findings/F-010-blas-threads.md)). The CLI caps BLAS
threads at min(8, logical CPUs ÷ 2), because OpenBLAS's default oversubscription was about
9× slower. Set `OPENBLAS_NUM_THREADS` to override it; 4 threads was fastest on the
reference laptop.

## Python API

For experiments, the building blocks are:

```python
from neuralese.lab.cli import configure_threads, load_engine
configure_threads()                      # before numpy is imported
from neuralese.lab import communicate, lens

engine = load_engine("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")
ids, states = lens.capture(engine, "The capital of France is")   # [layers + 1, tokens, d_model]
out = engine.forward(ids, patches={12: {3: (states[12][3] * 2, "replace")}}, logits="all")
result = communicate.compose(engine, "king - man + woman", layer=8, into="The {} wore a crown and")
```

Other useful functions:

- `lens.layer_transcript`, `lens.layer_profile`;
- `communicate.verbalize`, `communicate.encode`, `communicate.decode`, `communicate.inject`;
- `behaviour.Templates`, `behaviour.evaluate`, `behaviour.Vocabulary`: inject vectors into
  sentences and measure lift, fidelity and behavioural decoding;
- `dictionary.load`, `dictionary.find`, `dictionary.vector`, `dictionary.build_entry`;
- `transcript.normalize`, `transcript.analyze`;
- `client.build_request`, `client.fetch`.
