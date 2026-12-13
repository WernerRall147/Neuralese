# EXP-005: Linear readouts through the illegible band

| | |
|---|---|
| **Question** | Is the illegible band ([F-005](../../findings/F-005-self-verbalization-outlasts-projection.md)) empty, or only unreadable by training-free tools? Can closed-form linear maps read the next-token prediction earlier than the logit lens, and the current token where projection and verbalization fail? |
| **Model** | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) @ `12fd25f7`, 30 layers, d_model 576 |
| **Methods** | Per-layer ridge regression in closed form: a linear shortcut to the final layer, identity and previous-token probes, and a permuted-vocabulary control probe. Compared with the logit lens, the nearest input embedding and the model's own verbalization |
| **Data** | *Alice's Adventures in Wonderland* (Project Gutenberg #11) to fit and test; *The Adventures of Sherlock Holmes* (#1661) as out-of-domain text. Downloaded at run time and not committed |
| **Supports** | [F-012](../../findings/F-012-linear-shortcut-reads-early.md), [F-013](../../findings/F-013-identity-linearly-decodable-in-illegible-band.md) |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete. Raw output in [`results.md`](results.md) and [`results.json`](results.json) |

## Protocol

1. **Text.** Both books are downloaded, stripped of the Project Gutenberg header and
   footer, and unwrapped into paragraphs. The script records the SHA-256 of each download
   and of the cleaned text. The text is tokenized without special tokens and cut into
   128-token chunks. Each chunk runs on its own, and position 0, the attention sink
   ([F-004](../../findings/F-004-position-zero-attention-sink.md)), is dropped everywhere.
2. **Splits.**
   - The first 80% of Alice's chunks are for fitting; every tenth of them is a validation
     chunk.
   - The last 20%, later chapters, are the held-out test.
   - The out-of-domain test is the same number of Sherlock chunks, starting at chunk 10 to
     skip the table of contents.
3. **Inputs and targets.** The input is the residual state at layer *l* (0–30), scaled to
   unit root-mean-square. Every readout here ignores vector scale. Four targets are fitted
   at every layer:
   - **shortcut:** the final residual state, read through the final norm and the
     unembedding ([Din et al., 2024](https://arxiv.org/abs/2303.09435));
   - **identity:** the input embedding (unit length) of the current token;
   - **previous token:** the input embedding of the previous token;
   - **control:** the input embedding of π(current token), where π is a fixed random
     permutation of the vocabulary (seed 0). This is a control task in the sense of
     [Hewitt and Liang (2019)](https://arxiv.org/abs/1909.03368).
4. **Fitting.** Affine ridge regression in closed form, from float64 Gram matrices and one
   eigendecomposition per layer. The ridge strength is chosen per layer and target from
   10⁻⁴, 10⁻³, 10⁻², 10⁻¹ and 1 times the mean input variance, by mean squared error on
   the validation chunks. The map is then refitted on all training chunks.
5. **Evaluation**, on the held-out and out-of-domain chunks:
   - **prediction:** top-1 agreement with the final layer, KL divergence from the final
     distribution (bits), and next-token accuracy, for the logit lens and the shortcut;
   - **identity:** the cosine nearest neighbour over the full vocabulary, for the raw state
     (F-003's readout) and for each probe. It is scored on all tokens, on word tokens, and
     on tokens whose type never occurs in the training chunks.
6. **Same tokens as EXP-001.** The identity probe, the nearest embedding and EXP-001's
   identity-prompt verbalization read the 46 word tokens at positions 1 and later of
   EXP-001's six sentences, at every layer.

**Why a control probe.** A linear map has 576 × 576 weights, enough to memorize an
arbitrary mapping for hundreds of frequent token types. The control target is arbitrary,
so the control probe can only succeed by memorizing types. Its accuracy shows how much of
the identity probe's success memorization alone could explain. On token types that never
occur in training, memorization is impossible: identity-probe accuracy there must come
from structure in the representation.

## Run it

```sh
pip install -e ".[local]"
python experiments/EXP-005-linear-readouts/run.py --json experiments/EXP-005-linear-readouts/results.json > experiments/EXP-005-linear-readouts/results.md
python experiments/EXP-005-linear-readouts/unseen_types.py > experiments/EXP-005-linear-readouts/unseen-types.md
```

It downloads 0.8 MB of text once and took 43 minutes on 4 BLAS threads, partly alongside
other runs. Most of the time goes to reading 120 test chunks at 31 layers through the
49,152-token vocabulary. Progress goes to stderr. `--layers` restricts the layers and
`--limit` the number of Alice chunks, for quick checks; `--model` and `--revision` run the
same protocol on another `llama`, `qwen2` or `qwen3` checkpoint. `unseen_types.py`
(seconds, tokenizer only) breaks down the held-out tokens whose type never occurs in
training.

## Results

The full tables are in [`results.md`](results.md), every number is in
[`results.json`](results.json), and the claims are in
[F-012](../../findings/F-012-linear-shortcut-reads-early.md) and
[F-013](../../findings/F-013-identity-linearly-decodable-in-illegible-band.md). On 7,620
held-out positions:

| layer | logit lens KL (bits) | shortcut KL (bits) | logit lens agrees with final | shortcut agrees | nearest embedding | identity probe | control probe | identity probe, unseen types |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.69 | 3.73 | 8% | 31% | 1% | 100% | 76% | 98% |
| 6 | 21.23 | 3.02 | 5% | 35% | 0% | 89% | 66% | 39% |
| 12 | 24.86 | 2.57 | 12% | 38% | 0% | 80% | 59% | 14% |
| 18 | 25.53 | 2.11 | 14% | 41% | 0% | 75% | 54% | 8% |
| 23 | 18.57 | 1.19 | 28% | 54% | 2% | 74% | 56% | 11% |
| 28 | 5.02 | 0.35 | 50% | 76% | 2% | 60% | 46% | 2% |

- **The prediction.** A linear map from each layer to the final layer stays within
  1.2–3.7 bits of the final distribution at layers 1–23, where the logit lens is
  18.6–25.8 bits away. It agrees with the final top-1 from layer 22, the logit lens from
  layer 28. Most of the decision still forms late: 28% agreement at layer 0, 41% at
  layer 18, 80% at layer 29.
- **The current token.** In the illegible band (layers 18–23), the identity probe names
  74–75% of tokens, and 41–48% of EXP-001's own words at layers 18–24, where the model's
  verbalization names 0–7%.
- **Memorization.** The control probe names 54–56% in the band, so about 20 points of the
  identity probe's accuracy there cannot come from memorizing types alone. On the 523
  positions with token types unseen in training, identity falls to 8–11% in the band,
  while the control stays at 0% at every layer.
- **Out of domain** (*Sherlock Holmes*), every pattern holds, with identity 10 points lower:
  64–65% in the band.

## Caveats

- One model. The protocol runs on the atlas models, but they have not been probed yet.
- The maps are fitted by mean squared error on RMS-normalized states, not trained against
  the final distribution, so they are a lower bound on what a tuned lens can read.
- The verbalization comparison uses 46 tokens, and the identity probe was fitted on
  Victorian fiction.

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | AMD Ryzen AI 7 PRO 350, Windows | Python 3.11.9, numpy 2.4.6 | Original run, 2026-12-11 |

Add your row with a pull request or a **Replication** issue.
