# EXP-001: Baseline measurements of neuralese in SmolLM2-135M

| | |
|---|---|
| **Question** | What can be read from, and written into, the residual stream of a small open model with training-free methods? |
| **Model** | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) @ `12fd25f7`, 30 layers, d_model 576 |
| **Methods** | Logit lens, cosine nearest input embedding, identity Patchscope verbalization, concept algebra, injection against a placeholder baseline |
| **Supports** | [F-002](../../findings/F-002-logit-lens-reads-late.md), [F-003](../../findings/F-003-projection-fails-after-layer-0.md), [F-004](../../findings/F-004-position-zero-attention-sink.md), [F-005](../../findings/F-005-self-verbalization-outlasts-projection.md), [F-006](../../findings/F-006-analogy-exclusion-effect.md), [F-007](../../findings/F-007-injection-reveals-hidden-content.md) |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete. Raw output in [`results.md`](results.md) |

## Protocol

All runs are greedy and use the engine in `neuralese/lab/`, which was validated in
[EXP-002](../EXP-002-engine-validation/README.md).

1. **Layer profile.** For one 19-token factual sentence, every residual state (layers 0–30)
   is measured with:
   - the median rank of the current token among input embeddings (cosine);
   - the median logit-lens rank of the actual next token;
   - agreement with the final layer's top-1 prediction;
   - KL divergence to the final distribution;
   - anisotropy (mean pairwise cosine, excluding position 0);
   - residual norms.
2. **Token identity across depth.** Every word token in six sentences (52 tokens) is
   encoded at each layer and read back three ways:
   - nearest input embedding;
   - verbalization by the model itself: the vector replaces a placeholder in
     `cat -> cat`, `1135 -> 1135`, `hello -> hello`, `x ->`;
   - whether the logit lens predicts the actual next token.
3. **Concept algebra.** Ten analogies are composed from input embeddings (layer 0). The
   top-1 nearest token is reported with the input words excluded and with them allowed,
   along with the model's verbalization.
4. **Injection.** Composed vectors replace the residual at the `{}` placeholder of a
   prompt. The continuation is compared with the same prompt containing only the
   placeholder token.
5. **Depth sweep.** Steps 3 and 4 are repeated at layers 0, 4, 8, 12, 16, 20 and 24. Above
   layer 0, each concept is the last-token residual of "The word <concept>".

## Run it

```sh
pip install -e ".[local]"
python experiments/EXP-001-smollm2-baseline/run.py > experiments/EXP-001-smollm2-baseline/results.md
```

It takes about 10 minutes on an 8-core laptop CPU and downloads 269 MB of weights once.
The script pins the model revision and records the weights fingerprint and software
versions in its output.

## Results

The full tables are in [`results.md`](results.md), and the claims are in the findings
listed above. In summary:

- The logit lens agrees with the final layer on at least half of the positions only from
  layer 24 of 30.
- Nearest-embedding decoding fails from layer 1. The model's own verbalization recovers
  token identity for 73% of words at layer 4 and 44% at layer 12, and for none from
  layer 21.
- Analogies score 9/10 with the input words excluded but 4/10 with them allowed.
- Injected vectors steer behaviour at layers where every static readout fails. With
  `king − man + woman` injected at layer 16, the continuation differs from the baseline
  only in its pronoun: "He was" becomes "She was".

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | AMD Ryzen AI 7 PRO 350, Windows | Python 3.11.9, numpy 2.4.6 | Original run, 2026-12-10. Reproduced identically 2026-12-11 |

Add your row with a pull request or a **Replication** issue.
