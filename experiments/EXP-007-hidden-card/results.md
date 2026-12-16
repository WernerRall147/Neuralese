# EXP-007: Hidden-card results

## Measured

220 scenes; 660 trials per channel. Chance: 220/660.

| Channel | Listener correct | Mean message bytes |
| --- | ---: | ---: |
| text | 118/660 | 5.33 |
| expected | 127/660 | 1778.67 |
| residual | 242/660 | 1787.67 |
| random | 220/660 | 1779.67 |
| blank | 220/660 | 0.00 |

KL(packet || English) in bits. Lower is closer. Listener only counts trials
where the listener chose the target but the reader did not.

| Channel | Reader | Correct | Listener only | Mean KL | Oracle KL | Uniform KL | Beats uniform |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| expected | nearest | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 | yes |
| expected | lens | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 | yes |
| expected | dictionary | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 | yes |
| residual | nearest | 314/660 | 146 | 0.698384 | 0.230402 | 0.890144 | yes |
| residual | lens | 251/660 | 154 | 0.821447 | 0.230402 | 0.890144 | yes |
| residual | dictionary | 660/660 | 0 | 0.230402 | 0.230402 | 0.890144 | yes |
| random | nearest | 129/660 | 189 | 2.001233 | 1.986025 | 1.963507 | no |
| random | lens | 131/660 | 190 | 1.985138 | 1.986025 | 1.963507 | no |
| random | dictionary | 152/660 | 183 | 2.053274 | 1.986025 | 1.963507 | no |

## Provenance

```json
{
  "toolkit_commit": "50b4022d96abe3c84112811b122cf47e604208e8",
  "engine": {
    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759",
    "model_type": "llama",
    "layers": 30,
    "d_model": 576,
    "vocab_size": 49152
  },
  "protocol": {
    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759",
    "labels": [
      "book",
      "bread",
      "car",
      "coffee",
      "computer",
      "flower",
      "garden",
      "moon",
      "mountain",
      "ocean",
      "train",
      "tree"
    ],
    "speaker_prefix": "The hidden card reads",
    "speaker_suffix": ".\nThe hidden card reads",
    "listener": "Cards: {cards}.\nThe hidden card reads {{}}.\nThe hidden card reads",
    "placeholder": " x",
    "layer": 8,
    "dtype": "float16",
    "seed": 714
  },
  "protocol_sha256": "a9fee2fdbdd4637b1c679dc63146ee23e11819daf7f08dc99a7aaa8c7241805f",
  "dictionary_sha256": "078b9dc64efd40d12e9d031f8ea5db4d5120692590db3db7ed4a56dc4bd54e11",
  "python": "3.11.9",
  "numpy": "2.4.6",
  "tokenizers": "0.23.3",
  "platform": "Windows-10-10.0.26300-SP0",
  "cpu": "AMD64 Family 26 Model 96 Stepping 0, AuthenticAMD",
  "logical_cpus": 16,
  "threads": {
    "OPENBLAS_NUM_THREADS": "8",
    "OMP_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8"
  },
  "seconds_excluding_load": 270.408
}
```

[All trials and wire messages](results.json)
