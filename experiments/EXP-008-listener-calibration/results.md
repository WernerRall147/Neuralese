# EXP-008: Listener calibration

## Measured

Selected `examples`. Joint calibration and validation gates: **passed**.

P(target) is conditional on the three labels. Mass is their total unrestricted probability.
Switches count scene-target pairs whose chosen word changed under cyclic rotation.

## Calibration

| Model | Prompt | Hits | Hits by position | P(target) | Mass | Below blank | Switches | Gate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| smollm2-135m | original | 35/180 | 0/60, 0/60, 35/60 | 0.20115 | 0.57637 | 117 | 52/60 |  |
| smollm2-135m | same | 50/180 | 0/60, 8/60, 42/60 | 0.27809 | 0.55391 | 100 | 49/60 |  |
| smollm2-135m | instruction | 175/180 | 59/60, 60/60, 56/60 | 0.90327 | 0.02811 | 0 | 4/60 |  |
| smollm2-135m | examples | 180/180 | 60/60, 60/60, 60/60 | 0.98420 | 0.20419 | 0 | 0/60 | pass |
| smollm2-135m | no_list | 180/180 | 60/60, 60/60, 60/60 | 0.99622 | 0.33546 | 0 | 0/60 |  |
| qwen2.5-0.5b | original | 17/180 | 0/60, 2/60, 15/60 | 0.18775 | 0.86566 | 121 | 46/60 |  |
| qwen2.5-0.5b | same | 31/180 | 0/60, 6/60, 25/60 | 0.20747 | 0.67628 | 120 | 38/60 |  |
| qwen2.5-0.5b | instruction | 173/180 | 58/60, 55/60, 60/60 | 0.75553 | 0.67109 | 0 | 5/60 |  |
| qwen2.5-0.5b | examples | 180/180 | 60/60, 60/60, 60/60 | 0.92319 | 0.80046 | 0 | 0/60 | pass |
| qwen2.5-0.5b | no_list | 180/180 | 60/60, 60/60, 60/60 | 0.99197 | 0.22302 | 0 | 0/60 |  |

## Validation

| Model | Prompt | Hits | Hits by position | P(target) | Mass | Below blank | Switches | Gate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| smollm2-135m | original | 39/180 | 4/60, 6/60, 29/60 | 0.23127 | 0.66070 | 119 | 42/60 |  |
| smollm2-135m | same | 63/180 | 10/60, 10/60, 43/60 | 0.34319 | 0.66341 | 93 | 46/60 |  |
| smollm2-135m | instruction | 175/180 | 57/60, 59/60, 59/60 | 0.89664 | 0.03776 | 0 | 2/60 |  |
| smollm2-135m | examples | 180/180 | 60/60, 60/60, 60/60 | 0.98406 | 0.33028 | 0 | 0/60 | pass |
| smollm2-135m | no_list | 180/180 | 60/60, 60/60, 60/60 | 0.99790 | 0.43013 | 0 | 0/60 |  |
| qwen2.5-0.5b | original | 32/180 | 0/60, 9/60, 23/60 | 0.23566 | 0.78267 | 126 | 47/60 |  |
| qwen2.5-0.5b | same | 37/180 | 0/60, 6/60, 31/60 | 0.22506 | 0.64203 | 119 | 40/60 |  |
| qwen2.5-0.5b | instruction | 179/180 | 59/60, 60/60, 60/60 | 0.84371 | 0.53268 | 0 | 1/60 |  |
| qwen2.5-0.5b | examples | 179/180 | 60/60, 59/60, 60/60 | 0.88961 | 0.69590 | 0 | 1/60 | pass |
| qwen2.5-0.5b | no_list | 180/180 | 60/60, 60/60, 60/60 | 0.99597 | 0.24363 | 0 | 0/60 |  |

## smollm2-135m: paired replay

| Channel | Original | Selected | Gained | Lost | Original by position | Selected by position |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| text | 118/660 | 658/660 | 540 | 0 | 4/220, 16/220, 98/220 | 218/220, 220/220, 220/220 |
| expected | 127/660 | 660/660 | 533 | 0 | 4/220, 19/220, 104/220 | 220/220, 220/220, 220/220 |
| residual | 242/660 | 660/660 | 418 | 0 | 14/220, 59/220, 169/220 | 220/220, 220/220, 220/220 |
| random | 220/660 | 192/660 | 91 | 119 | 122/220, 58/220, 40/220 | 97/220, 57/220, 38/220 |
| blank | 220/660 | 220/660 | 76 | 76 | 103/220, 63/220, 54/220 | 121/220, 66/220, 33/220 |

KL(packet || English) in bits. Prototype means a fresh same-checkpoint context mean.

| Prompt | Channel | Reader | Hits | Listener only | Mean KL | Oracle KL | Uniform KL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| original | expected | nearest | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 |
| original | expected | lens | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 |
| original | expected | prototype | 660/660 | 0 | 0.002108 | 0.002108 | 0.942326 |
| original | residual | nearest | 314/660 | 146 | 0.698384 | 0.230402 | 0.890144 |
| original | residual | lens | 251/660 | 154 | 0.821447 | 0.230402 | 0.890144 |
| original | residual | prototype | 660/660 | 0 | 0.230402 | 0.230402 | 0.890144 |
| original | random | nearest | 129/660 | 189 | 2.001233 | 1.986025 | 1.963507 |
| original | random | lens | 131/660 | 190 | 1.985138 | 1.986025 | 1.963507 |
| original | random | prototype | 152/660 | 183 | 2.053274 | 1.986025 | 1.963507 |
| examples | expected | nearest | 660/660 | 0 | 0.000259 | 0.000259 | 6.741056 |
| examples | expected | lens | 660/660 | 0 | 0.000259 | 0.000259 | 6.741056 |
| examples | expected | prototype | 660/660 | 0 | 0.000259 | 0.000259 | 6.741056 |
| examples | residual | nearest | 314/660 | 346 | 5.868798 | 0.019271 | 6.856314 |
| examples | residual | lens | 251/660 | 409 | 6.686152 | 0.019271 | 6.856314 |
| examples | residual | prototype | 660/660 | 0 | 0.019271 | 0.019271 | 6.856314 |
| examples | random | nearest | 129/660 | 171 | 5.150747 | 5.150943 | 4.960671 |
| examples | random | lens | 131/660 | 166 | 5.125629 | 5.150943 | 4.960671 |
| examples | random | prototype | 152/660 | 134 | 4.487085 | 5.150943 | 4.960671 |

## qwen2.5-0.5b: paired replay

| Channel | Original | Selected | Gained | Lost | Original by position | Selected by position |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| text | 74/660 | 660/660 | 586 | 0 | 0/220, 12/220, 62/220 | 220/220, 220/220, 220/220 |
| expected | 76/660 | 660/660 | 584 | 0 | 0/220, 13/220, 63/220 | 220/220, 220/220, 220/220 |
| residual | 322/660 | 660/660 | 338 | 0 | 57/220, 122/220, 143/220 | 220/220, 220/220, 220/220 |
| random | 242/660 | 173/660 | 104 | 173 | 129/220, 52/220, 61/220 | 52/220, 66/220, 55/220 |
| blank | 220/660 | 220/660 | 112 | 112 | 30/220, 106/220, 84/220 | 82/220, 74/220, 64/220 |

KL(packet || English) in bits. Prototype means a fresh same-checkpoint context mean.

| Prompt | Channel | Reader | Hits | Listener only | Mean KL | Oracle KL | Uniform KL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| original | expected | nearest | 660/660 | 0 | 0.000119 | 0.000119 | 0.347462 |
| original | expected | lens | 660/660 | 0 | 0.000119 | 0.000119 | 0.347462 |
| original | expected | prototype | 660/660 | 0 | 0.000119 | 0.000119 | 0.347462 |
| original | residual | nearest | 275/660 | 219 | 0.284320 | 0.302795 | 0.323484 |
| original | residual | lens | 283/660 | 203 | 0.284486 | 0.302795 | 0.323484 |
| original | residual | prototype | 660/660 | 0 | 0.302795 | 0.302795 | 0.323484 |
| original | random | nearest | 344/660 | 108 | 0.648503 | 0.714213 | 0.661969 |
| original | random | lens | 347/660 | 108 | 0.650158 | 0.714213 | 0.661969 |
| original | random | prototype | 170/660 | 169 | 0.698446 | 0.714213 | 0.661969 |
| examples | expected | nearest | 660/660 | 0 | 0.000163 | 0.000163 | 3.029438 |
| examples | expected | lens | 660/660 | 0 | 0.000163 | 0.000163 | 3.029438 |
| examples | expected | prototype | 660/660 | 0 | 0.000163 | 0.000163 | 3.029438 |
| examples | residual | nearest | 275/660 | 385 | 3.086225 | 0.087212 | 3.477802 |
| examples | residual | lens | 283/660 | 377 | 2.976898 | 0.087212 | 3.477802 |
| examples | residual | prototype | 660/660 | 0 | 0.087212 | 0.087212 | 3.477802 |
| examples | random | nearest | 344/660 | 86 | 2.356407 | 2.358430 | 2.141926 |
| examples | random | lens | 347/660 | 86 | 2.350574 | 2.358430 | 2.141926 |
| examples | random | prototype | 170/660 | 89 | 1.649135 | 2.358430 | 2.141926 |

## Provenance

```json
{
  "protocol": {
    "models": {
      "smollm2-135m": {
        "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759"
      },
      "qwen2.5-0.5b": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "fingerprint": "4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4"
      }
    },
    "calibration": [
      "apple",
      "chair",
      "glass",
      "house",
      "river",
      "stone"
    ],
    "validation": [
      "clock",
      "cloud",
      "door",
      "field",
      "light",
      "music"
    ],
    "listeners": {
      "original": "Cards: {cards}.\nThe hidden card reads {{}}.\nThe hidden card reads",
      "same": "Cards: {cards}.\nThe hidden card reads {{}}.\nThe same hidden card reads",
      "instruction": "Cards: {cards}.\nThe hidden card reads {{}}.\nRepeat the exact word on the card. Answer:",
      "examples": "Cards: {cards}.\nLabel: red\nCopy: red\nLabel: blue\nCopy: blue\nLabel: {{}}\nCopy:",
      "no_list": "The hidden card reads {{}}.\nThe hidden card reads"
    },
    "candidates": [
      "same",
      "instruction",
      "examples"
    ],
    "minimum_accuracy": 0.8,
    "minimum_per_position": 0.6666666666666666,
    "reference_contexts": [
      "The word",
      "I saw the",
      "We talked about the",
      "Here is a",
      "She said",
      "This is about the",
      "Topic:",
      "They wrote about the"
    ]
  },
  "sender_protocol": {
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
  "engines": {
    "smollm2-135m": {
      "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
      "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
      "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759",
      "model_type": "llama",
      "layers": 30,
      "d_model": 576,
      "vocab_size": 49152
    },
    "qwen2.5-0.5b": {
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
      "fingerprint": "4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4",
      "model_type": "qwen2",
      "layers": 24,
      "d_model": 896,
      "vocab_size": 151665
    }
  },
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
  "seconds_including_loads": 1897.797,
  "toolkit_commit": "adc47c6c14f8d1206dfc74d69ee7d25d19486f45",
  "original_commit": "50b4022d96abe3c84112811b122cf47e604208e8",
  "schedule_sha256": "acae5892a47d8ca1c4ad5bb9c805be4d8902510dd629475597dd4070bf633455"
}
```

[Raw trials, messages and scores](results.json)
