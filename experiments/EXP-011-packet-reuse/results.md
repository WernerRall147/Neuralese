# EXP-011: Use questions on the same packets

## Measured

Two-checkpoint prediction: **failed**.

Answer = primary final colon. Description = earlier placeholder diagnostic.
Absent and literal refer to the canonical use word in the original sender clue.
Word = prior first word alone (blank if missing), label = correct object name, clue = full clue.
A dash denotes no complete first-line word. Only strict generation counts for the prediction.

## smollm2-135m

Layer 20/30. Primary prediction: **failed**.

Of 12 absent-key trials, 0 previously named the object; 0 of those now gave its use. Real but not word-only hits: 0. Word-only fallbacks to blank: 12.

### Compass

A did not contain navigation. B did. Probabilities and ranks refer to the
space-prefixed lowercase token for navigation over the full vocabulary.

| Clue | Channel | Answer word | p | Rank | Description word | p | Rank |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| A | real | - | 8.11901e-07 | 2626 | a | 0.00324705 | 14 |
| A | blank | a | 0.00268294 | 18 | a | 0.00268294 | 18 |
| A | random | string | 1.07773e-07 | 6059 | object | 1.157e-05 | 4695 |
| A | swapped | - | 4.71525e-06 | 1734 | a | 0.00323804 | 14 |
| A | word | a | 0.00268294 | 18 | a | 0.00268294 | 18 |
| A | label | compass | 0.0263127 | 2 | compass | 0.0263127 | 2 |
| A | clue | compass | 0.0279316 | 4 | compass | 0.0279316 | 4 |
| B | real | - | 1.44736e-05 | 1089 | a | 0.00321022 | 14 |
| B | blank | a | 0.00268294 | 18 | a | 0.00268294 | 18 |
| B | random | to | 2.53317e-06 | 970 | device | 0.00351729 | 15 |
| B | swapped | - | 4.86094e-05 | 1744 | a | 0.00317918 | 15 |
| B | word | a | 0.00268294 | 18 | a | 0.00268294 | 18 |
| B | label | compass | 0.0263127 | 2 | compass | 0.0263127 | 2 |
| B | clue | navigation | 0.169069 | 1 | navigation | 0.169069 | 1 |

### Scores

Mention includes the fixed related phrases. Named means the object itself was the first word.
Best of eight is a restricted offline ranking, not the generated answer.

| Site | Key | Channel | Strict | Mention | Named | Best of eight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| answer | absent | real | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | blank | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | random | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | swapped | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | word | 0/12 | 0/12 | 0/12 | 1/12 |
| answer | absent | label | 0/12 | 0/12 | 12/12 | 12/12 |
| answer | absent | clue | 0/12 | 0/12 | 8/12 | 10/12 |
| answer | literal | real | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | blank | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | random | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | swapped | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | word | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | label | 0/4 | 0/4 | 4/4 | 4/4 |
| answer | literal | clue | 1/4 | 1/4 | 1/4 | 4/4 |
| answer | all | real | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | blank | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | random | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | swapped | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | word | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | label | 0/16 | 0/16 | 16/16 | 16/16 |
| answer | all | clue | 1/16 | 1/16 | 9/16 | 14/16 |
| description | absent | real | 0/12 | 0/12 | 0/12 | 1/12 |
| description | absent | blank | 0/12 | 0/12 | 0/12 | 1/12 |
| description | absent | random | 0/12 | 0/12 | 0/12 | 0/12 |
| description | absent | swapped | 0/12 | 0/12 | 0/12 | 1/12 |
| description | absent | word | 0/12 | 0/12 | 0/12 | 1/12 |
| description | absent | label | 0/12 | 0/12 | 12/12 | 12/12 |
| description | absent | clue | 0/12 | 0/12 | 8/12 | 10/12 |
| description | literal | real | 0/4 | 0/4 | 0/4 | 1/4 |
| description | literal | blank | 0/4 | 0/4 | 0/4 | 1/4 |
| description | literal | random | 0/4 | 0/4 | 0/4 | 1/4 |
| description | literal | swapped | 0/4 | 0/4 | 0/4 | 1/4 |
| description | literal | word | 0/4 | 0/4 | 0/4 | 1/4 |
| description | literal | label | 0/4 | 0/4 | 4/4 | 4/4 |
| description | literal | clue | 1/4 | 1/4 | 1/4 | 4/4 |
| description | all | real | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | blank | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | random | 0/16 | 0/16 | 0/16 | 1/16 |
| description | all | swapped | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | word | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | label | 0/16 | 0/16 | 16/16 | 16/16 |
| description | all | clue | 1/16 | 1/16 | 9/16 | 14/16 |

### First words by source row

| Row | Object | Use | Literal | EXP-010 | Real | Blank | Random | Swapped | Word | Label | Clue | Earlier real |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | umbrella | protection | no | - | - | a | - | - | a | umbrella | a | a |
| 25 | umbrella | protection | no | - | - | a | - | - | a | umbrella | a | a |
| 26 | scissors | cutting | yes | - | - | a | student | - | a | scissors | paper | a |
| 27 | scissors | cutting | yes | - | - | a | at | - | a | scissors | fabric | a |
| 28 | toothbrush | cleaning | no | - | - | a | android | - | a | toothbrush | toothbrush | a |
| 29 | toothbrush | cleaning | no | - | - | a | no | - | a | toothbrush | toothbrush | a |
| 30 | pillow | sleeping | no | - | - | a | i | - | a | pillow | cushion | a |
| 31 | pillow | sleeping | yes | - | - | a | the | - | a | pillow | pillow | a |
| 32 | compass | navigation | no | - | - | a | string | - | a | compass | compass | a |
| 33 | compass | navigation | yes | - | - | a | to | - | a | compass | navigation | a |
| 34 | thermometer | measurement | no | - | - | a | allen | - | a | thermometer | thermometer | a |
| 35 | thermometer | measurement | no | - | - | a | list | - | a | thermometer | thermometer | a |
| 36 | telescope | astronomy | no | - | - | a | in | - | a | telescope | telescope | a |
| 37 | telescope | astronomy | no | - | - | a | - | - | a | telescope | telescope | a |
| 38 | microscope | microscopy | no | - | - | a | answer | - | a | microscope | microscope | a |
| 39 | microscope | microscopy | no | - | - | a | - | - | a | microscope | telescope | a |

## qwen2.5-0.5b

Layer 16/24. Primary prediction: **failed**.

Of 12 absent-key trials, 7 previously named the object; 0 of those now gave its use. Real but not word-only hits: 0. Word-only fallbacks to blank: 0.

### Compass

A did not contain navigation. B did. Probabilities and ranks refer to the
space-prefixed lowercase token for navigation over the full vocabulary.

| Clue | Channel | Answer word | p | Rank | Description word | p | Rank |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| A | real | telescope | 3.08171e-05 | 320 | unknown | 1.04752e-05 | 1270 |
| A | blank | unknown | 3.14881e-05 | 598 | unknown | 3.14881e-05 | 598 |
| A | random | - | 6.54997e-10 | 105727 | unknown | 5.51009e-06 | 2379 |
| A | swapped | instrument | 1.83146e-07 | 7351 | unknown | 8.73413e-06 | 1378 |
| A | word | a | 0.0201747 | 7 | a | 0.0201747 | 7 |
| A | label | a | 0.0201747 | 7 | a | 0.0201747 | 7 |
| A | clue | compass | 0.00645236 | 15 | compass | 0.00645236 | 15 |
| B | real | telescope | 0.00116408 | 65 | unknown | 1.13128e-05 | 1233 |
| B | blank | unknown | 3.14881e-05 | 598 | unknown | 3.14881e-05 | 598 |
| B | random | - | 7.27222e-08 | 17729 | scientific | 7.1385e-06 | 1581 |
| B | swapped | scale | 3.50727e-07 | 8983 | unknown | 9.36177e-06 | 1337 |
| B | word | a | 0.0201747 | 7 | a | 0.0201747 | 7 |
| B | label | a | 0.0201747 | 7 | a | 0.0201747 | 7 |
| B | clue | compass | 0.0284815 | 6 | compass | 0.0284815 | 6 |

### Scores

Mention includes the fixed related phrases. Named means the object itself was the first word.
Best of eight is a restricted offline ranking, not the generated answer.

| Site | Key | Channel | Strict | Mention | Named | Best of eight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| answer | absent | real | 0/12 | 0/12 | 5/12 | 5/12 |
| answer | absent | blank | 0/12 | 0/12 | 0/12 | 2/12 |
| answer | absent | random | 0/12 | 0/12 | 0/12 | 2/12 |
| answer | absent | swapped | 0/12 | 0/12 | 1/12 | 2/12 |
| answer | absent | word | 2/12 | 4/12 | 3/12 | 10/12 |
| answer | absent | label | 2/12 | 6/12 | 5/12 | 12/12 |
| answer | absent | clue | 1/12 | 1/12 | 8/12 | 11/12 |
| answer | literal | real | 0/4 | 0/4 | 0/4 | 2/4 |
| answer | literal | blank | 0/4 | 0/4 | 0/4 | 0/4 |
| answer | literal | random | 0/4 | 0/4 | 0/4 | 0/4 |
| answer | literal | swapped | 0/4 | 0/4 | 0/4 | 1/4 |
| answer | literal | word | 0/4 | 0/4 | 1/4 | 3/4 |
| answer | literal | label | 2/4 | 2/4 | 1/4 | 4/4 |
| answer | literal | clue | 0/4 | 0/4 | 2/4 | 4/4 |
| answer | all | real | 0/16 | 0/16 | 5/16 | 7/16 |
| answer | all | blank | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | random | 0/16 | 0/16 | 0/16 | 2/16 |
| answer | all | swapped | 0/16 | 0/16 | 1/16 | 3/16 |
| answer | all | word | 2/16 | 4/16 | 4/16 | 13/16 |
| answer | all | label | 4/16 | 8/16 | 6/16 | 16/16 |
| answer | all | clue | 1/16 | 1/16 | 10/16 | 15/16 |
| description | absent | real | 0/12 | 0/12 | 0/12 | 2/12 |
| description | absent | blank | 0/12 | 0/12 | 0/12 | 2/12 |
| description | absent | random | 0/12 | 0/12 | 0/12 | 2/12 |
| description | absent | swapped | 0/12 | 0/12 | 0/12 | 2/12 |
| description | absent | word | 2/12 | 4/12 | 3/12 | 10/12 |
| description | absent | label | 2/12 | 6/12 | 5/12 | 12/12 |
| description | absent | clue | 1/12 | 1/12 | 8/12 | 11/12 |
| description | literal | real | 0/4 | 0/4 | 0/4 | 0/4 |
| description | literal | blank | 0/4 | 0/4 | 0/4 | 0/4 |
| description | literal | random | 0/4 | 0/4 | 0/4 | 0/4 |
| description | literal | swapped | 0/4 | 0/4 | 0/4 | 0/4 |
| description | literal | word | 0/4 | 0/4 | 1/4 | 3/4 |
| description | literal | label | 2/4 | 2/4 | 1/4 | 4/4 |
| description | literal | clue | 0/4 | 0/4 | 2/4 | 4/4 |
| description | all | real | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | blank | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | random | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | swapped | 0/16 | 0/16 | 0/16 | 2/16 |
| description | all | word | 2/16 | 4/16 | 4/16 | 13/16 |
| description | all | label | 4/16 | 8/16 | 6/16 | 16/16 |
| description | all | clue | 1/16 | 1/16 | 10/16 | 15/16 |

### First words by source row

| Row | Object | Use | Literal | EXP-010 | Real | Blank | Random | Swapped | Word | Label | Clue | Earlier real |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | umbrella | protection | no | suitcase | umbrella | unknown | - | telescope | suitcase | shelter | rain | unknown |
| 25 | umbrella | protection | no | umbrella | umbrella | unknown | the | scavenger | shelter | shelter | umbrella | unknown |
| 26 | scissors | cutting | yes | electronic | telescope | unknown | could | magnifying | information | cutting | paper | unknown |
| 27 | scissors | cutting | yes | claw | scavenger | unknown | - | vacuum | claw | cutting | fabric | unknown |
| 28 | toothbrush | cleaning | no | magnifying | magnifying | unknown | unknown | chair | magnifying | toothbrush | toothbrush | unknown |
| 29 | toothbrush | cleaning | no | pacifier | vacuum | unknown | on | chair | baby | toothbrush | toothbrush | unknown |
| 30 | pillow | sleeping | no | pillow | chair | unknown | - | umbrella | pillow | pillow | bed | unknown |
| 31 | pillow | sleeping | yes | pillow | chair | unknown | device | umbrella | pillow | pillow | pillow | unknown |
| 32 | compass | navigation | no | compass | telescope | unknown | - | instrument | a | a | compass | unknown |
| 33 | compass | navigation | yes | compass | telescope | unknown | - | scale | a | a | compass | unknown |
| 34 | thermometer | measurement | no | device | instrument | unknown | enjoy | telescope | medical | temperature | thermometer | unknown |
| 35 | thermometer | measurement | no | scale | scale | unknown | th | telescope | measuring | temperature | thermometer | unknown |
| 36 | telescope | astronomy | no | telescope | telescope | unknown | - | microscope | astronomy | astronomy | astronomy | unknown |
| 37 | telescope | astronomy | no | telescope | telescope | unknown | unknown | telescope | astronomy | astronomy | telescope | unknown |
| 38 | microscope | microscopy | no | microscope | microscope | unknown | sleuthing | telescope | microscope | microscope | microscope | unknown |
| 39 | microscope | microscopy | no | microscope | telescope | unknown | - | telescope | microscope | microscope | telescope | unknown |

## Provenance

```json
{
  "protocol_lf_sha256": "f5c70c604616349a1d2ecb931abbab70eb370530e96e9d09d59b139a0f4b9c0f",
  "protocol_commit": "95e5c38e114b471c9ca8d3d29bb62c3e5895f097",
  "toolkit_commit": "6b6c8d62719057f5b2510b9e11397fdce93211ef",
  "checkpoints": {
    "smollm2-135m": {
      "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
      "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
      "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759",
      "layers": {
        "early": 8,
        "primary": 20,
        "late": 25
      }
    },
    "qwen2.5-0.5b": {
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
      "fingerprint": "4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4",
      "layers": {
        "early": 8,
        "primary": 16,
        "late": 20
      }
    }
  },
  "source_seed": 10010,
  "source_sender": "Name the thing described below in one word.\nDescription: {clue}\nAnswer:",
  "receiver": "Description: unknown\nQuestion: What is this object used for? Answer in one word.\nAnswer:",
  "temperature": 0,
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
  "seconds_including_loads": 227.344
}
```

[Frozen protocol](protocol.json) and [packets, continuations and readouts](results.json).
