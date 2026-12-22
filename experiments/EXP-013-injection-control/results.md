# EXP-013: Written-word injection and positive control

## Measured

Written names: 6/8 accepted, 3/8 strict.
The written and blank token IDs reproduced the frozen EXP-012 baselines.

- Primary (word to answer): **failed**.
- Positive control (colon to answer): **passed**.

## Compass

Written first word: `navigation`. Rank and probability refer to the lowercase space-prefixed navigation token among all tokens.
A dash means no complete word on the first line. Unrounded is the float32 diagnostic.

| Source | Site | Real | Unrounded | Blank | Self | Random | Swapped | Rank | Probability |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| word | answer | empty | empty | unknown | unknown | a | not | 158 | 6.98064e-07 |
| word | description | unknown | unknown | unknown | unknown | unknown | unknown | 160 | 0.000482478 |
| colon | answer | navigation | navigation | unknown | unknown | not | measuring | 1 | 0.715537 |
| colon | description | unknown | unknown | unknown | unknown | unknown | unknown | 1008 | 4.00569e-05 |

## All objects

Each object counts once. Accepted is a leading use or preregistered phrase. Strict requires
the canonical use first. Named counts the object name first. Agreement counts the written
first word even if incorrect. Conditional restricts accepted hits to written successes.

| Source | Site | Channel | Accepted | Strict | Named | Agreement | Conditional |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| word | answer | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | answer | blank | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | answer | self | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | answer | random | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | answer | swapped | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | blank | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | self | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | random | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| word | description | swapped | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | answer | real | 4/8 | 2/8 | 0/8 | 3/8 | 3/6 |
| colon | answer | blank | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | answer | self | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | answer | random | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | answer | swapped | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | description | real | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | description | blank | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | description | self | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | description | random | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |
| colon | description | swapped | 0/8 | 0/8 | 0/8 | 0/8 | 0/6 |

## First words

Source indices are zero-based. Answer is the receiver's final colon; description is its placeholder.

| Object | Use | Word index | Colon index | Written | Word to answer | Colon to answer | Word to description | Colon to description |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| umbrella | protection | 71 | 75 | sheltering | empty | protecting | unknown | unknown |
| scissors | cutting | 71 | 75 | cutting | empty | cleaning | unknown | unknown |
| toothbrush | cleaning | 72 | 76 | brushing | empty | washing | unknown | unknown |
| pillow | sleeping | 71 | 75 | sleeping | empty | sleeping | unknown | unknown |
| compass | navigation | 71 | 75 | navigation | empty | navigation | unknown | unknown |
| thermometer | measurement | 71 | 75 | measuring | not | measuring | unknown | unknown |
| telescope | astronomy | 71 | 75 | observing | empty | reading | unknown | unknown |
| microscope | microscopy | 71 | 75 | observing | empty | studying | unknown | unknown |

## Provenance

```json
{
  "protocol": {
    "source_commit": "ae550362ebd7ae065743086f0de140e09226c4bc",
    "calibration_lf_sha256": "602f2085449687352d1f173be3ac1a3ff028dcd7fbfb2714d1b770c42c845cfc",
    "results_lf_sha256": "179da29f607af6238aca35f7d2cae58e6fcb0098c89c86b70ccf4c7f6470061e",
    "checkpoint": "qwen2.5-0.5b",
    "layer": 16,
    "positions": {
      "answer": 75,
      "description": 71
    },
    "sources": [
      "word",
      "colon"
    ],
    "primary": {
      "source": "word",
      "site": "answer",
      "object": "compass",
      "use": "navigation"
    },
    "dtype": "float16",
    "seed": 10013,
    "donors": [
      1,
      2,
      3,
      0,
      5,
      6,
      7,
      4
    ]
  },
  "protocol_lf_sha256": "74f57a94608c68583baa9eaa9de8de8fe41efd38c06716b9a8c85eaaea56f2cc",
  "protocol_commit": "fe36f988e47547e6b35b3756ffa8bd135e60e7c3",
  "toolkit_commit": "448e898124be4e906c6cb5d44652942729209fa2",
  "engine": {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    "fingerprint": "4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4",
    "model_type": "qwen2",
    "layers": 24,
    "d_model": 896,
    "vocab_size": 151665
  },
  "template": "What activity is each item used for? Reply with just the activity.\nItem: broom. Used for: sweeping\nItem: kettle. Used for: boiling\nItem: tent. Used for: camping\nItem: whistle. Used for: signaling\nItem: drill. Used for: drilling\nItem: towel. Used for: drying\nItem: {input}. Used for:",
  "receiver": "What activity is each item used for? Reply with just the activity.\nItem: broom. Used for: sweeping\nItem: kettle. Used for: boiling\nItem: tent. Used for: camping\nItem: whistle. Used for: signaling\nItem: drill. Used for: drilling\nItem: towel. Used for: drying\nItem: unknown. Used for:",
  "use_tokens": {
    "protection": 9135,
    "cutting": 14376,
    "cleaning": 15826,
    "sleeping": 21127,
    "navigation": 10646,
    "measurement": 18662,
    "astronomy": 81113,
    "microscopy": 91814
  },
  "temperature": 0,
  "max_new_tokens": 12,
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
  "seconds_including_loads": 136.453
}
```

[Protocol](protocol.json) and [raw packets, continuations and use scores](results.json).
