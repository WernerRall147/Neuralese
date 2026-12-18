# EXP-012: Written calibration and frozen packet replay

## Measured

Joint prediction: **failed**.

Accepted means a leading use or fixed phrase. Strict means the exact first word.
Only the selected prompt saw validation. A failed gate means no packet inference.

## smollm2-135m

Selected: `pairs`. Written gate: **failed**.

| Prompt | Selection | Strict | Validation | Strict |
| --- | ---: | ---: | ---: | ---: |
| original | 0/10 | 0/10 | - | - |
| pairs | 8/10 | 5/10 | 7/10 | 7/10 |
| purpose | 1/10 | 0/10 | - | - |
| question | 6/10 | 5/10 | - | - |
| activity | 7/10 | 6/10 | - | - |
| plain | 0/10 | 0/10 | - | - |

Frozen packet prompt:

```text
Match each object to its main use in one word.
Object: broom
Use: sweeping
Object: kettle
Use: boiling
Object: tent
Use: camping
Object: whistle
Use: signaling
Object: drill
Use: drilling
Object: towel
Use: drying
Object: unknown
Use:
```

**Not run:** written gate failed.

## qwen2.5-0.5b

Selected: `activity`. Written gate: **passed**.

| Prompt | Selection | Strict | Validation | Strict |
| --- | ---: | ---: | ---: | ---: |
| original | 1/10 | 0/10 | - | - |
| pairs | 7/10 | 5/10 | - | - |
| purpose | 4/10 | 3/10 | - | - |
| question | 7/10 | 4/10 | - | - |
| activity | 10/10 | 7/10 | 10/10 | 7/10 |
| plain | 0/10 | 0/10 | - | - |

Frozen packet prompt:

```text
What activity is each item used for? Reply with just the activity.
Item: broom. Used for: sweeping
Item: kettle. Used for: boiling
Item: tent. Used for: camping
Item: whistle. Used for: signaling
Item: drill. Used for: drilling
Item: towel. Used for: drying
Item: unknown. Used for:
```

Layer 16/24. Transfer prediction: **failed**. Primary strict gain: +0 hits.

Distinct written study names: 6/8 accepted, 3/8 strict.
Primary packet hits among written successes: 0/8 accepted, 0/2 strict.
Previously named correctly: 7/12; strict switches to use: 0. Word-only fallbacks: 0.

### Primary comparison

Only clues without their canonical use word. Both columns are strict.

| Channel | EXP-011 | Frozen receiver |
| --- | ---: | ---: |
| real | 0/12 | 0/12 |
| blank | 0/12 | 0/12 |
| random | 0/12 | 0/12 |
| swapped | 0/12 | 0/12 |
| word | 2/12 | 2/12 |
| label | 2/12 | 2/12 |
| clue | 1/12 | 3/12 |

### Recorded first words

A dash denotes no complete word on line one. Earlier is the diagnostic placeholder intervention.

| Row | Object | Use | Literal | Old name | Real | Blank | Random | Swapped | Word | Label | Clue | Earlier |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | umbrella | protection | no | suitcase | tent | unknown | each | broom | packing | sheltering | shelter | unknown |
| 25 | umbrella | protection | no | umbrella | tent | unknown | not | broom | sheltering | sheltering | covering | unknown |
| 26 | scissors | cutting | yes | electronic | broom | unknown | beating | mop | storing | cutting | cutting | unknown |
| 27 | scissors | cutting | yes | claw | broom | unknown | - | mop | catching | cutting | cutting | unknown |
| 28 | toothbrush | cleaning | no | magnifying | mop | unknown | of | blanket | looking | brushing | cleaning | unknown |
| 29 | toothbrush | cleaning | no | pacifier | mop | unknown | sipping | pillow | soothing | brushing | brushing | unknown |
| 30 | pillow | sleeping | no | pillow | blanket | unknown | - | tent | sleeping | sleeping | sleeping | unknown |
| 31 | pillow | sleeping | yes | pillow | pillow | unknown | unknown | tent | sleeping | sleeping | sleeping | unknown |
| 32 | compass | navigation | no | compass | radio | unknown | - | thermometer | navigation | navigation | navigation | unknown |
| 33 | compass | navigation | yes | compass | broom | unknown | by | thermometer | navigation | navigation | navigation | unknown |
| 34 | thermometer | measurement | no | device | thermometer | unknown | being | radio | controlling | measuring | cooking | unknown |
| 35 | thermometer | measurement | no | scale | thermometer | unknown | not | umbrella | measuring | measuring | measuring | unknown |
| 36 | telescope | astronomy | no | telescope | radio | unknown | i | broom | observing | observing | observing | unknown |
| 37 | telescope | astronomy | no | telescope | umbrella | unknown | to | radio | observing | observing | observing | unknown |
| 38 | microscope | microscopy | no | microscope | broom | unknown | sweeping | radio | observing | observing | observing | unknown |
| 39 | microscope | microscopy | no | microscope | radio | unknown | - | broom | observing | observing | medical | unknown |

### Real packets by site

Best of eight is offline ranking, not generation.

| Site | Key | Strict | Mention | Named | Best of eight |
| --- | --- | ---: | ---: | ---: | ---: |
| answer | absent | 0/12 | 2/12 | 2/12 | 7/12 |
| answer | literal | 0/4 | 1/4 | 1/4 | 2/4 |
| answer | all | 0/16 | 3/16 | 3/16 | 9/16 |
| description | absent | 0/12 | 0/12 | 0/12 | 2/12 |
| description | literal | 0/4 | 0/4 | 0/4 | 0/4 |
| description | all | 0/16 | 0/16 | 0/16 | 2/16 |

## Provenance

```json
{
  "protocol_lf_sha256": "2205912752aecba0fd2911e2c753457c10d3aaf35683339e860cbaf44f00df96",
  "protocol_commit": "8112b0ca2d7f0e5843786096e825c9f4301fd48c",
  "toolkit_commit": "507ca2cf2d713ca64348d16cc1a1648f15d95efe",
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
  "seconds_including_loads": 189.765,
  "calibration_lf_sha256": "602f2085449687352d1f173be3ac1a3ff028dcd7fbfb2714d1b770c42c845cfc",
  "calibration_commit": "efb5bc050d999ff33b4efac33208d3dac3365104",
  "source_sender": "Name the thing described below in one word.\nDescription: {clue}\nAnswer:",
  "source_seed": 10010
}
```

[Written runs](calibration.json), [protocol](protocol.json) and [replay evidence](results.json).
