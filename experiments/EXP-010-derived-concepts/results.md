# EXP-010: Derived concept results

## Measured

Two-checkpoint prediction: **failed**.

Strict hits count the first complete word. Both counts concepts solved for both clues.
Article allows one leading article. Shared hits use the direct-clue successes as denominator.
The direct and blank baselines are reused at every depth.

## smollm2-135m

Primary criterion: **failed**.

| Depth | Layer | Channel | Strict | Both | Article | Shared hits |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| primary | 20 | direct | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | real | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | blank | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | random | 0/48 | 0/24 | 0/48 | n/a |
| primary | 20 | swapped | 0/48 | 0/24 | 0/48 | n/a |
| early | 8 | direct | 0/48 | 0/24 | 0/48 | n/a |
| early | 8 | real | 0/48 | 0/24 | 0/48 | n/a |
| early | 8 | blank | 0/48 | 0/24 | 0/48 | n/a |
| early | 8 | random | 0/48 | 0/24 | 0/48 | n/a |
| early | 8 | swapped | 0/48 | 0/24 | 0/48 | n/a |
| late | 25 | direct | 0/48 | 0/24 | 0/48 | n/a |
| late | 25 | real | 0/48 | 0/24 | 0/48 | n/a |
| late | 25 | blank | 0/48 | 0/24 | 0/48 | n/a |
| late | 25 | random | 0/48 | 0/24 | 0/48 | n/a |
| late | 25 | swapped | 0/48 | 0/24 | 0/48 | n/a |

### All primary trials

A and B follow the clue order in protocol.json. A dash means no complete word on the first line.

| Key | Clue | Direct | Real | Swapped | Random | Blank |
| --- | --- | --- | --- | --- | --- | --- |
| banana | A | - | - | - | - | - |
| banana | B | - | - | - | - | - |
| carrot | A | - | - | - | andrew | - |
| carrot | B | - | - | - | - | - |
| onion | A | - | - | - | - | - |
| onion | B | - | - | - | the | - |
| watermelon | A | - | - | - | - | - |
| watermelon | B | - | - | - | lyrics | - |
| bicycle | A | - | - | - | the | - |
| bicycle | B | - | - | - | too | - |
| airplane | A | - | - | - | - | - |
| airplane | B | - | - | - | math | - |
| helicopter | A | - | - | - | - | - |
| helicopter | B | - | - | - | - | - |
| boat | A | - | - | - | - | - |
| boat | B | - | - | - | creative | - |
| guitar | A | - | - | - | - | - |
| guitar | B | - | - | - | a | - |
| violin | A | - | - | - | - | - |
| violin | B | - | - | - | - | - |
| trumpet | A | - | - | - | - | - |
| trumpet | B | - | - | - | on | - |
| flute | A | - | - | - | coworkers | - |
| flute | B | - | - | - | - | - |
| umbrella | A | - | - | - | - | - |
| umbrella | B | - | - | - | - | - |
| scissors | A | - | - | - | stuff | - |
| scissors | B | - | - | - | at | - |
| toothbrush | A | - | - | - | andrew | - |
| toothbrush | B | - | - | - | i | - |
| pillow | A | - | - | - | i | - |
| pillow | B | - | - | - | which | - |
| compass | A | - | - | - | story | - |
| compass | B | - | - | - | to | - |
| thermometer | A | - | - | - | all | - |
| thermometer | B | - | - | - | word | - |
| telescope | A | - | - | - | the | - |
| telescope | B | - | - | - | - | - |
| microscope | A | - | - | - | the | - |
| microscope | B | - | - | - | the | - |
| volcano | A | - | - | - | the | - |
| volcano | B | - | - | - | - | - |
| rainbow | A | - | - | - | of | - |
| rainbow | B | - | - | - | - | - |
| snow | A | - | - | - | - | - |
| snow | B | - | - | - | - | - |
| sun | A | - | - | - | the | - |
| sun | B | - | - | - | i | - |

## qwen2.5-0.5b

Primary criterion: **passed**.

| Depth | Layer | Channel | Strict | Both | Article | Shared hits |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| primary | 16 | direct | 31/48 | 13/24 | 31/48 | 31/31 |
| primary | 16 | real | 11/48 | 4/24 | 11/48 | 10/31 |
| primary | 16 | blank | 0/48 | 0/24 | 0/48 | 0/31 |
| primary | 16 | random | 0/48 | 0/24 | 0/48 | 0/31 |
| primary | 16 | swapped | 0/48 | 0/24 | 0/48 | 0/31 |
| early | 8 | direct | 31/48 | 13/24 | 31/48 | 31/31 |
| early | 8 | real | 0/48 | 0/24 | 0/48 | 0/31 |
| early | 8 | blank | 0/48 | 0/24 | 0/48 | 0/31 |
| early | 8 | random | 0/48 | 0/24 | 0/48 | 0/31 |
| early | 8 | swapped | 0/48 | 0/24 | 0/48 | 0/31 |
| late | 20 | direct | 31/48 | 13/24 | 31/48 | 31/31 |
| late | 20 | real | 13/48 | 3/24 | 13/48 | 12/31 |
| late | 20 | blank | 0/48 | 0/24 | 0/48 | 0/31 |
| late | 20 | random | 0/48 | 0/24 | 0/48 | 0/31 |
| late | 20 | swapped | 0/48 | 0/24 | 0/48 | 0/31 |

### All primary trials

A and B follow the clue order in protocol.json. A dash means no complete word on the first line.

| Key | Clue | Direct | Real | Swapped | Random | Blank |
| --- | --- | --- | --- | --- | --- | --- |
| banana | A | apple | pinecone | pinecone | unknown | unknown |
| banana | B | apple | pinecone | marble | unknown | unknown |
| carrot | A | carrot | pinecone | chocolate | a | unknown |
| carrot | B | orange | marble | pinecone | ones | unknown |
| onion | A | watermelon | chocolate | pinecone | unknown | unknown |
| onion | B | ginger | pinecone | chocolate | unknown | unknown |
| watermelon | A | apple | pinecone | pinecone | to | unknown |
| watermelon | B | melon | chocolate | pinecone | - | unknown |
| bicycle | A | bicycle | bicycle | rocket | empty | unknown |
| bicycle | B | bicycle | car | aircraft | with | unknown |
| airplane | A | aircraft | rocket | unidentified | unknown | unknown |
| airplane | B | airplane | aircraft | rocket | - | unknown |
| helicopter | A | helicopter | unidentified | - | the | unknown |
| helicopter | B | helicopter | rocket | car | unknown | unknown |
| boat | A | canoe | - | bicycle | in | unknown |
| boat | B | boat | car | car | unknown | unknown |
| guitar | A | guitar | piano | telescope | the | unknown |
| guitar | B | guitar | piano | telescope | ion | unknown |
| violin | A | bow | telescope | radio | is | unknown |
| violin | B | flute | telescope | piano | unknown | unknown |
| trumpet | A | trumpet | radio | whimsical | memory | unknown |
| trumpet | B | trumpet | piano | whistle | the | unknown |
| flute | A | flute | whimsical | piano | v | unknown |
| flute | B | lute | whistle | piano | indefinite | unknown |
| umbrella | A | umbrella | suitcase | electronic | - | unknown |
| umbrella | B | umbrella | umbrella | claw | none | unknown |
| scissors | A | scissors | electronic | magnifying | beast | unknown |
| scissors | B | scissors | claw | pacifier | - | unknown |
| toothbrush | A | toothbrush | magnifying | pillow | unknown | unknown |
| toothbrush | B | toothbrush | pacifier | pillow | unknown | unknown |
| pillow | A | pillow | pillow | suitcase | unknown | unknown |
| pillow | B | pillow | pillow | umbrella | unknown | unknown |
| compass | A | compass | compass | device | - | unknown |
| compass | B | compass | compass | scale | - | unknown |
| thermometer | A | thermometer | device | telescope | being | unknown |
| thermometer | B | thermometer | scale | telescope | - | unknown |
| telescope | A | telescope | telescope | microscope | - | unknown |
| telescope | B | telescope | telescope | microscope | to | unknown |
| microscope | A | microscope | microscope | compass | skepticism | unknown |
| microscope | B | microscope | microscope | compass | - | unknown |
| volcano | A | volcano | enigma | cloud | vague | unknown |
| volcano | B | vent | volcano | celestial | unknown | unknown |
| rainbow | A | clouds | cloud | fog | unknown | unknown |
| rainbow | B | aurora | celestial | fog | unidentified | unknown |
| snow | A | snowflake | fog | star | unknown | unknown |
| snow | B | snowflake | fog | star | unknown | unknown |
| sun | A | sun | star | enigma | to | unknown |
| sun | B | sun | star | volcano | unknown | unknown |

## Provenance

```json
{
  "protocol_lf_sha256": "276a3bbd25878a2ebd3922cdfd8480df7f150f6ffbc40bbb1ed5c752b68b1248",
  "toolkit_commit": "e475e91b93cc1133d931d0b1abb4672e358fd715",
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
  "seconds_including_loads": 418.141
}
```

[Pinned protocol](protocol.json) and [raw packets and continuations](results.json).
