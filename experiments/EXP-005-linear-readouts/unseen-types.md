# EXP-005 supplement: unseen token types in held-out Alice (HuggingFaceTB/SmolLM2-135M-Instruct)

7620 held-out positions; 523 of them (367 types) hold a token type that never occurs in the training chunks.

| kind | positions | share |
|---|---:|---:|
| single-token word | 349 | 67% |
| first piece of a longer word | 83 | 16% |
| later piece of a word | 91 | 17% |

Most frequent unseen types:

| token | positions |
|---|---:|
| ` witness` | 10 |
| `important` | 8 |
| `oo` | 7 |
| `ates` | 7 |
| ` sl` | 6 |
| ` evidence` | 6 |
| ` teac` | 5 |
| ` e` | 4 |
| ` adventures` | 4 |
| ` Beau` | 4 |
| `oot` | 4 |
| `iful` | 4 |
| ` jurors` | 4 |
| ` officers` | 4 |
| `un` | 4 |
| ` suppressed` | 4 |
| `Nothing` | 4 |
| ` verses` | 4 |
| ` obliged` | 3 |
| ` follows` | 3 |

