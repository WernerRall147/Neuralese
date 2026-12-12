# EXP-001 results: HuggingFaceTB/SmolLM2-360M-Instruct

| | |
|---|---|
| Generated (UTC) | 2026-12-11 20:32 |
| Model revision | `a10cc1512eabd3dde888204e902eca88bddb4951` |
| Weights fingerprint (SHA-256) | `ce462e0dfdd40df01510d15fd9441f650239983b8200c22ed17b89a67d0089d7` |
| Architecture | llama, 32 layers, d_model 960 |
| Python / numpy / tokenizers | 3.11.9 / 2.4.6 / 0.23.3 |
| Platform | Windows AMD64, OPENBLAS_NUM_THREADS=4 |

## Layer profile (F-002, F-003, F-004)

Text: 'The Eiffel Tower is located in the city of Paris, which is the capital of France.' (19 tokens)

| layer | current-token median rank | next-token median rank | agrees with final | KL to final (bits) | anisotropy | norm pos 0 | norm others |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 2512 | 0% | 166.4 | 0.11 | 2 | 3 |
| 1 | 49083 | 15351 | 5% | 17.8 | 0.57 | 92 | 70 |
| 2 | 49101 | 11813 | 5% | 15.9 | 0.70 | 154 | 94 |
| 3 | 49104 | 10544 | 5% | 17.5 | 0.67 | 134 | 104 |
| 4 | 49103 | 17194 | 5% | 19.3 | 0.64 | 22076 | 112 |
| 5 | 49107 | 22752 | 5% | 20.7 | 0.63 | 22090 | 121 |
| 6 | 49099 | 20540 | 5% | 20.7 | 0.63 | 22091 | 134 |
| 7 | 49098 | 19904 | 5% | 20.1 | 0.63 | 22090 | 148 |
| 8 | 49094 | 10796 | 5% | 18.8 | 0.60 | 22090 | 162 |
| 9 | 49097 | 11501 | 5% | 19.1 | 0.62 | 22079 | 169 |
| 10 | 49099 | 7382 | 5% | 18.9 | 0.62 | 22061 | 174 |
| 11 | 49101 | 8109 | 5% | 19.4 | 0.63 | 22045 | 181 |
| 12 | 49109 | 8604 | 5% | 19.8 | 0.62 | 22020 | 194 |
| 13 | 49105 | 6504 | 5% | 20.4 | 0.61 | 21978 | 203 |
| 14 | 49115 | 3738 | 0% | 21.5 | 0.61 | 22890 | 213 |
| 15 | 49118 | 3934 | 5% | 20.5 | 0.61 | 22900 | 227 |
| 16 | 49114 | 5722 | 5% | 18.9 | 0.64 | 22887 | 245 |
| 17 | 49107 | 7410 | 5% | 19.0 | 0.66 | 22893 | 266 |
| 18 | 49103 | 3042 | 5% | 17.3 | 0.65 | 22886 | 270 |
| 19 | 49107 | 2152 | 5% | 18.2 | 0.65 | 22868 | 273 |
| 20 | 49104 | 708 | 5% | 16.8 | 0.67 | 22855 | 296 |
| 21 | 49106 | 279 | 5% | 15.4 | 0.67 | 22839 | 307 |
| 22 | 49096 | 84 | 11% | 13.1 | 0.70 | 22829 | 349 |
| 23 | 49102 | 59 | 21% | 12.0 | 0.70 | 22772 | 389 |
| 24 | 49093 | 9 | 21% | 8.6 | 0.68 | 22743 | 445 |
| 25 | 49091 | 6 | 37% | 6.4 | 0.72 | 22740 | 538 |
| 26 | 49080 | 5 | 37% | 5.9 | 0.70 | 22716 | 607 |
| 27 | 49074 | 2 | 53% | 4.9 | 0.68 | 22659 | 722 |
| 28 | 49082 | 2 | 58% | 3.8 | 0.67 | 22247 | 805 |
| 29 | 49072 | 1 | 58% | 2.7 | 0.70 | 21957 | 932 |
| 30 | 49054 | 1 | 58% | 1.9 | 0.74 | 20596 | 1092 |
| 31 | 49056 | 1 | 79% | 1.0 | 0.76 | 17980 | 1259 |
| 32 | 48393 | 1 | 100% | 0.0 | 0.59 | 1489 | 1149 |

The current token stays the nearest input embedding through layer 0; the logit lens agrees with the final layer on at least half of the positions from layer 27.

## Token identity across depth (F-005)

Each word token's residual vector is read back three ways.

| layer | nearest embedding | verbalized by model | logit lens = actual next token |
|---:|---:|---:|---:|
| 0 | 100% | 94% | 0% |
| 1 | 0% | 94% | 0% |
| 2 | 0% | 87% | 0% |
| 3 | 2% | 83% | 0% |
| 4 | 0% | 85% | 0% |
| 6 | 0% | 87% | 0% |
| 9 | 0% | 83% | 0% |
| 12 | 0% | 79% | 0% |
| 15 | 0% | 60% | 0% |
| 18 | 0% | 10% | 0% |
| 21 | 0% | 2% | 0% |
| 24 | 0% | 0% | 4% |
| 27 | 0% | 0% | 12% |
| 30 | 0% | 0% | 21% |
| 32 | 0% | 0% | 35% |

52 word tokens from 6 sentences; the next-token column uses all 52 positions that have a successor.

## Concept algebra in the input-embedding space, layer 0 (F-006)

| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |
|---|---|---|---|---|
| `king - man + woman` | queen | queen | king | king |
| `uncle - man + woman` | aunt | aunt | uncle | uncle |
| `brother - man + woman` | sister | sister | brother | brother |
| `actor - man + woman` | actress | actress | actress | actor |
| `Paris - France + Japan` | Tokyo | Tokyo | Japan | japan |
| `Paris - France + Italy` | Rome | Paris | Italy | italy |
| `Berlin - Germany + Spain` | Madrid | Madrid | Berlin | b |
| `bigger - big + small` | smaller | smaller | smaller | smaller |
| `walking - walk + swim` | swimming | swimming | swim | swimming |
| `cats - cat + dog` | dogs | dogs | dogs | dogs |

Correct: 9/10 with inputs excluded, 3/10 with inputs allowed, 3/10 verbalized.

## Injecting composed vectors at layer 0 versus a placeholder baseline (F-007)

| expression | template | with vector | placeholder only |
|---|---|---|---|
| `king - man + woman` | `The {} wore a golden crown and` | a golden sash, and she was adorned with a golden | a golden chain, and the y wore a silver crown and |
| `Paris - France + Italy` | `I flew to {} and visited` | the Uffizi Gallery, which is one of the | 2000 cities.<\|im_end\|> |
| `ocean` | `My favourite place is the {} because` | it is so peaceful and calm. I like to go swimming | it's so beautiful and I love the way the light falls |

## Composition and injection across depth (F-007)

Concepts above layer 0 are the last-token residual of "The word <concept>".

| expression | layer | nearest token (cosine), inputs excluded | logit lens top-1 | verbalized | injected continuation |
|---|---:|---|---|---|---|
| `king - man + woman` | 0 | queen (0.64) | queen | king | a golden sash, and she was adorned with |
| `king - man + woman` | 3 | MetaInfoClass (0.50) | ation | king | a golden sash, and she was adorned with |
| `king - man + woman` | 6 | MetaInfoClass (0.45) | aspberries | king | a golden robe, and her hair was like the |
| `king - man + woman` | 10 | MetaInfoClass (0.47) | is | king | a golden tiara, and she was the most |
| `king - man + woman` | 13 | MetaInfoClass (0.46) | p | king | a golden sash, and she was a beautiful |
| `king - man + woman` | 16 | MetaInfoClass (0.54) | i | queen | a golden tiara, and she was the queen |
| `king - man + woman` | 19 | MetaInfoClass (0.53) | p | 1135 | a golden robe, and she was a queen. |
| `king - man + woman` | 22 | MetaInfoClass (0.59) | i | hello | a golden tiara, and she was the queen |
| `king - man + woman` | 26 | MetaInfoClass (0.59) | used | x | a golden robe, and the 200 |
| `king - man + woman` | 29 | MetaInfoClass (0.59) | is | x | a golden chain, and the 200 |
| `Paris - France + Italy` | 0 | Paris (0.53) | Italy | italy | the Uffizi Gallery, which is one |
| `Paris - France + Italy` | 3 | <\|im_start\|> (0.58) | i | italy | the Uffizi Gallery, the Uff |
| `Paris - France + Italy` | 6 | <\|im_start\|> (0.55) | outheastern | italian | the Uffizi Gallery, the Uff |
| `Paris - France + Italy` | 10 | <\|im_start\|> (0.49) | outheastern | italy | the Colosseum, the Pantheon, and |
| `Paris - France + Italy` | 13 | <\|im_start\|> (0.50) | outheastern | italy | the Eiffel Tower, the Colosseum, |
| `Paris - France + Italy` | 16 | MetaInfoClass (0.54) | outheastern | 1135 | the city of Rome. I spent 3 days |
| `Paris - France + Italy` | 19 | MetaInfoClass (0.54) | outheastern | 1135 | the city of Rome. The flight from Rome to |
| `Paris - France + Italy` | 22 | MetaInfoClass (0.58) | outheastern | hello | 1000 cities.<\|im_end\|> |
| `Paris - France + Italy` | 26 | MetaInfoClass (0.63) | ian | x | 2000 cities.<\|im_end\|> |
| `Paris - France + Italy` | 29 | MetaInfoClass (0.64) | itself | x | 2000 cities.<\|im_end\|> |

Templates: `king - man + woman` into `The {} wore a golden crown and`; `Paris - France + Italy` into `I flew to {} and visited`.

