# EXP-001 results: Qwen/Qwen2.5-0.5B-Instruct

| | |
|---|---|
| Generated (UTC) | 2026-12-11 20:40 |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Weights fingerprint (SHA-256) | `4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4` |
| Architecture | qwen2, 24 layers, d_model 896 |
| Python / numpy / tokenizers | 3.11.9 / 2.4.6 / 0.23.3 |
| Platform | Windows AMD64, OPENBLAS_NUM_THREADS=4 |

## Layer profile (F-002, F-003, F-004)

Text: 'The Eiffel Tower is located in the city of Paris, which is the capital of France.' (20 tokens)

| layer | current-token median rank | next-token median rank | agrees with final | KL to final (bits) | anisotropy | norm pos 0 | norm others |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 8980 | 0% | 126.2 | 0.10 | 0 | 0 |
| 1 | 86324 | 19811 | 0% | 18.6 | 0.17 | 9 | 5 |
| 2 | 120951 | 47425 | 0% | 19.1 | 0.34 | 11 | 8 |
| 3 | 113705 | 35260 | 0% | 19.9 | 0.26 | 711 | 9 |
| 4 | 117248 | 27965 | 0% | 17.2 | 0.32 | 1566 | 10 |
| 5 | 123609 | 29879 | 0% | 19.0 | 0.37 | 1568 | 12 |
| 6 | 137094 | 52737 | 0% | 18.7 | 0.39 | 1593 | 13 |
| 7 | 136235 | 27472 | 0% | 19.6 | 0.39 | 1594 | 13 |
| 8 | 136117 | 22801 | 0% | 18.7 | 0.38 | 1594 | 14 |
| 9 | 127100 | 26663 | 0% | 18.1 | 0.40 | 1595 | 14 |
| 10 | 129447 | 24083 | 0% | 17.9 | 0.42 | 1595 | 15 |
| 11 | 123982 | 14567 | 5% | 16.2 | 0.45 | 1597 | 15 |
| 12 | 119528 | 11473 | 0% | 16.5 | 0.44 | 1598 | 15 |
| 13 | 120776 | 14071 | 0% | 16.1 | 0.50 | 1599 | 17 |
| 14 | 121510 | 14152 | 5% | 14.9 | 0.52 | 1599 | 17 |
| 15 | 135411 | 13150 | 5% | 14.9 | 0.55 | 1600 | 19 |
| 16 | 123231 | 1580 | 10% | 12.2 | 0.55 | 1602 | 21 |
| 17 | 134964 | 964 | 10% | 11.1 | 0.57 | 1602 | 26 |
| 18 | 137216 | 622 | 15% | 10.5 | 0.60 | 1602 | 30 |
| 19 | 127086 | 120 | 20% | 8.8 | 0.63 | 1601 | 35 |
| 20 | 124033 | 14 | 35% | 6.5 | 0.61 | 1599 | 40 |
| 21 | 125842 | 1 | 55% | 4.7 | 0.64 | 1595 | 51 |
| 22 | 128272 | 2 | 45% | 3.5 | 0.70 | 73 | 66 |
| 23 | 88018 | 1 | 75% | 1.6 | 0.72 | 75 | 74 |
| 24 | 965 | 1 | 100% | 0.0 | 0.45 | 125 | 59 |

The current token stays the nearest input embedding through layer 0; the logit lens agrees with the final layer on at least half of the positions from layer 21.

## Token identity across depth (F-005)

Each word token's residual vector is read back three ways.

| layer | nearest embedding | verbalized by model | logit lens = actual next token |
|---:|---:|---:|---:|
| 0 | 100% | 100% | 0% |
| 1 | 0% | 96% | 0% |
| 2 | 0% | 94% | 0% |
| 4 | 0% | 85% | 0% |
| 6 | 0% | 87% | 0% |
| 8 | 0% | 83% | 0% |
| 10 | 0% | 79% | 0% |
| 12 | 0% | 57% | 0% |
| 14 | 0% | 17% | 0% |
| 16 | 0% | 4% | 4% |
| 18 | 0% | 0% | 6% |
| 20 | 0% | 0% | 15% |
| 22 | 0% | 0% | 19% |
| 24 | 0% | 0% | 42% |

53 word tokens from 6 sentences; the next-token column uses all 53 positions that have a successor.

## Concept algebra in the input-embedding space, layer 0 (F-006)

| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |
|---|---|---|---|---|
| `king - man + woman` | queen | queen | king | king |
| `uncle - man + woman` | aunt | aunt | uncle | uncle |
| `brother - man + woman` | sister | sister | brother | brother |
| `actor - man + woman` | actress | actress | actor | actress |
| `Paris - France + Japan` | Tokyo | Tokyo | Japan | Pj |
| `Paris - France + Italy` | Rome | Paris | Paris | Piacenza |
| `Berlin - Germany + Spain` | Madrid | Berlin | Berlin | Sanaa |
| `bigger - big + small` | smaller | smaller | smaller | smaller |
| `walking - walk + swim` | swimming | swimming | swim | swimming |
| `cats - cat + dog` | dogs | dogs | dogs | dogs |

Correct: 8/10 with inputs excluded, 2/10 with inputs allowed, 4/10 verbalized.

## Injecting composed vectors at layer 0 versus a placeholder baseline (F-007)

| expression | template | with vector | placeholder only |
|---|---|---|---|
| `king - man + woman` | `The {} wore a golden crown and` | a white dress, and the king wore a black cloak. | a golden scepter, and he was the king of the |
| `Paris - France + Italy` | `I flew to {} and visited` | the famous 500 year old  Colosse | 3 different cities. I visited 2 cities in the |
| `ocean` | `My favourite place is the {} because` | it is so beautiful and it is so peaceful. I like | it is the only place where I can see the whole world |

## Composition and injection across depth (F-007)

Concepts above layer 0 are the last-token residual of "The word <concept>".

| expression | layer | nearest token (cosine), inputs excluded | logit lens top-1 | verbalized | injected continuation |
|---|---:|---|---|---|---|
| `king - man + woman` | 0 | queen (0.65) | king | king | a white dress, and the king wore a black |
| `king - man + woman` | 2 | wl (0.20) | 磐 | king | a golden scepter. She was the queen of |
| `king - man + woman` | 5 | interceptor (0.21) | 魉 | queen | a golden scepter. She was the queen of |
| `king - man + woman` | 7 | Texture (0.21) | 娲 | queen | a golden necklace. She was the only one in |
| `king - man + woman` | 10 | warrior (0.22) | edish | king | a golden necklace, and the king was very pleased |
| `king - man + woman` | 12 | الجمهور (0.21) | '].$ | king | a golden scepter, and she was the queen |
| `king - man + woman` | 14 | الجمهور (0.22) | '].$ | king | a golden scepter, and she was the queen |
| `king - man + woman` | 17 | -city (0.23) | bish | x | a golden scepter, and she was the queen |
| `king - man + woman` | 19 | -city (0.24) | dom | x | a golden scepter, and she was the queen |
| `king - man + woman` | 22 | interceptor (0.25) | ,retain | x | a golden scepter, and he was the king |
| `Paris - France + Italy` | 0 | Paris (0.49) | Paris | Piacenza | the famous 500 year old  Col |
| `Paris - France + Italy` | 2 | -city (0.18) | قدير | Paris | the famous 19th century 18 |
| `Paris - France + Italy` | 5 | msec (0.15) | قدير | Italy | the famous 500 year old Colos |
| `Paris - France + Italy` | 7 | -city (0.17) | قدير | Italy | the famous landmarks there. I visited the Colos |
| `Paris - France + Italy` | 10 | -city (0.22) | قدير | Italy | the famous Eiffel Tower, the Louvre |
| `Paris - France + Italy` | 12 | -city (0.22) | قدير | 100 | the famous landmarks there. I visited the Colos |
| `Paris - France + Italy` | 14 | -city (0.23) | قدير | 100 | the famous landmarks there. I visited the Colos |
| `Paris - France + Italy` | 17 | -city (0.24) | قدير | x | the museum. I visited the museum 3 times |
| `Paris - France + Italy` | 19 | -city (0.25) | قدير | x | the museum. I visited the museum 3 times |
| `Paris - France + Italy` | 22 | signifies (0.27) | ian | x | 3 different cities. I flew to 2 |

Templates: `king - man + woman` into `The {} wore a golden crown and`; `Paris - France + Italy` into `I flew to {} and visited`.

