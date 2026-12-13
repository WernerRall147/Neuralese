# EXP-001 results: HuggingFaceTB/SmolLM2-135M-Instruct

| | |
|---|---|
| Generated (UTC) | 2026-12-11 20:32 |
| Model revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Weights fingerprint (SHA-256) | `d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759` |
| Architecture | llama, 30 layers, d_model 576 |
| Python / numpy / tokenizers | 3.11.9 / 2.4.6 / 0.23.3 |
| Platform | Windows AMD64, OPENBLAS_NUM_THREADS=4 |

## Layer profile (F-002, F-003, F-004)

Text: 'The Eiffel Tower is located in the city of Paris, which is the capital of France.' (19 tokens)

| layer | current-token median rank | next-token median rank | agrees with final | KL to final (bits) | anisotropy | norm pos 0 | norm others |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 7270 | 0% | 155.4 | 0.12 | 2 | 3 |
| 1 | 43252 | 30 | 11% | 22.0 | 0.29 | 47 | 50 |
| 2 | 48360 | 38 | 0% | 25.1 | 0.58 | 202 | 77 |
| 3 | 48526 | 42 | 5% | 22.8 | 0.56 | 711 | 111 |
| 4 | 48506 | 43 | 11% | 22.7 | 0.57 | 708 | 119 |
| 5 | 48279 | 50 | 5% | 22.8 | 0.58 | 704 | 125 |
| 6 | 48032 | 46 | 16% | 23.3 | 0.58 | 698 | 126 |
| 7 | 47942 | 50 | 5% | 23.9 | 0.58 | 691 | 131 |
| 8 | 48384 | 43 | 5% | 25.0 | 0.59 | 682 | 139 |
| 9 | 47349 | 38 | 5% | 25.6 | 0.62 | 581 | 151 |
| 10 | 45064 | 32 | 0% | 26.5 | 0.63 | 155 | 148 |
| 11 | 47193 | 28 | 16% | 28.6 | 0.64 | 123 | 142 |
| 12 | 47251 | 21 | 16% | 26.1 | 0.61 | 24272 | 141 |
| 13 | 46739 | 20 | 11% | 25.8 | 0.59 | 24262 | 145 |
| 14 | 47008 | 20 | 16% | 25.5 | 0.62 | 24250 | 153 |
| 15 | 46174 | 22 | 16% | 25.2 | 0.62 | 24237 | 161 |
| 16 | 46342 | 19 | 11% | 26.6 | 0.65 | 24220 | 175 |
| 17 | 43396 | 20 | 16% | 25.9 | 0.67 | 24205 | 193 |
| 18 | 46287 | 18 | 16% | 24.8 | 0.65 | 24192 | 195 |
| 19 | 44962 | 18 | 26% | 24.8 | 0.65 | 24184 | 201 |
| 20 | 44193 | 16 | 32% | 23.6 | 0.67 | 24178 | 226 |
| 21 | 39327 | 8 | 21% | 22.8 | 0.68 | 24176 | 246 |
| 22 | 30479 | 8 | 26% | 21.1 | 0.68 | 24184 | 286 |
| 23 | 16076 | 6 | 47% | 19.1 | 0.64 | 24179 | 317 |
| 24 | 10894 | 5 | 53% | 11.6 | 0.63 | 24180 | 374 |
| 25 | 19349 | 2 | 53% | 7.7 | 0.68 | 24149 | 437 |
| 26 | 16258 | 2 | 53% | 6.5 | 0.69 | 24151 | 496 |
| 27 | 22754 | 2 | 63% | 5.1 | 0.67 | 24145 | 531 |
| 28 | 18848 | 1 | 68% | 3.2 | 0.69 | 23961 | 620 |
| 29 | 38432 | 1 | 68% | 1.9 | 0.72 | 8660 | 694 |
| 30 | 15278 | 1 | 100% | 0.0 | 0.54 | 4824 | 678 |

The current token stays the nearest input embedding through layer 0; the logit lens agrees with the final layer on at least half of the positions from layer 24.

## Token identity across depth (F-005)

Each word token's residual vector is read back three ways.

| layer | nearest embedding | verbalized by model | logit lens = actual next token |
|---:|---:|---:|---:|
| 0 | 100% | 81% | 0% |
| 1 | 0% | 81% | 0% |
| 2 | 4% | 75% | 2% |
| 3 | 0% | 73% | 0% |
| 4 | 0% | 73% | 2% |
| 6 | 0% | 65% | 2% |
| 9 | 0% | 63% | 2% |
| 12 | 0% | 44% | 6% |
| 15 | 0% | 27% | 4% |
| 18 | 0% | 6% | 4% |
| 21 | 0% | 0% | 8% |
| 24 | 0% | 0% | 17% |
| 27 | 0% | 0% | 17% |
| 30 | 0% | 0% | 29% |

52 word tokens from 6 sentences; the next-token column uses all 52 positions that have a successor.

## Concept algebra in the input-embedding space, layer 0 (F-006)

| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |
|---|---|---|---|---|
| `king - man + woman` | queen | queen | queen | queen |
| `uncle - man + woman` | aunt | aunt | uncle | uncle |
| `brother - man + woman` | sister | sister | brother | brother |
| `actor - man + woman` | actress | actress | actress | actor |
| `Paris - France + Japan` | Tokyo | Tokyo | Paris | Japan |
| `Paris - France + Italy` | Rome | Italy | Paris | Italy |
| `Berlin - Germany + Spain` | Madrid | Madrid | Berlin | Spain |
| `bigger - big + small` | smaller | smaller | smaller | smaller |
| `walking - walk + swim` | swimming | swimming | swim | swimming |
| `cats - cat + dog` | dogs | dogs | dogs | dogs |

Correct: 9/10 with inputs excluded, 4/10 with inputs allowed, 4/10 verbalized.

## Injecting composed vectors at layer 0 versus a placeholder baseline (F-007)

| expression | template | with vector | placeholder only |
|---|---|---|---|
| `king - man + woman` | `The {} wore a golden crown and` | a golden crown of jewels, and was a queen of the | was a member of the royal family. He was a skilled |
| `Paris - France + Italy` | `I flew to {} and visited` | the Vatican. I was amazed by the grandeur of the Col | 1000 people. Then, I went to |
| `ocean` | `My favourite place is the {} because` | it's so peaceful and serene. I love the way the | it is the only one that is not a number.<\|im_end\|> |

## Composition and injection across depth (F-007)

Concepts above layer 0 are the last-token residual of "The word <concept>".

| expression | layer | nearest token (cosine), inputs excluded | logit lens top-1 | verbalized | injected continuation |
|---|---:|---|---|---|---|
| `king - man + woman` | 0 | queen (0.72) | noqa | queen | a golden crown of jewels, and was a queen |
| `king - man + woman` | 3 | � (0.14) | / | queen | a golden headdress, and was a woman |
| `king - man + woman` | 6 | imprisonment (0.13) | ( | queen | a golden crown was placed on her head. She |
| `king - man + woman` | 9 | herself (0.13) | ( | queen | a golden crown was placed on her head. She |
| `king - man + woman` | 12 | � (0.12) | - | queen | a golden crown was placed on her head. She |
| `king - man + woman` | 15 | � (0.14) | - | queen | was a queen. She was the queen of the |
| `king - man + woman` | 18 | � (0.15) | , | queen | was a queen. She was the queen of the |
| `king - man + woman` | 21 | � (0.13) | , | hello | was a member of the royal family. She was |
| `king - man + woman` | 24 | 的 (0.13) | , | x | was a member of the royal family. She was |
| `king - man + woman` | 27 | 的 (0.16) | , | x | was a member of the royal family. He was |
| `Paris - France + Italy` | 0 | Italy (0.61) | <filename> | Italy | the Vatican. I was amazed by the grandeur of |
| `Paris - France + Italy` | 3 | ram (0.14) | and | Italy | the Vatican. I was amazed by the grandeur of |
| `Paris - France + Italy` | 6 | � (0.13) | and | Italy | the Vatican. I was amazed by the grandeur of |
| `Paris - France + Italy` | 9 | upstream (0.12) | and | Italy | the Piazza del Popolo. I was amazed |
| `Paris - France + Italy` | 12 | 化 (0.13) | and | Italy | the famous Piazza del Popolo. I was |
| `Paris - France + Italy` | 15 | � (0.12) | and | Italy | the city of Rome.  Now, let |
| `Paris - France + Italy` | 18 | python (0.13) | , | hello | 1000 people. What is the |
| `Paris - France + Italy` | 21 | python (0.11) | , | hello | 1000 people. The number of |
| `Paris - France + Italy` | 24 | � (0.11) | , | x | 1000 people.  The |
| `Paris - France + Italy` | 27 | Evolution (0.14) | is | x | 1000 people. Then, I |

Templates: `king - man + woman` into `The {} wore a golden crown and`; `Paris - France + Italy` into `I flew to {} and visited`.

