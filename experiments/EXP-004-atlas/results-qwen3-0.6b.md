# EXP-001 results: Qwen/Qwen3-0.6B

| | |
|---|---|
| Generated (UTC) | 2026-12-11 20:48 |
| Model revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Weights fingerprint (SHA-256) | `907280a56774f8ebeed36e4350b6692ec56d87794582140fe69e92e5f52fc96f` |
| Architecture | qwen3, 28 layers, d_model 1024 |
| Python / numpy / tokenizers | 3.11.9 / 2.4.6 / 0.23.3 |
| Platform | Windows AMD64, OPENBLAS_NUM_THREADS=4 |

## Layer profile (F-002, F-003, F-004)

Text: 'The Eiffel Tower is located in the city of Paris, which is the capital of France.' (20 tokens)

| layer | current-token median rank | next-token median rank | agrees with final | KL to final (bits) | anisotropy | norm pos 0 | norm others |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 12475 | 0% | 146.1 | 0.07 | 1 | 1 |
| 1 | 6806 | 634 | 0% | 16.9 | 0.31 | 11 | 8 |
| 2 | 23628 | 342 | 0% | 14.7 | 0.40 | 18 | 11 |
| 3 | 19933 | 303 | 0% | 14.3 | 0.35 | 6592 | 12 |
| 4 | 34218 | 353 | 0% | 14.6 | 0.38 | 6592 | 15 |
| 5 | 47430 | 353 | 5% | 13.3 | 0.39 | 6591 | 17 |
| 6 | 56028 | 210 | 5% | 12.5 | 0.41 | 6591 | 20 |
| 7 | 21088 | 30 | 5% | 10.8 | 0.38 | 6590 | 22 |
| 8 | 28012 | 32 | 5% | 10.9 | 0.38 | 6588 | 26 |
| 9 | 15868 | 19 | 5% | 9.7 | 0.42 | 6584 | 27 |
| 10 | 26400 | 25 | 15% | 9.7 | 0.47 | 6579 | 31 |
| 11 | 40443 | 33 | 15% | 9.6 | 0.47 | 6577 | 39 |
| 12 | 43334 | 46 | 15% | 9.8 | 0.49 | 6574 | 46 |
| 13 | 42198 | 61 | 15% | 9.3 | 0.51 | 6572 | 50 |
| 14 | 34632 | 92 | 20% | 9.2 | 0.51 | 6569 | 52 |
| 15 | 38602 | 14 | 15% | 7.9 | 0.57 | 6565 | 53 |
| 16 | 29254 | 18 | 15% | 7.9 | 0.58 | 6564 | 59 |
| 17 | 32860 | 6 | 15% | 8.4 | 0.53 | 6563 | 76 |
| 18 | 38689 | 8 | 20% | 7.4 | 0.55 | 6564 | 94 |
| 19 | 31492 | 4 | 20% | 6.9 | 0.56 | 6568 | 115 |
| 20 | 86189 | 5 | 35% | 5.8 | 0.54 | 6578 | 143 |
| 21 | 69840 | 2 | 35% | 3.8 | 0.55 | 6584 | 181 |
| 22 | 57622 | 2 | 50% | 3.3 | 0.59 | 6592 | 232 |
| 23 | 113870 | 2 | 60% | 2.7 | 0.63 | 6598 | 293 |
| 24 | 125066 | 2 | 60% | 2.1 | 0.65 | 6605 | 341 |
| 25 | 126539 | 1 | 75% | 1.4 | 0.71 | 6612 | 415 |
| 26 | 135036 | 2 | 70% | 1.1 | 0.76 | 6617 | 498 |
| 27 | 135616 | 1 | 90% | 0.8 | 0.79 | 6385 | 558 |
| 28 | 73287 | 1 | 100% | 0.0 | 0.66 | 1841 | 489 |

The current token stays the nearest input embedding through layer 0; the logit lens agrees with the final layer on at least half of the positions from layer 22.

## Token identity across depth (F-005)

Each word token's residual vector is read back three ways.

| layer | nearest embedding | verbalized by model | logit lens = actual next token |
|---:|---:|---:|---:|
| 0 | 100% | 98% | 0% |
| 1 | 34% | 98% | 0% |
| 2 | 13% | 94% | 0% |
| 4 | 6% | 87% | 0% |
| 6 | 0% | 81% | 2% |
| 8 | 0% | 77% | 0% |
| 10 | 0% | 74% | 0% |
| 12 | 2% | 57% | 0% |
| 14 | 0% | 43% | 6% |
| 16 | 0% | 2% | 6% |
| 18 | 0% | 0% | 15% |
| 20 | 0% | 0% | 23% |
| 22 | 0% | 0% | 21% |
| 24 | 0% | 0% | 19% |
| 26 | 0% | 0% | 23% |
| 28 | 0% | 0% | 30% |

53 word tokens from 6 sentences; the next-token column uses all 53 positions that have a successor.

## Concept algebra in the input-embedding space, layer 0 (F-006)

| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |
|---|---|---|---|---|
| `king - man + woman` | queen | queen | king | king |
| `uncle - man + woman` | aunt | aunt | uncle | uncle |
| `brother - man + woman` | sister | sister | brother | brother |
| `actor - man + woman` | actress | actress | actor | actor |
| `Paris - France + Japan` | Tokyo | Tokyo | Japan | JAPAN |
| `Paris - France + Italy` | Rome | Paris | Paris | Italy |
| `Berlin - Germany + Spain` | Madrid | Spain | Berlin | Spain |
| `bigger - big + small` | smaller | smaller | smaller | smaller |
| `walking - walk + swim` | swimming | swimming | swim | swimming |
| `cats - cat + dog` | dogs | dogs | dogs | dogs |

Correct: 8/10 with inputs excluded, 2/10 with inputs allowed, 3/10 verbalized.

## Injecting composed vectors at layer 0 versus a placeholder baseline (F-007)

| expression | template | with vector | placeholder only |
|---|---|---|---|
| `king - man + woman` | `The {} wore a golden crown and` | a blue dress.  The  king wore a golden crown | a golden robe. The robe was a golden robe, and |
| `Paris - France + Italy` | `I flew to {} and visited` | the famous landmarks.  I visited the famous landmarks. | my sister, then flew back to my sister, and then |
| `ocean` | `My favourite place is the {} because` | it's so peaceful and has so many different things to see | it's a place where I can relax and enjoy the beauty |

## Composition and injection across depth (F-007)

Concepts above layer 0 are the last-token residual of "The word <concept>".

| expression | layer | nearest token (cosine), inputs excluded | logit lens top-1 | verbalized | injected continuation |
|---|---:|---|---|---|---|
| `king - man + woman` | 0 | queen (0.58) | king | king | a blue dress.  The  king wore a |
| `king - man + woman` | 3 | referred (0.11) | ize | king | a necklace, and the necklace was made of gold |
| `king - man + woman` | 6 | epith (0.13) | wide | queen | a silver scepter, and she was the first |
| `king - man + woman` | 8 | epith (0.14) | wide | king | a red dress. She was a woman of great |
| `king - man + woman` | 11 | epith (0.14) | ap | king | a silver belt. The belt was a silver belt |
| `king - man + woman` | 14 | epith (0.13) | , | king | a silver belt. The belt was a silver belt |
| `king - man + woman` | 17 | epith (0.15) | ship | king | a silver sword. The crown was a symbol of |
| `king - man + woman` | 20 | epith (0.15) | ship | 1 | a silver belt. The belt was a silver belt |
| `king - man + woman` | 22 | � (0.13) | ship | x | a golden robe. The king of the land was |
| `king - man + woman` | 25 | בישראל (0.17) | dom | x | a golden robe. The robe was a golden robe |
| `Paris - France + Italy` | 0 | Paris (0.55) | Italy | Italy | the famous landmarks.  I visited the famous landmarks |
| `Paris - France + Italy` | 3 | � (0.13) | ic | Italy | the famous landmarks. I visited the famous landmarks in |
| `Paris - France + Italy` | 6 | � (0.14) | � | Italy | the famous landmarks, such as the Colosse |
| `Paris - France + Italy` | 8 | � (0.14) | ic | Italy | the museum. I visited the museum and then went |
| `Paris - France + Italy` | 11 | เ (0.12) | ie | 1135 | 30 people. I have 10 |
| `Paris - France + Italy` | 14 | � (0.12) | u | 1135 | 30 people. I have 10 |
| `Paris - France + Italy` | 17 | � (0.11) | ic | 1135 | 30 people. I have 10 |
| `Paris - France + Italy` | 20 | ברח (0.11) | ic | 1 | my sister, then flew back to my sister, |
| `Paris - France + Italy` | 22 | בעיר (0.14) | ian | x | my sister, then flew back to my sister, |
| `Paris - France + Italy` | 25 | الولا (0.18) | ian | x | my sister, then flew back to my sister, |

Templates: `king - man + woman` into `The {} wore a golden crown and`; `Paris - France + Italy` into `I flew to {} and visited`.

