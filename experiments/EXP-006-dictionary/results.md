# EXP-006 results: HuggingFaceTB/SmolLM2-135M-Instruct

| | |
|---|---|
| Generated (UTC) | 2026-12-13 08:37 |
| Model revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Weights fingerprint (SHA-256) | `d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759` |
| Architecture | llama, 30 layers, d_model 576 |
| Python / numpy / tokenizers | 3.11.9 / 2.4.6 / 0.23.3 |
| Platform | Windows AMD64; 4 workers × 2 BLAS threads |
| Runtime | 22.9 minutes |
| Protocol | `protocol.json`, SHA-256 `e33006c2f8405a8e…` |
| Concepts | 30 (24 concrete, 6 abstract); 70 distractors; 20 templates; 8 carriers |
| Target words dropped (not one token) | dog: leash; rain: puddles; horse: gallop, hooves; coffee: mug, espresso |

## Dictionary entries

Built with the context-mean construction and measured on the published float16 vectors. Status rules are in `protocol.json`.

| layer | validated | partial | failed |
|---:|---:|---:|---:|
| 0 | 29 | 1 | 0 |
| 8 | 30 | 0 | 0 |
| 16 | 29 | 1 | 0 |

| word | layer | status | lift (bits) | written lift | z | beats all controls | own targets rank | most lifted | fidelity | behaves most like | verbalized |
|---|---:|---|---:|---:|---:|---|---:|---|---:|---|---|
| baby | 0 | validated | +3.34 | +3.34 | 12.3 | yes | 1 | baby | 1.00 | baby | "baby" |
| bird | 0 | validated | +6.05 | +6.05 | 9.6 | yes | 1 | bird | 1.00 | bird | "bird" |
| book | 0 | validated | +3.67 | +3.67 | 9.0 | yes | 1 | book | 1.00 | book | "book" |
| bread | 0 | validated | +6.07 | +6.07 | 21.5 | yes | 1 | bread | 1.00 | bread | "bread" |
| car | 0 | validated | +5.41 | +5.41 | 19.2 | yes | 1 | car | 1.00 | car | "car" |
| coffee | 0 | validated | +5.41 | +5.41 | 10.4 | yes | 1 | coffee | 1.00 | coffee | "coffee" |
| computer | 0 | validated | +4.67 | +4.67 | 13.4 | yes | 1 | computer | 1.00 | computer | "computer" |
| danger | 0 | validated | +5.16 | +5.16 | 20.7 | yes | 1 | danger | 1.00 | danger | "danger" |
| doctor | 0 | validated | +6.37 | +6.37 | 13.4 | yes | 1 | doctor | 1.00 | doctor | "doctor" |
| dog | 0 | validated | +6.16 | +6.16 | 11.1 | yes | 1 | dog | 1.00 | dog | "dog" |
| fire | 0 | validated | +6.27 | +6.27 | 15.6 | yes | 1 | fire | 1.00 | fire | "fire" |
| flower | 0 | validated | +4.62 | +4.62 | 8.4 | yes | 1 | flower | 1.00 | flower | "flower" |
| freedom | 0 | validated | +4.64 | +4.64 | 13.2 | yes | 1 | freedom | 1.00 | freedom | "freedom" |
| garden | 0 | validated | +4.99 | +4.99 | 11.8 | yes | 1 | garden | 1.00 | garden | "garden" |
| horse | 0 | validated | +5.42 | +5.42 | 15.1 | yes | 1 | horse | 1.00 | horse | "horse" |
| king | 0 | validated | +6.42 | +6.42 | 10.0 | yes | 1 | king | 1.00 | king | "king" |
| love | 0 | validated | +3.78 | +3.78 | 6.8 | yes | 1 | love | 1.00 | love | "love" |
| money | 0 | validated | +4.99 | +4.99 | 4.5 | yes | 1 | money | 1.00 | money | "money" |
| moon | 0 | validated | +4.29 | +4.29 | 17.0 | yes | 1 | moon | 1.00 | moon | "moon" |
| mountain | 0 | validated | +2.84 | +2.84 | 13.9 | yes | 1 | mountain | 1.00 | mountain | "mountain" |
| music | 0 | validated | +5.06 | +5.06 | 19.8 | yes | 1 | music | 1.00 | music | "music" |
| ocean | 0 | validated | +4.88 | +4.88 | 18.3 | yes | 1 | ocean | 1.00 | ocean | "ocean" |
| rain | 0 | validated | +5.99 | +5.99 | 14.9 | yes | 1 | rain | 1.00 | rain | "rain" |
| school | 0 | validated | +5.18 | +5.18 | 12.1 | yes | 1 | school | 1.00 | school | "school" |
| time | 0 | partial | +2.51 | +2.51 | 8.6 | yes | 2 | coffee | 1.00 | time | "time" |
| train | 0 | validated | +5.57 | +5.57 | 13.2 | yes | 1 | train | 1.00 | train | "train" |
| tree | 0 | validated | +3.47 | +3.47 | 6.3 | yes | 1 | tree | 1.00 | tree | "tree" |
| truth | 0 | validated | +3.55 | +3.55 | 16.7 | yes | 1 | truth | 1.00 | truth | "truth" |
| war | 0 | validated | +5.94 | +5.94 | 9.7 | yes | 1 | war | 1.00 | war | "war" |
| winter | 0 | validated | +5.98 | +5.98 | 15.7 | yes | 1 | winter | 1.00 | winter | "winter" |
| baby | 8 | validated | +3.45 | +3.34 | 14.6 | yes | 1 | baby | 0.92 | baby | "baby" |
| bird | 8 | validated | +6.19 | +6.05 | 18.4 | yes | 1 | bird | 0.94 | bird | "bird" |
| book | 8 | validated | +3.74 | +3.67 | 15.2 | yes | 1 | book | 0.91 | book | "book" |
| bread | 8 | validated | +6.10 | +6.07 | 11.6 | yes | 1 | bread | 0.94 | bread | "bread" |
| car | 8 | validated | +5.62 | +5.41 | 19.9 | yes | 1 | car | 0.95 | car | "car" |
| coffee | 8 | validated | +5.53 | +5.41 | 23.6 | yes | 1 | coffee | 0.89 | coffee | "coffee" |
| computer | 8 | validated | +4.80 | +4.67 | 16.8 | yes | 1 | computer | 0.95 | computer | "computer" |
| danger | 8 | validated | +5.42 | +5.16 | 15.6 | yes | 1 | danger | 0.94 | danger | "danger" |
| doctor | 8 | validated | +6.83 | +6.37 | 17.7 | yes | 1 | doctor | 0.91 | doctor | "doctor" |
| dog | 8 | validated | +6.15 | +6.16 | 13.1 | yes | 1 | dog | 0.94 | dog | "dog" |
| fire | 8 | validated | +6.32 | +6.27 | 16.9 | yes | 1 | fire | 0.90 | fire | "fire" |
| flower | 8 | validated | +4.89 | +4.62 | 10.6 | yes | 1 | flower | 0.94 | flower | "flower" |
| freedom | 8 | validated | +5.00 | +4.64 | 14.6 | yes | 1 | freedom | 0.95 | freedom | "freedom" |
| garden | 8 | validated | +5.11 | +4.99 | 6.9 | yes | 1 | garden | 0.94 | garden | "garden" |
| horse | 8 | validated | +5.47 | +5.42 | 13.9 | yes | 1 | horse | 0.94 | horse | "horse" |
| king | 8 | validated | +6.43 | +6.42 | 22.9 | yes | 1 | king | 0.93 | king | "king" |
| love | 8 | validated | +3.79 | +3.78 | 11.7 | yes | 1 | love | 0.92 | love | "love" |
| money | 8 | validated | +5.14 | +4.99 | 13.7 | yes | 1 | money | 0.90 | money | "money" |
| moon | 8 | validated | +4.22 | +4.29 | 13.3 | yes | 1 | moon | 0.92 | moon | "moon" |
| mountain | 8 | validated | +3.33 | +2.84 | 12.2 | yes | 1 | mountain | 0.94 | mountain | "mountain" |
| music | 8 | validated | +5.32 | +5.06 | 21.1 | yes | 1 | music | 0.94 | music | "music" |
| ocean | 8 | validated | +5.34 | +4.88 | 11.4 | yes | 1 | ocean | 0.93 | ocean | "ocean" |
| rain | 8 | validated | +6.38 | +5.99 | 20.6 | yes | 1 | rain | 0.95 | rain | "rain" |
| school | 8 | validated | +5.34 | +5.18 | 13.5 | yes | 1 | school | 0.93 | school | "school" |
| time | 8 | validated | +3.04 | +2.51 | 17.1 | yes | 1 | time | 0.81 | time | "time" |
| train | 8 | validated | +5.52 | +5.57 | 14.1 | yes | 1 | train | 0.93 | train | "train" |
| tree | 8 | validated | +3.56 | +3.47 | 10.4 | yes | 1 | tree | 0.94 | tree | "tree" |
| truth | 8 | validated | +4.37 | +3.55 | 10.7 | yes | 1 | truth | 0.90 | truth | "truth" |
| war | 8 | validated | +6.23 | +5.94 | 14.9 | yes | 1 | war | 0.93 | war | "war" |
| winter | 8 | validated | +6.54 | +5.98 | 18.2 | yes | 1 | winter | 0.93 | winter | "winter" |
| baby | 16 | validated | +2.46 | +3.34 | 11.0 | yes | 1 | baby | 0.67 | baby | "baby" |
| bird | 16 | validated | +5.43 | +6.05 | 18.8 | yes | 1 | bird | 0.71 | bird | "bird" |
| book | 16 | validated | +3.30 | +3.67 | 13.8 | yes | 1 | book | 0.66 | book | "book" |
| bread | 16 | validated | +5.46 | +6.07 | 14.7 | yes | 1 | bread | 0.74 | bread | "bread" |
| car | 16 | validated | +4.78 | +5.41 | 30.1 | yes | 1 | car | 0.73 | car | "car" |
| coffee | 16 | validated | +5.00 | +5.41 | 11.6 | yes | 1 | coffee | 0.66 | coffee | "coffee" |
| computer | 16 | validated | +4.32 | +4.67 | 41.9 | yes | 1 | computer | 0.70 | computer | "computer" |
| danger | 16 | validated | +4.96 | +5.16 | 11.2 | yes | 1 | danger | 0.64 | danger | "danger" |
| doctor | 16 | validated | +5.87 | +6.37 | 17.9 | yes | 1 | doctor | 0.68 | doctor | "doctor" |
| dog | 16 | validated | +5.06 | +6.16 | 21.4 | yes | 1 | dog | 0.72 | dog | "dog" |
| fire | 16 | validated | +5.64 | +6.27 | 31.4 | yes | 1 | fire | 0.71 | fire | "fire" |
| flower | 16 | validated | +4.14 | +4.62 | 17.2 | yes | 1 | flower | 0.73 | flower | "flower" |
| freedom | 16 | validated | +4.47 | +4.64 | 23.7 | yes | 1 | freedom | 0.72 | freedom | "freedom" |
| garden | 16 | validated | +5.31 | +4.99 | 14.5 | yes | 1 | garden | 0.73 | garden | "garden" |
| horse | 16 | validated | +5.01 | +5.42 | 17.3 | yes | 1 | horse | 0.69 | horse | "horse" |
| king | 16 | validated | +6.02 | +6.42 | 35.6 | yes | 1 | king | 0.70 | king | "king" |
| love | 16 | validated | +3.07 | +3.78 | 7.7 | yes | 1 | love | 0.67 | love | "love" |
| money | 16 | validated | +4.48 | +4.99 | 23.3 | yes | 1 | money | 0.69 | money | "money -> money" |
| moon | 16 | validated | +3.24 | +4.29 | 12.1 | yes | 1 | moon | 0.70 | moon | "moon" |
| mountain | 16 | validated | +3.16 | +2.84 | 12.0 | yes | 1 | mountain | 0.73 | mountain | "mountain" |
| music | 16 | validated | +5.12 | +5.06 | 26.8 | yes | 1 | music | 0.69 | music | "music" |
| ocean | 16 | validated | +4.90 | +4.88 | 41.5 | yes | 1 | ocean | 0.74 | ocean | "ocean" |
| rain | 16 | validated | +5.75 | +5.99 | 9.2 | yes | 1 | rain | 0.73 | rain | "rain" |
| school | 16 | validated | +5.02 | +5.18 | 25.8 | yes | 1 | school | 0.70 | school | "school" |
| time | 16 | validated | +2.57 | +2.51 | 13.2 | yes | 1 | time | 0.53 | time | "time" |
| train | 16 | validated | +4.96 | +5.57 | 15.7 | yes | 1 | train | 0.71 | train | "train" |
| tree | 16 | partial | +3.00 | +3.47 | 8.9 | yes | 2 | garden | 0.71 | tree | "tree" |
| truth | 16 | validated | +3.97 | +3.55 | 20.6 | yes | 1 | truth | 0.67 | truth | "truth" |
| war | 16 | validated | +5.88 | +5.94 | 12.6 | yes | 1 | war | 0.67 | war | "war" |
| winter | 16 | validated | +5.92 | +5.98 | 29.6 | yes | 1 | winter | 0.72 | winter | "winter" |

## Writing and reading single words, by depth

Means over the 30 concepts. Fidelity: 1 = the vector behaves like the written word, 0 = like the placeholder; random vectors show the floor. Decoding is among 100 candidates.

| layer | mean norm | fidelity, context-mean | fidelity, single-prompt | fidelity, random | behaviour decodes (top-1) | behaviour, top-5 | behaviour, single-prompt | nearest embedding | verbalized | own targets rise most | mean lift (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | 1.00 | 1.00 | 0.33 | 100% | 100% | 100% | 100% | 100% | 97% | +4.96 |
| 2 | 84 | 0.99 | 0.97 | 0.30 | 100% | 100% | 100% | 13% | 100% | 100% | +5.02 |
| 4 | 98 | 0.96 | 0.92 | 0.33 | 100% | 100% | 100% | 10% | 100% | 100% | +5.17 |
| 6 | 105 | 0.94 | 0.90 | 0.31 | 100% | 100% | 100% | 7% | 100% | 97% | +5.17 |
| 8 | 127 | 0.93 | 0.89 | 0.26 | 100% | 100% | 100% | 7% | 100% | 100% | +5.17 |
| 10 | 156 | 0.92 | 0.88 | 0.23 | 100% | 100% | 100% | 7% | 100% | 97% | +5.19 |
| 12 | 161 | 0.86 | 0.80 | 0.25 | 100% | 100% | 100% | 7% | 100% | 97% | +5.17 |
| 14 | 169 | 0.76 | 0.66 | 0.20 | 100% | 100% | 97% | 7% | 100% | 100% | +4.80 |
| 16 | 190 | 0.69 | 0.63 | 0.20 | 100% | 100% | 90% | 7% | 100% | 97% | +4.61 |
| 18 | 195 | 0.61 | 0.59 | -0.01 | 80% | 100% | 70% | 3% | 73% | 93% | +4.33 |
| 20 | 230 | 0.52 | 0.52 | 0.16 | 40% | 90% | 60% | 7% | 10% | 90% | +3.98 |
| 22 | 288 | 0.35 | 0.37 | 0.07 | 3% | 57% | 3% | 13% | 0% | 93% | +3.12 |
| 24 | 361 | 0.12 | 0.13 | 0.03 | 0% | 7% | 0% | 27% | 0% | 77% | +0.96 |
| 26 | 473 | 0.05 | 0.05 | -0.01 | 0% | 7% | 0% | 20% | 0% | 77% | +0.73 |
| 28 | 570 | -0.00 | 0.00 | -0.01 | 0% | 0% | 0% | 27% | 0% | 40% | +0.06 |
| 30 | 640 | 0.00 | 0.00 | 0.00 | 0% | 0% | 0% | 23% | 0% | 0% | +0.00 |

## The deepest layer at which each reader still names the word

Context-mean vectors. A dash means the reader never named the word at any measured layer.

| word | kind | behaviour | verbalization | nearest embedding |
|---|---|---:|---:|---:|
| ocean | concrete | 16 | 18 | 4 |
| fire | concrete | 20 | 18 | 28 |
| dog | concrete | 18 | 18 | 0 |
| music | concrete | 16 | 18 | 28 |
| winter | concrete | 20 | 16 | 0 |
| king | concrete | 18 | 16 | 0 |
| money | concrete | 22 | 18 | 28 |
| doctor | concrete | 16 | 18 | 30 |
| school | concrete | 16 | 18 | 0 |
| car | concrete | 20 | 20 | 0 |
| tree | concrete | 20 | 18 | 30 |
| moon | concrete | 16 | 18 | 28 |
| book | concrete | 16 | 16 | 28 |
| rain | concrete | 20 | 18 | 28 |
| baby | concrete | 20 | 18 | 0 |
| bread | concrete | 18 | 16 | 30 |
| horse | concrete | 20 | 20 | 0 |
| coffee | concrete | 18 | 18 | 30 |
| mountain | concrete | 20 | 18 | 0 |
| garden | concrete | 18 | 18 | 30 |
| computer | concrete | 18 | 16 | 0 |
| bird | concrete | 18 | 20 | 0 |
| train | concrete | 20 | 18 | 30 |
| flower | concrete | 20 | 18 | 30 |
| love | abstract | 18 | 18 | 26 |
| freedom | abstract | 18 | 16 | 24 |
| war | abstract | 18 | 18 | 0 |
| time | abstract | 18 | 16 | 0 |
| danger | abstract | 18 | 16 | 0 |
| truth | abstract | 20 | 18 | 22 |

## What each vector behaves most like

The candidate word whose written form is closest in behaviour (context-mean vectors).

| word | layer 12 | layer 16 | layer 20 | layer 24 | layer 28 |
|---|---|---|---|---|---|
| ocean | ocean | ocean | cloud | letter | letter |
| fire | fire | fire | fire | letter | letter |
| dog | dog | dog | letter | letter | letter |
| music | music | music | letter | letter | letter |
| winter | winter | winter | winter | letter | letter |
| king | king | king | letter | letter | letter |
| money | money | money | money | letter | letter |
| doctor | doctor | doctor | letter | letter | letter |
| school | school | school | letter | letter | letter |
| car | car | car | car | letter | letter |
| tree | tree | tree | tree | letter | letter |
| moon | moon | moon | star | letter | letter |
| book | book | book | letter | letter | letter |
| rain | rain | rain | rain | letter | letter |
| baby | baby | baby | baby | letter | letter |
| bread | bread | bread | egg | letter | letter |
| horse | horse | horse | horse | letter | letter |
| coffee | coffee | coffee | letter | letter | letter |
| mountain | mountain | mountain | mountain | letter | letter |
| garden | garden | garden | tree | letter | letter |
| computer | computer | computer | letter | letter | letter |
| bird | bird | bird | star | letter | letter |
| train | train | train | train | letter | letter |
| flower | flower | flower | flower | letter | letter |
| love | love | love | letter | letter | letter |
| freedom | freedom | freedom | letter | letter | letter |
| war | war | war | letter | letter | letter |
| time | time | time | letter | letter | letter |
| danger | danger | danger | letter | letter | letter |
| truth | truth | truth | truth | letter | letter |

## Random vectors

10 random directions per layer, scaled to the concepts' mean norm there.

| layer | fidelity | behave most like |
|---:|---:|---|
| 0 | 0.33 | letter ×8, mother ×2 |
| 2 | 0.30 | letter ×9, star ×1 |
| 4 | 0.33 | letter ×10 |
| 6 | 0.31 | letter ×10 |
| 8 | 0.26 | letter ×10 |
| 10 | 0.23 | letter ×10 |
| 12 | 0.25 | letter ×10 |
| 14 | 0.20 | letter ×10 |
| 16 | 0.20 | letter ×10 |
| 18 | -0.01 | letter ×10 |
| 20 | 0.16 | letter ×10 |
| 22 | 0.07 | letter ×10 |
| 24 | 0.03 | letter ×10 |
| 26 | -0.01 | letter ×10 |
| 28 | -0.01 | letter ×10 |
| 30 | 0.00 | letter ×10 |

