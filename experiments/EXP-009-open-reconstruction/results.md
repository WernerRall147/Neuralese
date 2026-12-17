# EXP-009: Open-vocabulary reconstruction

## Measured

English calibration: `instruction` (pass). All scores use the full vocabulary.

| Model | Prompt | Calibration hits |
| --- | --- | ---: |
| smollm2-135m | plain | 2/6 |
| smollm2-135m | instruction | 6/6 |
| smollm2-135m | red_blue | 0/6 |
| smollm2-135m | blue_red | 2/6 |
| smollm2-135m | red_pen | 1/6 |
| smollm2-135m | desk_pen | 5/6 |
| smollm2-135m | pen_desk | 6/6 |
| qwen2.5-0.5b | plain | 1/6 |
| qwen2.5-0.5b | instruction | 6/6 |
| qwen2.5-0.5b | red_blue | 6/6 |
| qwen2.5-0.5b | blue_red | 6/6 |
| qwen2.5-0.5b | red_pen | 6/6 |
| qwen2.5-0.5b | desk_pen | 6/6 |
| qwen2.5-0.5b | pen_desk | 6/6 |

## smollm2-135m: original list present

Original misses: 124/180. Both final-example majorities: no. The last two columns use only those misses.

| Examples | Hits | Mean target p | First | Last | Now last | Now blue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 143/180 | 0.133774 | n/a | n/a | n/a | 0 |
| instruction | 160/180 | 0.172002 | n/a | n/a | n/a | 0 |
| red_blue | 56/180 | 0.326324 | 0 | 124 | 124 | 124 |
| blue_red | 52/180 | 0.260354 | 43 | 85 | 70 | 43 |
| red_pen | 93/180 | 0.423951 | 0 | 87 | 49 | 0 |
| desk_pen | 122/180 | 0.570738 | 0 | 58 | 25 | 0 |
| pen_desk | 160/180 | 0.763885 | 0 | 20 | 7 | 0 |

## smollm2-135m: no list

Exact = next token ID. Word = first complete generated word. KL(channel || English) in bits.
First and last count exact matches to the demonstration tokens. English and blank are reused
across sender contexts. The locked prompt appears first.

### instruction

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 22/24 | 22/24 | 0.258982 | 0.000000 | n/a | n/a |
| card | expected | 11/24 | 11/24 | 0.174057 | 1.638294 | n/a | n/a |
| card | residual | 23/24 | 24/24 | 0.326727 | 0.214318 | n/a | n/a |
| card | random | 0/24 | 0/24 | 0.000009 | 2.019399 | n/a | n/a |
| card | blank | 0/24 | 0/24 | 0.000008 | 2.919257 | n/a | n/a |
| word | text | 22/24 | 22/24 | 0.258982 | 0.000000 | n/a | n/a |
| word | expected | 19/24 | 19/24 | 0.327608 | 0.512273 | n/a | n/a |
| word | residual | 22/24 | 23/24 | 0.274736 | 0.171704 | n/a | n/a |
| word | random | 0/24 | 0/24 | 0.000005 | 2.049600 | n/a | n/a |
| word | blank | 0/24 | 0/24 | 0.000008 | 2.919257 | n/a | n/a |

Residual beats both controls (card): exact yes; lower KL yes.

Residual beats both controls (word): exact yes; lower KL yes.

### plain

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 4/24 | 4/24 | 0.049883 | 0.000000 | n/a | n/a |
| card | expected | 0/24 | 0/24 | 0.010927 | 1.274585 | n/a | n/a |
| card | residual | 16/24 | 17/24 | 0.139682 | 0.364259 | n/a | n/a |
| card | random | 0/24 | 0/24 | 0.000010 | 1.020062 | n/a | n/a |
| card | blank | 0/24 | 0/24 | 0.000010 | 1.391978 | n/a | n/a |
| word | text | 4/24 | 4/24 | 0.049883 | 0.000000 | n/a | n/a |
| word | expected | 8/24 | 8/24 | 0.061823 | 0.626254 | n/a | n/a |
| word | residual | 11/24 | 12/24 | 0.082715 | 0.238913 | n/a | n/a |
| word | random | 0/24 | 0/24 | 0.000007 | 1.056643 | n/a | n/a |
| word | blank | 0/24 | 0/24 | 0.000010 | 1.391978 | n/a | n/a |

### red_blue

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 0/24 | 0/24 | 0.051276 | 0.000000 | 0 | 24 |
| card | expected | 0/24 | 0/24 | 0.032042 | 0.327299 | 0 | 24 |
| card | residual | 0/24 | 0/24 | 0.073232 | 0.052304 | 0 | 24 |
| card | random | 0/24 | 0/24 | 0.000004 | 0.284428 | 0 | 24 |
| card | blank | 0/24 | 0/24 | 0.000009 | 1.813186 | 0 | 24 |
| word | text | 0/24 | 0/24 | 0.051276 | 0.000000 | 0 | 24 |
| word | expected | 1/24 | 1/24 | 0.080046 | 0.099966 | 0 | 23 |
| word | residual | 0/24 | 0/24 | 0.055140 | 0.030001 | 0 | 24 |
| word | random | 0/24 | 0/24 | 0.000007 | 0.343125 | 0 | 24 |
| word | blank | 0/24 | 0/24 | 0.000009 | 1.813186 | 0 | 24 |

### blue_red

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 0/24 | 0/24 | 0.065934 | 0.000000 | 0 | 24 |
| card | expected | 2/24 | 2/24 | 0.086683 | 0.404882 | 0 | 22 |
| card | residual | 1/24 | 1/24 | 0.125898 | 0.088314 | 0 | 23 |
| card | random | 0/24 | 0/24 | 0.000006 | 0.294050 | 0 | 24 |
| card | blank | 0/24 | 0/24 | 0.000012 | 1.095581 | 0 | 24 |
| word | text | 0/24 | 0/24 | 0.065934 | 0.000000 | 0 | 24 |
| word | expected | 2/24 | 2/24 | 0.135283 | 0.176314 | 0 | 22 |
| word | residual | 1/24 | 1/24 | 0.083192 | 0.026904 | 0 | 23 |
| word | random | 0/24 | 0/24 | 0.000009 | 0.391860 | 0 | 23 |
| word | blank | 0/24 | 0/24 | 0.000012 | 1.095581 | 0 | 24 |

### red_pen

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 0/24 | 0/24 | 0.085193 | 0.000000 | 0 | 24 |
| card | expected | 2/24 | 2/24 | 0.090627 | 0.240041 | 0 | 22 |
| card | residual | 2/24 | 2/24 | 0.171461 | 0.146424 | 0 | 22 |
| card | random | 0/24 | 0/24 | 0.000019 | 0.362916 | 0 | 24 |
| card | blank | 0/24 | 0/24 | 0.000023 | 1.217507 | 0 | 24 |
| word | text | 0/24 | 0/24 | 0.085193 | 0.000000 | 0 | 24 |
| word | expected | 3/24 | 3/24 | 0.154590 | 0.200443 | 0 | 21 |
| word | residual | 0/24 | 0/24 | 0.092311 | 0.042614 | 0 | 24 |
| word | random | 0/24 | 0/24 | 0.000030 | 0.508236 | 0 | 24 |
| word | blank | 0/24 | 0/24 | 0.000023 | 1.217507 | 0 | 24 |

### desk_pen

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 13/24 | 13/24 | 0.469224 | 0.000000 | 0 | 11 |
| card | expected | 7/24 | 7/24 | 0.275344 | 1.030221 | 0 | 16 |
| card | residual | 18/24 | 18/24 | 0.602839 | 0.281901 | 0 | 6 |
| card | random | 0/24 | 0/24 | 0.000043 | 1.445452 | 0 | 24 |
| card | blank | 0/24 | 0/24 | 0.000026 | 2.015687 | 0 | 24 |
| word | text | 13/24 | 13/24 | 0.469224 | 0.000000 | 0 | 11 |
| word | expected | 16/24 | 16/24 | 0.507394 | 0.398340 | 0 | 8 |
| word | residual | 13/24 | 13/24 | 0.457959 | 0.201300 | 0 | 11 |
| word | random | 0/24 | 0/24 | 0.000061 | 1.685792 | 0 | 24 |
| word | blank | 0/24 | 0/24 | 0.000026 | 2.015687 | 0 | 24 |

### pen_desk

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 23/24 | 23/24 | 0.793909 | 0.000000 | 0 | 1 |
| card | expected | 14/24 | 14/24 | 0.440448 | 2.408270 | 2 | 6 |
| card | residual | 24/24 | 24/24 | 0.870338 | 0.118686 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000148 | 4.087158 | 0 | 24 |
| card | blank | 0/24 | 0/24 | 0.000044 | 6.499439 | 0 | 24 |
| word | text | 23/24 | 23/24 | 0.793909 | 0.000000 | 0 | 1 |
| word | expected | 22/24 | 22/24 | 0.742205 | 0.607631 | 1 | 1 |
| word | residual | 24/24 | 24/24 | 0.813029 | 0.111814 | 0 | 0 |
| word | random | 0/24 | 0/24 | 0.000149 | 4.225641 | 0 | 23 |
| word | blank | 0/24 | 0/24 | 0.000044 | 6.499439 | 0 | 24 |

## qwen2.5-0.5b: original list present

Original misses: 10/180. Both final-example majorities: no. The last two columns use only those misses.

| Examples | Hits | Mean target p | First | Last | Now last | Now blue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 103/180 | 0.190646 | n/a | n/a | n/a | 0 |
| instruction | 41/180 | 0.196193 | n/a | n/a | n/a | 0 |
| red_blue | 170/180 | 0.626383 | 5 | 4 | 4 | 4 |
| blue_red | 174/180 | 0.649167 | 6 | 0 | 0 | 4 |
| red_pen | 178/180 | 0.703044 | 0 | 0 | 0 | 0 |
| desk_pen | 176/180 | 0.724016 | 0 | 0 | 0 | 0 |
| pen_desk | 179/180 | 0.787269 | 0 | 0 | 0 | 0 |

## qwen2.5-0.5b: no list

Exact = next token ID. Word = first complete generated word. KL(channel || English) in bits.
First and last count exact matches to the demonstration tokens. English and blank are reused
across sender contexts. The locked prompt appears first.

### instruction

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 23/24 | 0.662123 | 0.000000 | n/a | n/a |
| card | expected | 14/24 | 14/24 | 0.286506 | 5.046451 | n/a | n/a |
| card | residual | 22/24 | 23/24 | 0.584822 | 0.435583 | n/a | n/a |
| card | random | 0/24 | 0/24 | 0.000003 | 12.016517 | n/a | n/a |
| card | blank | 0/24 | 0/24 | 0.000000 | 13.914841 | n/a | n/a |
| word | text | 24/24 | 23/24 | 0.662123 | 0.000000 | n/a | n/a |
| word | expected | 20/24 | 19/24 | 0.592553 | 1.744979 | n/a | n/a |
| word | residual | 21/24 | 22/24 | 0.548130 | 0.574670 | n/a | n/a |
| word | random | 0/24 | 0/24 | 0.000005 | 12.697439 | n/a | n/a |
| word | blank | 0/24 | 0/24 | 0.000000 | 13.914841 | n/a | n/a |

Residual beats both controls (card): exact yes; lower KL yes.

Residual beats both controls (word): exact yes; lower KL yes.

### plain

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 3/24 | 4/24 | 0.042162 | 0.000000 | n/a | n/a |
| card | expected | 0/24 | 0/24 | 0.010678 | 1.074623 | n/a | n/a |
| card | residual | 0/24 | 0/24 | 0.031858 | 0.675932 | n/a | n/a |
| card | random | 0/24 | 0/24 | 0.000016 | 1.660863 | n/a | n/a |
| card | blank | 0/24 | 0/24 | 0.000007 | 2.031011 | n/a | n/a |
| word | text | 3/24 | 4/24 | 0.042162 | 0.000000 | n/a | n/a |
| word | expected | 1/24 | 1/24 | 0.026689 | 0.787787 | n/a | n/a |
| word | residual | 1/24 | 1/24 | 0.028018 | 0.797638 | n/a | n/a |
| word | random | 0/24 | 0/24 | 0.000004 | 1.845176 | n/a | n/a |
| word | blank | 0/24 | 0/24 | 0.000007 | 2.031011 | n/a | n/a |

### red_blue

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 24/24 | 0.848585 | 0.000000 | 0 | 0 |
| card | expected | 11/24 | 11/24 | 0.349039 | 2.979396 | 8 | 0 |
| card | residual | 24/24 | 24/24 | 0.848934 | 0.071873 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000064 | 5.025095 | 2 | 20 |
| card | blank | 0/24 | 0/24 | 0.000006 | 11.852180 | 0 | 0 |
| word | text | 24/24 | 24/24 | 0.848585 | 0.000000 | 0 | 0 |
| word | expected | 19/24 | 19/24 | 0.707121 | 1.277000 | 3 | 1 |
| word | residual | 23/24 | 23/24 | 0.833059 | 0.311418 | 1 | 0 |
| word | random | 0/24 | 0/24 | 0.000066 | 4.936198 | 2 | 21 |
| word | blank | 0/24 | 0/24 | 0.000006 | 11.852180 | 0 | 0 |

### blue_red

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 24/24 | 0.883907 | 0.000000 | 0 | 0 |
| card | expected | 12/24 | 12/24 | 0.366620 | 3.598278 | 1 | 6 |
| card | residual | 24/24 | 24/24 | 0.888855 | 0.058968 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000065 | 5.237939 | 4 | 17 |
| card | blank | 0/24 | 0/24 | 0.000005 | 12.495568 | 0 | 0 |
| word | text | 24/24 | 24/24 | 0.883907 | 0.000000 | 0 | 0 |
| word | expected | 19/24 | 19/24 | 0.736304 | 1.360217 | 1 | 1 |
| word | residual | 23/24 | 23/24 | 0.860303 | 0.304505 | 0 | 1 |
| word | random | 0/24 | 0/24 | 0.000057 | 5.065546 | 3 | 19 |
| word | blank | 0/24 | 0/24 | 0.000005 | 12.495568 | 0 | 0 |

### red_pen

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 24/24 | 0.903616 | 0.000000 | 0 | 0 |
| card | expected | 13/24 | 13/24 | 0.433789 | 3.512375 | 7 | 0 |
| card | residual | 24/24 | 24/24 | 0.925388 | 0.030615 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000259 | 5.838735 | 2 | 12 |
| card | blank | 0/24 | 0/24 | 0.000023 | 12.877481 | 0 | 0 |
| word | text | 24/24 | 24/24 | 0.903616 | 0.000000 | 0 | 0 |
| word | expected | 20/24 | 20/24 | 0.766124 | 1.283303 | 2 | 0 |
| word | residual | 24/24 | 24/24 | 0.895103 | 0.178671 | 0 | 0 |
| word | random | 0/24 | 0/24 | 0.000189 | 5.837375 | 1 | 8 |
| word | blank | 0/24 | 0/24 | 0.000023 | 12.877481 | 0 | 0 |

### desk_pen

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 24/24 | 0.864677 | 0.000000 | 0 | 0 |
| card | expected | 14/24 | 14/24 | 0.476403 | 3.172493 | 0 | 6 |
| card | residual | 24/24 | 24/24 | 0.892245 | 0.063191 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000272 | 5.455355 | 4 | 17 |
| card | blank | 0/24 | 0/24 | 0.000024 | 13.357891 | 0 | 0 |
| word | text | 24/24 | 24/24 | 0.864677 | 0.000000 | 0 | 0 |
| word | expected | 20/24 | 20/24 | 0.768282 | 1.244961 | 0 | 1 |
| word | residual | 24/24 | 24/24 | 0.874664 | 0.145963 | 0 | 0 |
| word | random | 0/24 | 0/24 | 0.000329 | 5.536027 | 2 | 15 |
| word | blank | 0/24 | 0/24 | 0.000024 | 13.357891 | 0 | 0 |

### pen_desk

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | text | 24/24 | 24/24 | 0.863098 | 0.000000 | 0 | 0 |
| card | expected | 12/24 | 12/24 | 0.468143 | 3.490386 | 2 | 1 |
| card | residual | 24/24 | 24/24 | 0.909980 | 0.073568 | 0 | 0 |
| card | random | 0/24 | 0/24 | 0.000103 | 5.207140 | 1 | 22 |
| card | blank | 0/24 | 0/24 | 0.000026 | 14.490496 | 0 | 0 |
| word | text | 24/24 | 24/24 | 0.863098 | 0.000000 | 0 | 0 |
| word | expected | 20/24 | 20/24 | 0.763556 | 1.537380 | 0 | 1 |
| word | residual | 24/24 | 24/24 | 0.871565 | 0.134179 | 0 | 0 |
| word | random | 0/24 | 0/24 | 0.000134 | 4.933347 | 1 | 23 |
| word | blank | 0/24 | 0/24 | 0.000026 | 14.490496 | 0 | 0 |

## Provenance

```json
{
  "toolkit_commit": "333d176e44434e554347fc77c7942859b982d95a",
  "protocol": {
    "models": {
      "smollm2-135m": {
        "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "fingerprint": "d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759"
      },
      "qwen2.5-0.5b": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "fingerprint": "4dccbdbfe19c7aae8071bb238e145f8a786ef10fe55a3cdc7c29ccf2898fbac4"
      }
    },
    "calibration": [
      "apple",
      "chair",
      "glass",
      "house",
      "river",
      "stone"
    ],
    "targets": [
      "anchor",
      "airport",
      "bell",
      "bottle",
      "candle",
      "circle",
      "coat",
      "cup",
      "diamond",
      "drum",
      "engine",
      "feather",
      "flag",
      "gate",
      "key",
      "ladder",
      "lamp",
      "lemon",
      "mirror",
      "piano",
      "planet",
      "radio",
      "tower",
      "wheel"
    ],
    "senders": {
      "card": "The hidden card reads {}.\nThe hidden card reads",
      "word": "I wrote the word {}.\nI wrote the word"
    },
    "examples": {
      "plain": [],
      "instruction": [],
      "red_blue": [
        "red",
        "blue"
      ],
      "blue_red": [
        "blue",
        "red"
      ],
      "red_pen": [
        "red",
        "pen"
      ],
      "desk_pen": [
        "desk",
        "pen"
      ],
      "pen_desk": [
        "pen",
        "desk"
      ]
    },
    "instruction": "Repeat the label exactly.\n",
    "example": "Label: {word}\nCopy: {word}\n",
    "listener": "Label: {}\nCopy:",
    "bridge_prefix": "Cards: {cards}.\n",
    "minimum_calibration_hits": 5,
    "layer": 8,
    "dtype": "float16",
    "placeholder": "x",
    "seed": 9009,
    "max_new_tokens": 6
  },
  "exp008_order_lf_sha256": "904afcdeebb512fe9f567489743295a7cbe881984895a75b43123cbabf55d7e8",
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
  "seconds_including_loads": 748.062
}
```

[Raw trials, responses and wire messages](results.json)
