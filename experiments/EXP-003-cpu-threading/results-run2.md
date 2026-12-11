# EXP-003 results: BLAS threads and CPU speed

Generated 2026-12-11 16:44 UTC. HuggingFaceTB/SmolLM2-135M-Instruct @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Windows AMD64, AMD64 Family 26 Model 96 Stepping 0, AuthenticAMD, 16 logical CPUs. Python 3.11.9, numpy 2.4.6, BLAS scipy-openblas 0.3.31.188.0.

Best of 5 runs (3 for generation) after one warm-up. Forward passes capture all 31 residual states, as the lens does.

| BLAS threads | forward, 9 tokens | forward, 115 tokens | generate 20 tokens |
|---|---:|---:|---:|
| library default (unset) | 441 ms | 599 ms | 1479 ms |
| 1 | 73 ms | 384 ms | 642 ms |
| 2 | 51 ms | 249 ms | 660 ms |
| 4 | 48 ms | 241 ms | 658 ms |
| 8 | 69 ms | 285 ms | 955 ms |
| 16 | 302 ms | 1069 ms | 1397 ms |

The library default is 9.1× slower than the best setting on the 9-token forward pass. `neuralese-lab` uses min(8, logical CPUs ÷ 2) = 8 unless a thread variable is already set.

