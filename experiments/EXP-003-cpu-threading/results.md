# EXP-003 results: BLAS threads and CPU speed

Generated 2026-12-11 16:42 UTC. HuggingFaceTB/SmolLM2-135M-Instruct @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Windows AMD64, AMD64 Family 26 Model 96 Stepping 0, AuthenticAMD, 16 logical CPUs. Python 3.11.9, numpy 2.4.6, BLAS scipy-openblas 0.3.31.188.0.

Best of 5 runs (3 for generation) after one warm-up. Forward passes capture all 31 residual states, as the lens does.

| BLAS threads | forward, 9 tokens | forward, 115 tokens | generate 20 tokens |
|---|---:|---:|---:|
| library default (unset) | 553 ms | 914 ms | 1446 ms |
| 1 | 96 ms | 465 ms | 696 ms |
| 2 | 64 ms | 344 ms | 740 ms |
| 4 | 60 ms | 305 ms | 904 ms |
| 8 | 74 ms | 269 ms | 995 ms |
| 16 | 461 ms | 791 ms | 1841 ms |

The library default is 9.2× slower than the best setting on the 9-token forward pass. `neuralese-lab` uses min(8, logical CPUs ÷ 2) = 8 unless a thread variable is already set.

