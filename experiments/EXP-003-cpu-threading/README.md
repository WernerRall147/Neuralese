# EXP-003: BLAS threading and laptop-CPU speed

| | |
|---|---|
| **Question** | How do BLAS thread settings affect the numpy engine on a laptop CPU? |
| **Model** | SmolLM2-135M-Instruct @ `12fd25f7` |
| **Method** | Each `OPENBLAS_NUM_THREADS` setting runs in a fresh process. Best of 5 timed runs after a warm-up (3 for generation) |
| **Supports** | [F-010](../../findings/F-010-blas-threads.md) |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete. Two raw runs: [`results.md`](results.md) and [`results-run2.md`](results-run2.md) |

## Protocol

For each setting (library default, then 1, 2, 4, half the logical CPUs and all logical
CPUs), the script times three workloads:

- a 9-token forward pass that captures all 31 residual states;
- a 115-token forward pass that captures all states;
- 20 greedy generation steps with the KV cache.

Run it on an otherwise idle machine, on AC power.

## Run it

```sh
pip install -e ".[local]"
python experiments/EXP-003-cpu-threading/run.py > experiments/EXP-003-cpu-threading/results.md
```

It takes about 80 seconds.

## Results

| BLAS threads | 9 tokens (run 1 / run 2) | 115 tokens | generate 20 |
|---|---:|---:|---:|
| library default (16) | 553 / 441 ms | 914 / 599 ms | 1446 / 1479 ms |
| 1 | 96 / 73 ms | 465 / 384 ms | 696 / 642 ms |
| 2 | 64 / 51 ms | 344 / 249 ms | 740 / 660 ms |
| 4 | 60 / 48 ms | 305 / 241 ms | 904 / 658 ms |
| 8 (toolkit default here) | 74 / 69 ms | 269 / 285 ms | 995 / 955 ms |
| 16 | 461 / 302 ms | 791 / 1069 ms | 1841 / 1397 ms |

On the reference laptop (AMD Ryzen AI 7 PRO 350, 8 cores and 16 threads, Windows, numpy
2.4.6 with scipy-openblas 0.3.31), the default was about 9× slower than the best setting on
short forward passes, in both runs.

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, AC power | Python 3.11.9, numpy 2.4.6 | Two runs, 2026-12-11 |

Other CPUs, and macOS's Accelerate or Intel MKL builds of numpy, may behave very
differently. Please add your row.
