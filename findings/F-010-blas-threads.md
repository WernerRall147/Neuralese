# F-010: Default BLAS threading makes small-model CPU research about 9× slower

| | |
|---|---|
| **Evidence level** | 1 · measured (two runs) |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7` |
| **Experiment** | [EXP-003](../experiments/EXP-003-cpu-threading/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* On a 16-thread laptop CPU, numpy's default OpenBLAS threading made a 9-token
forward pass of SmolLM2-135M (capturing all 31 residual states) 9.2× and 9.1× slower than
the best setting, in two runs. The best setting was 4 threads, at 60 and 48 ms. For
token-by-token generation, 1 thread was fastest (696 and 642 ms for 20 tokens), and 16
threads were 2–3× slower.

## Evidence

From [`results.md`](../experiments/EXP-003-cpu-threading/results.md) and
[`results-run2.md`](../experiments/EXP-003-cpu-threading/results-run2.md):

| BLAS threads | forward, 9 tokens | forward, 115 tokens | generate 20 tokens |
|---|---:|---:|---:|
| library default | 553 / 441 ms | 914 / 599 ms | 1446 / 1479 ms |
| 1 | 96 / 73 ms | 465 / 384 ms | 696 / 642 ms |
| 4 | 60 / 48 ms | 305 / 241 ms | 904 / 658 ms |
| 8 | 74 / 69 ms | 269 / 285 ms | 995 / 955 ms |
| 16 | 461 / 302 ms | 791 / 1069 ms | 1841 / 1397 ms |

## Interpretation

*Interpreted.* The matrices of a 135M-parameter model are too small to keep 16 threads
busy. Thread start-up and synchronization dominate, especially when every generated token
is a separate small forward pass. Capping threads is what makes laptop-CPU neuralese
research interactive.

`neuralese-lab` caps threads at min(8, logical CPUs ÷ 2), which is 8 here. That avoids the
worst case, but 4 threads was faster in both runs on this machine. Tuning the default is a
good first contribution.

## Limitations

- One CPU and one BLAS build. Absolute times varied by 20–30% between runs.
- Machines with MKL or Apple Accelerate builds of numpy may behave differently.

## Open questions

- What thread count is best across common laptops and BLAS builds? Should the cap depend on
  the workload (forward pass versus generation)?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, AC power, numpy 2.4.6 + scipy-openblas 0.3.31 | Two runs, ratios 9.2× and 9.1× |
