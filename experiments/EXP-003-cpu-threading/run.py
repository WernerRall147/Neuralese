"""EXP-003: how BLAS threading affects small-model research on a laptop CPU.

Times the numpy engine under different OPENBLAS_NUM_THREADS settings. Each setting runs
in a fresh process, because BLAS reads the variable only when numpy is first imported.

    pip install -e ".[local]"
    python experiments/EXP-003-cpu-threading/run.py > experiments/EXP-003-cpu-threading/results.md

Run it on an otherwise idle machine: timings are sensitive to other load.
"""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

CHILD = r"""
import json, sys, time
import numpy as np
from neuralese.lab.engine import Engine

engine = Engine.load(sys.argv[1], sys.argv[2], offline=True)
short = engine.encode("Once upon a time, there was a little")
long = engine.encode("Once upon a time, there was a little girl who lived in a village near the forest. " * 6)

def best(action, repeats=5):
    action()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)

try:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    blas = f"{blas.get('name')} {blas.get('version', '')}".strip()
except Exception:  # numpy < 1.26 has no mode="dicts"
    blas = "unknown"
print(json.dumps({
    "short_tokens": len(short),
    "long_tokens": len(long),
    "forward_short_ms": best(lambda: engine.forward(short, collect=True)),
    "forward_long_ms": best(lambda: engine.forward(long, collect=True)),
    "generate_20_ms": best(lambda: engine.generate(short, 20, stop_ids=()), repeats=3),
    "blas": blas,
    "numpy": np.__version__,
}))
"""


def measure(threads):
    environment = dict(os.environ)
    for name in THREAD_VARIABLES:
        environment.pop(name, None)
        if threads is not None:
            environment[name] = str(threads)
    completed = subprocess.run(
        [sys.executable, "-c", CHILD, MODEL, REVISION], env=environment,
        capture_output=True, text=True, check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    from neuralese.lab.weights import resolve

    resolve(MODEL, REVISION)  # Download once, outside the timed child processes.
    cpus = os.cpu_count() or 1
    settings = list(dict.fromkeys([None, 1, 2, 4, max(1, cpus // 2), cpus]))
    rows = [(threads, measure(threads)) for threads in settings]
    first = rows[0][1]
    print("# EXP-003 results: BLAS threads and CPU speed\n")
    print(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. {MODEL} @ `{REVISION}`. "
          f"{platform.system()} {platform.machine()}, {platform.processor() or 'unknown CPU'}, "
          f"{cpus} logical CPUs. Python {platform.python_version()}, numpy {first['numpy']}, "
          f"BLAS {first['blas']}.\n")
    print("Best of 5 runs (3 for generation) after one warm-up. Forward passes capture all "
          "31 residual states, as the lens does.\n")
    print(f"| BLAS threads | forward, {first['short_tokens']} tokens | forward, "
          f"{first['long_tokens']} tokens | generate 20 tokens |")
    print("|---|---:|---:|---:|")
    for threads, row in rows:
        label = "library default (unset)" if threads is None else str(threads)
        print(f"| {label} | {row['forward_short_ms']:.0f} ms | {row['forward_long_ms']:.0f} ms | "
              f"{row['generate_20_ms']:.0f} ms |")
    best_short = min(row["forward_short_ms"] for _, row in rows)
    print(f"\nThe library default is {first['forward_short_ms'] / best_short:.1f}× slower than the "
          f"best setting on the {first['short_tokens']}-token forward pass. "
          f"`neuralese-lab` uses min(8, logical CPUs ÷ 2) = {min(8, max(1, cpus // 2))} unless "
          "a thread variable is already set.\n")


if __name__ == "__main__":
    main()
