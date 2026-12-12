"""EXP-004: the neuralese atlas. Runs the EXP-001 protocol on several small open models.

    pip install -e ".[local]"
    python experiments/EXP-004-atlas/run.py
    python experiments/EXP-004-atlas/compare.py > experiments/EXP-004-atlas/results.md

Each model writes results-<slug>.md (the EXP-001 tables) and <slug>.json (every
measurement) next to this script. The depth sweep uses 10 evenly spaced layers so that
models of different depths can be compared at the same relative depth.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / "EXP-001-smollm2-baseline" / "run.py"
SWEEP_STEPS = 10
MODELS = {
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
}


def run(slug, threads):
    model, revision = MODELS[slug]
    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(threads)
    started = time.monotonic()
    # The child writes UTF-8 itself; a binary file keeps shells from re-encoding it.
    with open(HERE / f"results-{slug}.md", "wb") as out:
        subprocess.run(
            [sys.executable, str(PROTOCOL), "--model", model, "--revision", revision,
             "--sweep-steps", str(SWEEP_STEPS), "--json", str(HERE / f"{slug}.json")],
            stdout=out, env=env, check=True,
        )
    print(f"{slug}: {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", metavar="SLUG",
                        help=f"models to run (default: all of {', '.join(MODELS)})")
    parser.add_argument("--jobs", type=int, default=1, help="models to run at once")
    parser.add_argument("--threads", type=int, default=4, help="BLAS threads per model")
    args = parser.parse_args()
    unknown = sorted(set(args.models) - set(MODELS))
    if unknown:
        parser.error(f"unknown model slug(s): {', '.join(unknown)}")
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run, slug, args.threads) for slug in args.models or MODELS]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
