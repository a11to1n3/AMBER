"""Time two of Mesa's own examples with and without one step in AMBER columns.

The models are those of ``examples/mesa_with_columns.py``: the Game of Life
and Schelling's model as they ship with Mesa 3, and the same Mesa models with
one call replaced by an ``ambr.mesa.columns`` block. Both lanes of a model run
in one process on the same seed, and the runner stops unless they end with the
same state of every agent.

A run builds one model and times ``--steps`` calls of ``model.step()``.
Building the model is not timed. Each size runs ``--warmups`` untimed and
``--runs`` timed repeats with seeds ``--seed``, ``--seed + 1``, ..., and the
lane that goes first alternates.

    python benchmarks/run_mesa_columns.py --out result.json
"""

import argparse
import datetime
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"life": ("ConwaysGameOfLife", "ColumnLife"), "schelling": ("Schelling", "ColumnSchelling")}
LANES = ("mesa", "mesa-with-columns")


def load(path):
    """Import a Python file of the repository by its path."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sides", nargs="+", type=int, default=[10, 30, 100, 300])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists")

    import mesa

    example = load(ROOT / "examples" / "mesa_with_columns.py")
    environment = load(ROOT / "benchmarks" / "run_schelling_examples.py").environment
    report = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": environment(mesa.__version__),
        "protocol": {"sides": args.sides, "steps": args.steps, "seed": args.seed,
                     "warmups": args.warmups, "runs": args.runs,
                     "timing_scope": "calls of model.step(), without building the model"},
        "cells": [],
    }
    for name, classes in MODELS.items():
        build = getattr(example, name)
        for side in args.sides:
            samples = {lane: [] for lane in LANES}
            for repeat in range(args.warmups + args.runs):
                seed, states = args.seed + repeat, {}
                order = list(zip(LANES, classes))
                for lane, class_name in order[::-1] if repeat % 2 else order:
                    model = build(getattr(example, class_name), side, seed)
                    gc.collect()
                    started = time.perf_counter()
                    for _ in range(args.steps):
                        model.step()
                    milliseconds = 1000 * (time.perf_counter() - started) / args.steps
                    states[lane], agents = example.state(model), len(model.agents)
                    samples[lane].append({
                        "phase": "warmup" if repeat < args.warmups else "timed", "seed": seed,
                        "agents": agents, "ms_per_step": milliseconds})
                if states[LANES[0]] != states[LANES[1]]:
                    raise RuntimeError(f"{name}, side {side}, seed {seed}: the end states differ")
            for lane in LANES:
                timed = [s for s in samples[lane] if s["phase"] == "timed"]
                report["cells"].append({
                    "model": name, "lane": lane, "side": side,
                    "agents": round(median(s["agents"] for s in timed)),
                    "median_ms_per_step": median(s["ms_per_step"] for s in timed),
                    "same_end_state": True, "samples": samples[lane]})
            ours, theirs = report["cells"][-1], report["cells"][-2]
            print(f"{name} side={side}: {theirs['median_ms_per_step']:.3f} ms in Mesa, "
                  f"{ours['median_ms_per_step']:.3f} ms with columns", flush=True)
    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
