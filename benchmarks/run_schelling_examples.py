"""Time a step of Mesa's Schelling example and of AMBER's two Schelling examples.

All three models put two groups of households on a square grid on which about
``--density`` of the cells are occupied. A household is content when at least
``--threshold`` of its neighbours in the eight surrounding cells belong to
its own group, and a household that is not content moves to an empty cell.

Lanes
-----
``mesa``
    ``mesa.examples.basic.schelling``, the example that ships with Mesa 3. A
    step calls ``step()`` for every household in random order and then
    ``assign_state()`` for every household. The example's ``DataCollector``
    is left out.
``mesa-collector``
    The same example through its own ``model.step()``, which also collects
    four model values and every household's group at each step.
``amber-columns``
    ``examples/schelling_vectorized.py``: a step counts every household's
    neighbours with array operations and moves all households that are not
    content at once.
``amber-households``
    ``examples/segregation_model.py``: a method call per household, with the
    households that are not content moving one after another.

The rules differ in detail. Mesa's example and ``amber-households`` move
households one after another, so a cell that one household leaves can be
taken in the same step; ``amber-columns`` moves them all at once. Mesa's
example counts a household without neighbours as not content, the AMBER
examples as content. The runner therefore compares what a step costs, and
records the share of content households after the last step of each run.

A run builds one model and times ``--steps`` steps one by one. The AMBER
lanes time ``model.run_step()``, which includes the model's reporters; the
first step is counted from the end of ``setup()``. Building the model is not
timed in any lane. Each case runs ``--warmups`` untimed and ``--runs`` timed
repeats with seeds ``--seed``, ``--seed + 1``, ..., rotating the lane order
between repeats.

Example::

    POLARS_MAX_THREADS=4 PYTHONPATH=src python benchmarks/run_schelling_examples.py \\
        --out benchmarks/results/schelling_examples.json
"""
from __future__ import annotations

import argparse
import datetime
import gc
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

import ambr as am

ROOT = Path(__file__).resolve().parents[1]
LANES = ("mesa", "mesa-collector", "amber-columns", "amber-households")


# --- AMBER ------------------------------------------------------------------

def load_example(name):
    """Import ``examples/<name>.py`` without running its ``main()``."""
    spec = importlib.util.spec_from_file_location(f"schelling_example_{name}",
                                                  ROOT / "examples" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def columns_parameters(side, density, threshold):
    return {"grid_size": side, "n": round(side * side * density), "want_similar": threshold}


def households_parameters(side, density, threshold):
    return {"size": side, "density": density, "n_groups": 2, "want_similar": threshold}


def amber_lane(example, model_name, parameters):
    base = getattr(load_example(example), model_name)

    class Timed(base):
        def setup(self):
            super().setup()
            self.setup_finished = time.perf_counter()

    def run(side, density, threshold, steps, seed):
        model = Timed({**parameters(side, density, threshold), "steps": steps, "seed": seed,
                       "show_progress": False})
        seconds = []
        for index in range(steps):
            started = time.perf_counter()
            model.run_step()
            finished = time.perf_counter()
            seconds.append(finished - (model.setup_finished if index == 0 else started))
        happy = model.agents.numpy("happy")
        return seconds, int(happy.size), float(happy.mean())

    return run


# --- Mesa -------------------------------------------------------------------

def mesa_lanes():
    import mesa
    from mesa.examples.basic.schelling.model import Schelling, SchellingScenario

    def lane(collect):
        def run(side, density, threshold, steps, seed):
            model = Schelling(SchellingScenario(height=side, width=side, density=density,
                                                minority_pc=0.5, homophily=threshold, radius=1,
                                                rng=seed))
            seconds = []
            for _ in range(steps):
                started = time.perf_counter()
                if collect:
                    model.step()
                else:
                    model.happy = 0
                    model.agents.shuffle_do("step")
                    model.agents.do("assign_state")
                seconds.append(time.perf_counter() - started)
            return seconds, len(model.agents), model.happy / len(model.agents)

        return run

    return mesa.__version__, {"mesa": lane(False), "mesa-collector": lane(True)}


# --- Protocol ---------------------------------------------------------------

def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def revision():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def relative(path):
    """``path`` relative to the repository, so records hold no local directories."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name


def environment(mesa_version):
    import polars as pl

    return {
        "ambr": am.__version__,
        "ambr_path": relative(Path(am.__file__).parent),
        "revision": revision(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "mesa": mesa_version,
        "thread_limits": {key: os.environ.get(key) for key in
                          ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=list(LANES))
    parser.add_argument("--sides", nargs="+", type=int, default=[10, 30, 100, 300])
    parser.add_argument("--density", type=float, default=0.8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists")

    runners = {}
    if "amber-columns" in args.lanes:
        runners["amber-columns"] = amber_lane("schelling_vectorized", "SchellingModel",
                                              columns_parameters)
    if "amber-households" in args.lanes:
        runners["amber-households"] = amber_lane("segregation_model", "SegregationModel",
                                                 households_parameters)
    mesa_version = None
    if {"mesa", "mesa-collector"} & set(args.lanes):
        mesa_version, lanes = mesa_lanes()
        runners.update({lane: run for lane, run in lanes.items() if lane in args.lanes})
    report = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": environment(mesa_version),
        "protocol": {
            "sides": args.sides, "density": args.density, "threshold": args.threshold,
            "steps": args.steps, "seed": args.seed, "warmups": args.warmups, "runs": args.runs,
            "timing_scope": "the steps of one run, without building the model; the AMBER lanes "
                            "include the model's reporters, and the mesa lane leaves out the "
                            "example's DataCollector",
        },
        "cells": [],
    }
    for side in args.sides:
        cells = {lane: {"lane": lane, "side": side, "samples": []} for lane in args.lanes}
        for repeat in range(args.warmups + args.runs):
            shift = repeat % len(args.lanes)
            for lane in args.lanes[shift:] + args.lanes[:shift]:
                phase = "warmup" if repeat < args.warmups else "timed"
                seed = args.seed + repeat
                gc.collect()
                seconds, households, content = runners[lane](side, args.density, args.threshold,
                                                             args.steps, seed)
                assert len(seconds) == args.steps and households > 0, (lane, side)
                assert 0.0 <= content <= 1.0, (lane, side, content)
                per_step = 1000 * sum(seconds) / args.steps
                cells[lane]["samples"].append({
                    "repeat": repeat, "phase": phase, "seed": seed, "households": households,
                    "content_share": content, "ms_per_step": per_step,
                    "step_ms": [round(1000 * value, 4) for value in seconds]})
                print(f"side={side} {lane} {phase} seed={seed}: {households} households, "
                      f"{per_step:.3f} ms per step, {content:.0%} content", flush=True)
        for cell in cells.values():
            timed = [s for s in cell["samples"] if s["phase"] == "timed"]
            values = [s["ms_per_step"] for s in timed]
            cell.update(households=round(median(s["households"] for s in timed)),
                        median_ms_per_step=median(values), minimum_ms_per_step=min(values),
                        maximum_ms_per_step=max(values),
                        median_content_share=median(s["content_share"] for s in timed))
            report["cells"].append(cell)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
