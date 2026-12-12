"""Time models written the way Mesa models are written, in AMBER and in Mesa.

Each model has an agent class whose ``step()`` method holds the rule, and the
model's step activates every agent once in creation order:
``self.agents.step()`` in AMBER and ``self.agents.do("step")`` in Mesa 3. The
agent code is the same in both frameworks.

Workloads
---------
``decay``
    Each agent updates only its own float field::

        if self.wealth > 0.5:
            self.wealth = self.wealth * 0.99
        else:
            self.wealth = self.wealth + 0.1

    AMBER runs this method as column operations (automatic batching).
``exchange``
    The Boltzmann wealth model: an agent with wealth gives one unit to a
    partner drawn with ``self.model.random.choice`` from a list of the agents.
    With automatic batching, AMBER applies that gift as one sequential pass.
    The pass makes the same draws as the Python loop, which is the
    ``amber-loop`` lane. Both frameworks seed ``model.random`` as
    ``random.Random(seed)`` and draw nothing else from it, so the runs make
    the same draws.

Lanes
-----
``amber``        ``model.run()``, automatic batching on (the default)
``amber-loop``   ``model.run(auto_batch=False)``, one Python call per agent
``mesa``         Mesa 3, ``model.step()`` repeated
``amber-gpu``    ``model.gpu().run()``; ``decay`` only, needs CuPy and a GPU

A run times model construction, agent creation, the steps and the read of
every agent's final ``wealth`` into a NumPy array. Each case runs ``--warmups``
untimed and ``--runs`` timed repeats, rotating the lane order between
repeats. A run that exceeds ``--budget`` seconds stops the lane for larger
populations. The runner checks that repeats of a case end in the same state,
that all lanes end in the same state, and that wealth stays conserved in
``exchange``.

Example::

    PYTHONPATH=src python benchmarks/run_mesa_style.py \\
        --out benchmarks/results/mesa_style.json
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

import ambr as am

ROOT = Path(__file__).resolve().parents[1]
# Windows has no interval timer, so the budget is not enforced there.
HAS_ALARM = hasattr(signal, "setitimer")
WORKLOADS = ("decay", "exchange")
LANES = ("amber", "amber-loop", "mesa", "amber-gpu")


# --- AMBER ------------------------------------------------------------------

class AmberDecayAgent(am.Agent):
    def setup(self):
        self.wealth = 0.25 + (self.id % 40) / 40

    def step(self):
        if self.wealth > 0.5:
            self.wealth = self.wealth * 0.99
        else:
            self.wealth = self.wealth + 0.1


class AmberExchangeAgent(am.Agent):
    def setup(self):
        self.wealth = 1

    def step(self):
        if self.wealth > 0:
            other = self.model.random.choice(self.model.agent_list)
            other.wealth += 1
            self.wealth -= 1


AMBER_AGENTS = {"decay": AmberDecayAgent, "exchange": AmberExchangeAgent}


class AmberModel(am.Model):
    def setup(self):
        self.add_agents(int(self.p["n"]), agent_class=AMBER_AGENTS[self.p["workload"]])
        self.agent_list = list(self.agents)

    def step(self):
        self.agents.step()


def run_amber(workload, n, steps, seed, lane):
    model = AmberModel({"n": n, "workload": workload, "steps": steps, "seed": seed,
                        "show_progress": False})
    if lane == "amber-gpu":
        results = model.gpu().run()
    else:
        results = model.run(auto_batch=lane == "amber")
    wealth = results.agents.sort("id")["wealth"].to_numpy()
    return wealth, results.info.get("auto_batch")


# --- Mesa -------------------------------------------------------------------

def mesa_lane():
    import mesa

    class MesaDecayAgent(mesa.Agent):
        def __init__(self, model, index):
            super().__init__(model)
            self.wealth = 0.25 + (index % 40) / 40

        def step(self):
            if self.wealth > 0.5:
                self.wealth = self.wealth * 0.99
            else:
                self.wealth = self.wealth + 0.1

    class MesaExchangeAgent(mesa.Agent):
        def __init__(self, model, index):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.agent_list)
                other.wealth += 1
                self.wealth -= 1

    agents = {"decay": MesaDecayAgent, "exchange": MesaExchangeAgent}

    class MesaModel(mesa.Model):
        def __init__(self, n, workload, seed):
            super().__init__(rng=seed)
            agents[workload].create_agents(self, n, list(range(n)))
            self.agent_list = list(self.agents)

        def step(self):
            self.agents.do("step")

    def run(workload, n, steps, seed, lane):
        model = MesaModel(n, workload, seed)
        for _ in range(steps):
            model.step()
        dtype = np.float64 if workload == "decay" else np.int64
        return np.fromiter((agent.wealth for agent in model.agent_list), dtype=dtype, count=n), None

    return mesa.__version__, run


# --- Protocol ---------------------------------------------------------------

class BudgetExceeded(Exception):
    pass


def _alarm(signum, frame):
    raise BudgetExceeded


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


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


def environment(lanes, mesa_version):
    import polars as pl

    env = {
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
    if hasattr(os, "sched_getaffinity"):
        env["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    if "amber-gpu" in lanes:
        import cupy as cp

        env["cupy"] = cp.__version__
        env["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=["amber", "amber-loop", "mesa"])
    parser.add_argument("--agents", nargs="+", type=int, default=[1_000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--budget", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists")

    runners = {lane: run_amber for lane in args.lanes if lane.startswith("amber")}
    mesa_version = None
    if "mesa" in args.lanes:
        mesa_version, runners["mesa"] = mesa_lane()
    report = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": environment(args.lanes, mesa_version),
        "protocol": {
            "steps": args.steps, "seed": args.seed, "warmups": args.warmups, "runs": args.runs,
            "budget_seconds": args.budget if HAS_ALARM else None, "agents": args.agents,
            "timing_scope": "model construction, agent creation, steps and the read of every "
                            "agent's final wealth into a NumPy array",
        },
        "cells": [],
        "checks": [],
    }
    if HAS_ALARM:
        signal.signal(signal.SIGALRM, _alarm)
    for workload in args.workloads:
        lanes = [lane for lane in args.lanes if not (lane == "amber-gpu" and workload != "decay")]
        stopped = set()
        for n in args.agents:
            cells = {lane: {"workload": workload, "lane": lane, "n": n, "status": "complete",
                            "samples": []} for lane in lanes if lane not in stopped}
            states = {lane: set() for lane in cells}
            for repeat in range(args.warmups + args.runs):
                shift = repeat % len(lanes)
                for lane in lanes[shift:] + lanes[:shift]:
                    cell = cells.get(lane)
                    if cell is None or cell["status"] != "complete":
                        continue
                    phase = "warmup" if repeat < args.warmups else "timed"
                    gc.collect()
                    started = time.perf_counter()
                    if HAS_ALARM:
                        signal.setitimer(signal.ITIMER_REAL, args.budget)
                    try:
                        wealth, info = runners[lane](workload, n, args.steps, args.seed, lane)
                        seconds = time.perf_counter() - started
                    except BudgetExceeded:
                        seconds = time.perf_counter() - started
                        cell.update(status="budget_exceeded", stop_seconds=seconds)
                        stopped.add(lane)
                        print(f"{workload} {lane} n={n}: stopped after {seconds:.0f} s", flush=True)
                        continue
                    finally:
                        if HAS_ALARM:
                            signal.setitimer(signal.ITIMER_REAL, 0)
                    cell["samples"].append({"repeat": repeat, "phase": phase, "seconds": seconds})
                    states[lane].add(digest(wealth))
                    if info is not None and "auto_batch" not in cell:
                        cell["auto_batch"] = {**info, "fallbacks": [
                            {**entry, "file": relative(entry["file"])} if "file" in entry else entry
                            for entry in info.get("fallbacks", [])]}
                    if workload == "exchange":
                        assert int(wealth.sum()) == n and int(wealth.min()) >= 0, (lane, n)
                    print(f"{workload} {lane} n={n} {phase} {seconds:.3f} s", flush=True)
                    del wealth, info
            for lane, cell in cells.items():
                if cell["status"] == "complete":
                    assert len(states[lane]) == 1, f"repeats of {workload} {lane} n={n} differ"
                    timed = [s["seconds"] for s in cell["samples"] if s["phase"] == "timed"]
                    cell.update(median_s=median(timed), minimum_s=min(timed), maximum_s=max(timed),
                                state_sha256=states[lane].pop())
                report["cells"].append(cell)
            finished = {lane: cell["state_sha256"] for lane, cell in cells.items()
                        if cell["status"] == "complete"}
            check = {"workload": workload, "n": n, "lanes": sorted(finished),
                     "same_final_state": len(set(finished.values())) <= 1}
            report["checks"].append(check)
            print(f"{workload} n={n}: same final state in {check['lanes']}: "
                  f"{check['same_final_state']}", flush=True)
            args.out.write_text(json.dumps(report, indent=1) + "\n")
    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if not all(check["same_final_state"] for check in report["checks"]):
        raise SystemExit("Lanes ended in different states")


if __name__ == "__main__":
    main()
