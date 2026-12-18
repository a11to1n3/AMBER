#!/usr/bin/env python3
"""Case study: why do wealth distributions grow fat tails?

Agents meet in pairs and trade. Each agent keeps a fixed fraction of its
wealth, its saving rate, and the pair splits the rest at random. Three
results from econophysics follow from this one rule:

* With no saving, wealth settles to an exponential (Boltzmann-Gibbs) law
  whose Gini coefficient is 1/2 (Dragulescu and Yakovenko 2000).
* When everyone saves the same fraction ``lam`` (Chakraborti and Chakrabarti
  2000), the law is close to a gamma distribution of shape
  ``1 + 3 lam / (1 - lam)`` (Patriarca, Chakraborti and Kaski 2004).
* When saving rates differ from agent to agent, uniformly between 0 and 1,
  the richest agents follow a Pareto law with exponent 1 (Chatterjee,
  Chakrabarti and Manna 2004).

The case study checks the three laws and then measures how long an economy
with differing saving rates takes to settle, and at what inequality.
``mean_field`` iterates the equation for each agent's mean wealth;
``WealthExchange`` simulates the trades.

Run the whole study, as on the documentation page, and write its record::

    python examples/wealth_tails.py --out docs/science/data/wealth_tails.json          # CPU
    python examples/wealth_tails.py --gpu --out docs/science/data/wealth_tails.json    # GPU

``--small`` runs a short version in a few seconds.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone

import numpy as np

import ambr as am


class WealthExchange(am.Model):
    """Pairs of agents trade; each keeps its saving rate and splits the rest.

    ``economies`` independent economies of ``n`` agents each are simulated in
    one agent table: agents trade only within their own economy. One step is
    one round in which every agent trades once.
    """

    params = {
        "n": (int, 100_000),        # agents per economy (even)
        "economies": (int, 1),      # economies simulated side by side
        "saving": (str, "none"),    # "none", "fixed" or "random"
        "lam": (float, 0.5),        # the saving rate when saving="fixed"
        "records": (int, 30),       # log-spaced steps at which to record
    }

    def setup(self):
        size, count = self.p.n, self.p.economies
        if size % 2:
            raise ValueError("n must be even, so that every agent has a partner")
        total = size * count
        if self.p.saving == "random":
            saving = self.rng.random(total)
        elif self.p.saving == "fixed":
            saving = np.full(total, self.p.lam)
        elif self.p.saving == "none":
            saving = np.zeros(total)
        else:
            raise ValueError(f"unknown saving {self.p.saving!r}")
        self.add_agents(
            total,
            economy=np.repeat(np.arange(count), size),
            wealth=np.ones(total),
            saving=saving,
        )
        marks = np.geomspace(1, self.p.steps, self.p.records) if self.p.records else []
        self.marks = {int(t) for t in np.unique(np.round(marks))}

    def step(self):
        xp = self.xp
        wealth, saving = self.agents.array("wealth", "saving")
        count, size = self.p.economies, self.p.n
        # Shuffle the agents of each economy and pair neighbours.
        order = shuffle_rows(self.rng, xp, count, size) + xp.arange(count)[:, None] * size
        i, j = order[:, 0::2].ravel(), order[:, 1::2].ravel()
        share = self.rng.random(i.size)
        pot = (1 - saving[i]) * wealth[i] + (1 - saving[j]) * wealth[j]
        new = wealth.copy()
        new[i] = saving[i] * wealth[i] + share * pot
        new[j] = saving[j] * wealth[j] + (1 - share) * pot
        self.agents.wealth = new

    def update(self):
        if self.t not in self.marks:
            return
        xp = self.xp
        wealth, saving = self.agents.array("wealth", "saving")
        rows = wealth.reshape(self.p.economies, self.p.n)
        self.record_model("gini", float(gini(rows, xp).mean()))
        self.record_model("top1", float(top_share(rows, 0.01, xp).mean()))
        # The mean wealth of an agent who saves nothing (see mean_field).
        self.record_model("c", float(((1 - saving) * wealth).mean()))


def shuffle_rows(rng, xp, count, size):
    """``count`` random orders of ``0 .. size-1``, one per row."""
    if xp is np:
        return rng.permuted(np.broadcast_to(np.arange(size), (count, size)), axis=1)
    # CuPy's generator cannot shuffle; sorting random keys does the same.
    return xp.argsort(rng.random((count, size)), axis=1)


# -- Measures ------------------------------------------------------------------


def gini(rows, xp=np):
    """Gini coefficient of each row of a 2-D array of wealth."""
    rows = xp.sort(xp.atleast_2d(rows), axis=1)
    n = rows.shape[1]
    rank = 2 * xp.arange(1, n + 1) - n - 1
    return (rows * rank).sum(axis=1) / (n * rows.sum(axis=1))


def top_share(rows, fraction=0.01, xp=np):
    """Share of the wealth of each row owned by its richest ``fraction``."""
    rows = xp.sort(xp.atleast_2d(rows), axis=1)
    k = max(1, int(round(fraction * rows.shape[1])))
    return rows[:, -k:].sum(axis=1) / rows.sum(axis=1)


# -- Theory --------------------------------------------------------------------


def gamma_shape(lam):
    """Shape of the gamma law for a common saving rate ``lam``."""
    return 1 + 3 * lam / (1 - lam)


def gamma_gini(shape):
    """Gini coefficient of a gamma distribution of the given shape."""
    return math.exp(math.lgamma(shape + 0.5) - math.lgamma(shape + 1)) / math.sqrt(math.pi)


def mean_field(x, steps, weights=None, marks=()):
    """Iterate the mean wealth of agents whose saving rates are ``1 - x``.

    An agent with saving rate ``lam`` keeps ``lam`` of its wealth ``w`` and
    puts the rest in the pot. It takes back half the pot on average, so per
    round its mean wealth ``m`` changes by ``(c - (1 - lam) m) / 2``, where
    ``c`` is the mean of ``(1 - lam) w`` over all agents. In equilibrium
    ``m = c / (1 - lam)``: the thriftier the agent, the richer, and an agent
    who saves nothing has mean wealth ``c``. An agent reaches that level
    within a few times ``2 / (1 - lam)`` rounds.

    ``x`` holds ``1 - lam`` of each agent (or of quadrature points, with
    ``weights``). Returns, for each step in ``marks``, ``c`` and the share of
    the richest 1%.
    """
    x = np.asarray(x, dtype=float)
    w = np.full(x.size, 1.0 / x.size) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    m = np.ones_like(x)
    order = np.argsort(x)  # richest first in the mean field: smallest 1 - lam
    out = {}
    marks = set(int(t) for t in marks)
    for t in range(1, steps + 1):
        c = float(w @ (x * m))
        m += (c - x * m) / 2
        if t in marks:
            mass = w[order] * m[order]
            top = np.searchsorted(np.cumsum(w[order]), 0.01, side="left")
            share = mass[:top].sum() + (0.01 - w[order][:top].sum()) * m[order][top]
            out[t] = {"c": float(w @ (x * m)), "top1": float(share / mass.sum())}
    return out


def continuum(points=1500, smallest=1e-12):
    """Quadrature points for saving rates spread uniformly over [0, 1)."""
    edges = np.concatenate([[0.0], np.geomspace(smallest, 1.0, points)])
    return (edges[1:] + edges[:-1]) / 2, np.diff(edges)


# -- The study -----------------------------------------------------------------


QUIET = {"show_progress": False}


def check_laws(small=False, device="cpu"):
    """No saving gives an exponential law; equal saving gives a gamma law."""
    size = 20_000 if small else 1_000_000
    steps = 300 if small else 2_000
    out = {"n": size, "steps": steps, "rates": []}
    for lam in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9):
        saving = "none" if lam == 0 else "fixed"
        model = WealthExchange({"n": size, "saving": saving, "lam": lam, "steps": steps,
                                "records": 0, "seed": 1, **QUIET})
        wealth = _run(model, device).agents["wealth"].to_numpy()
        shape = gamma_shape(lam)
        out["rates"].append({
            "lam": lam,
            "gini": float(gini(wealth)[0]),
            "gini_theory": gamma_gini(shape),
            "shape": shape,
        })
        if lam == 0:
            edges = np.linspace(0, 6, 31)
            density, _ = np.histogram(wealth, bins=edges, density=True)
            out["exponential"] = {"edges": edges.tolist(), "density": density.tolist()}
    return out


def tail_snapshots(small=False, device="cpu"):
    """Differing saving rates: wealth against 1 / (1 - lam), and the tail."""
    size = 100_000 if small else 10_000_000
    times = (10, 100) if small else (10, 100, 1_000, 10_000)

    class Snapshots(WealthExchange):
        def update(self):
            super().update()
            if self.t in times:
                wealth, saving = self.agents.array("wealth", "saving")
                self.snapshots[self.t] = _snapshot(am.to_host(wealth), am.to_host(saving))

    model = Snapshots({"n": size, "saving": "random", "steps": max(times), "records": 0,
                       "seed": 2, **QUIET})
    model.snapshots = {}
    started = time.perf_counter()
    _run(model, device)
    return {"n": size, "seconds": time.perf_counter() - started,
            "snapshots": {str(t): model.snapshots[t] for t in times}}


def _snapshot(wealth, saving):
    x = 1 - saving
    bins = np.geomspace(1, 1 / x.min(), 25)
    which = np.digitize(1 / x, bins)
    inverse, mean = [], []
    for b in np.unique(which):
        members = which == b
        if members.sum() >= 20:
            inverse.append(float((1 / x[members]).mean()))
            mean.append(float(wealth[members].mean()))
    levels = np.geomspace(0.01, wealth.max(), 60)
    ranked = np.sort(wealth)
    above = 1 - np.searchsorted(ranked, levels, side="right") / ranked.size
    return {
        "c": float((x * wealth).mean()),
        "inverse": inverse,
        "mean": mean,
        "levels": levels.tolist(),
        "above": above.tolist(),
        "richest": float(wealth.max()),
    }


def settling(small=False, device="cpu"):
    """Share of the richest 1% over time, for economies of different sizes."""
    steps = 2_000 if small else 100_000
    sizes = ((1_000, 20), (10_000, 2)) if small else (
        (1_000, 1_000), (10_000, 100), (100_000, 10), (1_000_000, 1))
    runs = []
    for size, count in sizes:
        # 8 records per factor of 10 in rounds, so that every power of 10 is one.
        records = 8 * round(math.log10(steps)) + 1
        model = WealthExchange({"n": size, "economies": count, "saving": "random",
                                "steps": steps, "records": records, "seed": 3, **QUIET})
        started = time.perf_counter()
        result = _run(model, device)
        seconds = time.perf_counter() - started
        log = result.model.drop_nulls("top1")
        saving = result.agents.sort("id")["saving"].to_numpy().reshape(count, size)
        runs.append({
            "n": size,
            "economies": count,
            "seconds": seconds,
            "t": log["t"].to_list(),
            "top1": log["top1"].to_list(),
            "gini": log["gini"].to_list(),
            "c": log["c"].to_list(),
            # The equilibrium of the mean-field equation for these saving rates.
            "settled_top1": float(np.mean([settled_top1(1 - s) for s in saving])),
        })
    x, weights = continuum()
    # The same rounds as the runs, and on to 10 times as many.
    marks = np.unique(np.round(np.geomspace(1, 10 * steps, 8 * round(math.log10(10 * steps)) + 1)))
    theory = mean_field(x, int(marks[-1]), weights, marks)
    # How much the settled level varies between draws of the saving rates.
    draws = np.random.default_rng(5)
    spread = []
    for size, count in sizes:
        levels = [settled_top1(draws.random(size)) for _ in range(min(10_000, 10**8 // size))]
        spread.append({"n": size, "draws": len(levels), "mean": float(np.mean(levels)),
                       "sd": float(np.std(levels, ddof=1))})
    return {"steps": steps, "runs": runs, "spread": spread,
            "infinite": {"t": [int(t) for t in theory],
                         "top1": [v["top1"] for v in theory.values()],
                         "c": [v["c"] for v in theory.values()]}}


def settled_top1(x):
    """Share of the richest 1% once every agent has reached c / (1 - lam).

    ``x`` holds ``1 - lam`` of each agent of one economy.
    """
    inverse = np.sort(1 / x)
    k = max(1, int(round(0.01 * x.size)))
    return inverse[-k:].sum() / inverse.sum()


def _run(model, device):
    return (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "wealth_tails",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "laws": check_laws(args.small, device),
        "tail": tail_snapshots(args.small, device),
        "settling": settling(args.small, device),
    }
    record["seconds"] = time.perf_counter() - started
    for rate in record["laws"]["rates"]:
        print(f"lam={rate['lam']:.1f}  Gini {rate['gini']:.4f}  gamma law {rate['gini_theory']:.4f}")
    for run in record["settling"]["runs"]:
        print(f"n={run['n']:>10,} x {run['economies']:>5}  richest 1% own "
              f"{run['top1'][-1]:.1%} after {run['t'][-1]:,} rounds "
              f"(settled: {run['settled_top1']:.1%})  {run['seconds']:.0f} s")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=1)
    return record


def _gpu_name():
    import cupy

    return cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()


if __name__ == "__main__":
    main()
