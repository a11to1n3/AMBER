#!/usr/bin/env python3
"""Case study: when do neighbours cooperate?

Cooperating helps the neighbours and costs oneself. Where everyone meets
everyone, those who do not cooperate do better and cooperation dies out. Nowak
and May (1992) let people live on a grid, where each copies the most
successful neighbour, and found that cooperation survives in changing
patterns. Huberman and Glance (1993) replied that the patterns come from the
clock of the computer: if people act one after the other, cooperation is gone.

The case study has two parts:

``grid``      the model of Nowak and May, with a share of the people acting at
              the same moment that goes from everyone down to one in a hundred
``networks``  people who copy a neighbour at random, the better ones more
              often, on five small networks; Allen et al. (2017) proved for
              which benefit a cooperator then spreads

Run the whole study, as on the documentation page, and write its record::

    python examples/cooperation.py --gpu --out docs/science/data/cooperation.json

``--small`` runs a short version in about a minute.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import time
from datetime import datetime, timezone

import numpy as np

import ambr as am


class Grid(am.Model):
    """People on square grids without edges, one grid per value of ``temptation``.

    Everyone meets the eight neighbours and oneself. A cooperator gets 1 from
    each cooperator, a defector gets the ``temptation``, and nobody gets anything from a
    defector. Whoever acts then copies the strategy of the highest score around,
    and keeps the own one if both strategies reach it.
    """

    params = {
        "size": (int, 100),        # people along each side of a grid
        "at_once": (float, 1.0),   # share of the people who act at the same moment
        "defectors": (float, 0.1)  # share at the start; 0 for a single one in the middle
    }

    def setup(self):
        shape = (len(self.p.temptation), self.p.size, self.p.size)
        if self.p.defectors > 0:
            cooperates = self.rng.random(shape) >= self.p.defectors
        else:
            cooperates = np.ones(shape, bool)
            cooperates[:, self.p.size // 2, self.p.size // 2] = False
        self.add_agents(cooperates.size, cooperates=cooperates.ravel().astype(np.int8))  # 1 or 0
        self.share = []  # of cooperators, for each temptation

    def step(self):
        xp, size = self.xp, self.p.size
        cooperates = self.agents.array("cooperates").reshape(-1, size, size) > 0
        temptation = xp.asarray(self.p.temptation)[:, None, None]
        score = around(xp, cooperates.astype(float), xp.add) * xp.where(cooperates, 1.0, temptation)
        best = around(xp, xp.where(cooperates, score, -1.0), xp.maximum)
        best_defector = around(xp, xp.where(cooperates, -1.0, score), xp.maximum)
        after = xp.where(best == best_defector, cooperates, best > best_defector)
        if self.p.at_once < 1:
            after = xp.where(self.rng.random(after.shape) < self.p.at_once, after, cooperates)
        self.agents.cooperates = after.ravel().astype(xp.int8)
        self.share.append(after.mean(axis=(1, 2)))


def around(xp, values, combine):
    """Combine the values of everyone with those of the eight neighbours."""
    for axis in (1, 2):
        values = combine(combine(values, xp.roll(values, 1, axis)), xp.roll(values, -1, axis))
    return values


class Takeover(am.Model):
    """One cooperator in each of many copies of a network.

    One person at a time, picked at random, gives up the own strategy and copies
    a neighbour, picked in proportion to ``1 + strength * payoff``. The payoff is
    the share of cooperators among the neighbours times ``b``, less the cost 1 for
    cooperating oneself. In one step this happens as often as the network has
    people. A copy is settled once all its people do the same.
    """

    params = {
        "copies": (int, 1_000),
        "b": (float, 5.0),
        "strength": (float, 0.025),  # of the payoff against chance
    }

    def setup(self):
        people, copies = len(self.p.network), self.p.copies
        cooperates = np.zeros((copies, people), bool)
        first = self.rng.integers(0, people, copies)
        cooperates[np.arange(copies), first] = True
        self.add_agents(copies * people, cooperates=cooperates.ravel().astype(np.int8))  # 1 or 0
        self.open = np.arange(copies)  # the copies that are not settled

    def step(self):
        if len(self.open) == 0:
            return
        xp, rng = self.xp, self.rng
        if self.t == 0:
            self.open = xp.asarray(self.open)
            self.ties = xp.asarray(self.p.network, dtype=float)
            self.meets = self.ties / self.ties.sum(axis=1, keepdims=True)
        people = len(self.ties)
        everyone = self.agents.array("cooperates").reshape(-1, people).copy()
        cooperates, rows = everyone[self.open].astype(float), xp.arange(len(self.open))
        for _ in range(people):
            payoff = self.p.b * cooperates @ self.meets.T - cooperates
            person = rng.integers(0, people, len(rows))
            chance = xp.cumsum(self.ties[person] * (1 + self.p.strength * payoff), axis=1)
            pick = rng.random(len(rows)) * chance[:, -1]
            model = (chance <= pick[:, None]).sum(axis=1)
            cooperates[rows, person] = cooperates[rows, model]
        everyone[self.open] = cooperates.astype(everyone.dtype)
        self.agents.cooperates = everyone.ravel()
        number = cooperates.sum(axis=1)
        self.open = self.open[(number > 0) & (number < people)]


# -- Theory --------------------------------------------------------------------


def critical_benefit(network):
    """The benefit above which one cooperator spreads better than by chance, for a cost of 1.

    Allen et al. (2017): ``t2 / (t3 - t1)``, if ``t3`` exceeds ``t1``. To find ``tk``, choose a
    person in proportion to the number of neighbours, take a random walk of ``k`` steps from
    there, and put one walker at each end. In each step one of the two, picked at random,
    moves to a random neighbour. ``tk`` is the mean number of steps until they meet. Returns
    the benefit with ``t1, t2, t3``."""
    ties = np.asarray(network, dtype=float)
    n, degree = len(ties), ties.sum(axis=1)
    walk = ties / degree[:, None]
    # Meeting times: m_ij = 1 + (sum_k walk_ik m_kj + walk_jk m_ik) / 2, and m_ii = 0.
    one = np.eye(n)
    system = np.eye(n * n) - (np.kron(walk, one) + np.kron(one, walk)) / 2
    right = np.ones(n * n)
    same = np.arange(n) * (n + 1)
    system[same], right[same] = np.eye(n * n)[same], 0
    meet = np.linalg.solve(system, right).reshape(n, n)
    start, steps, times = degree / degree.sum(), np.eye(n), []
    for _ in range(3):
        steps = steps @ walk
        times.append(float(start @ (steps * meet).sum(axis=1)))
    t1, t2, t3 = times
    return (t2 / (t3 - t1) if abs(t3 - t1) > 1e-9 else math.inf), times


def takeover_theory(network, b, strength):
    """The chance that one cooperator takes over, for a small ``strength``.

    It equals ``1 / n`` by pure chance."""
    _, (t1, t2, t3) = critical_benefit(network)
    return (1 + strength / 2 * (b * (t3 - t1) - t2)) / len(network)


# The scores of a cooperator are 1 to 9, those of a defector the temptation times 0 to 8. Who
# wins changes only where the temptation passes one of these ratios, so one from each gap is enough.
RATIOS = sorted({i / j for j in range(1, 9) for i in range(1, 10) if 1 < i / j <= 2.25})
TEMPTATIONS = [(low + high) / 2 for low, high in zip([1.0, *RATIOS], RATIOS)]


def networks():
    """Small networks: 1 where two people are tied, 0 elsewhere."""
    import networkx as nx

    stars = nx.disjoint_union(nx.star_graph(19), nx.star_graph(19))
    stars.add_edge(0, 20)  # the two centres
    graphs = {
        "ring": nx.cycle_graph(50),
        "two stars": stars,
        "families": nx.florentine_families_graph(),  # marriages in Florence around 1430
        "grid": nx.grid_2d_graph(7, 7, periodic=True),
        "karate club": nx.karate_club_graph(),  # friendships in a club (Zachary 1977)
        "star": nx.star_graph(19),
    }
    return {name: nx.to_numpy_array(graph, weight=None) for name, graph in graphs.items()}


# -- The study -----------------------------------------------------------------


def run(model, device):
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    model.run()
    gc.collect()  # free the memory of earlier models
    return model


def share_on_grid(device, temptation, rounds, at_once, last, **params):
    """Share of cooperators for each temptation, averaged over the last rounds.

    In one round everyone acts once on average."""
    model = run(Grid({"temptation": temptation, "at_once": at_once, "steps": round(rounds / at_once),
                      "show_progress": False, **params}), device)
    share = np.array([am.to_host(row) for row in model.share])
    return share, share[-round(last / at_once):].mean(axis=0)


def temptations(small, device):
    """The share of cooperators for every temptation that matters, with fewer and fewer acting at once."""
    size, rounds = (60, 60) if small else (500, 1_000)
    rows = []
    for at_once in (1.0, 0.5) if small else (1.0, 0.5, 0.1, 0.01):
        share = share_on_grid(device, TEMPTATIONS, rounds, at_once, 50, size=size, seed=1)[1]
        rows.append({"at_once": at_once, "share": share.tolist()})
    return {"size": size, "rounds": rounds, "temptation": TEMPTATIONS, "ratios": RATIOS, "rows": rows}


def starts(small, device, temptation=1.775):
    """The share of cooperators just below 1.8 for starts with more and more defectors."""
    size, rounds, grids = (60, 60, 2) if small else (500, 1_000, 8)
    rows = []
    for defectors in (0.1, 0.9) if small else (0.1, 0.5, 0.8, 0.9):
        for at_once in (1.0, 0.5) if small else (1.0, 0.5, 0.1, 0.01):
            share = share_on_grid(device, [temptation] * grids, rounds, at_once, 50, size=size,
                                  defectors=defectors, seed=4)[1]
            rows.append({"defectors": defectors, "at_once": at_once, "share": share.tolist()})
            print(f"start with {defectors:.0%} defectors, {at_once}: {np.round(share, 2)}", flush=True)
    return {"size": size, "rounds": rounds, "temptation": temptation, "rows": rows}


def clock(small, device, temptation=1.9):
    """The share of cooperators for one temptation against the share of people who act at once."""
    sizes, rounds = ((60,), 100) if small else ((250, 1_000), 10_000)
    steps = (1.0, 0.9, 0.8) if small else (
        1.0, 0.98, 0.96, 0.94, 0.92, 0.9, 0.89, 0.88, 0.875, 0.87, 0.865, 0.86, 0.85, 0.84, 0.82, 0.8)
    rows = []
    for size in sizes:
        grids = 1 if size == sizes[-1] else 16  # the same number of people
        for at_once in steps:
            share, mean = share_on_grid(device, [temptation] * grids, rounds, at_once, rounds / 10,
                                        size=size, seed=2)
            rows.append({"size": size, "at_once": at_once, "share": float(mean.mean()),
                         "alive": int((share[-1] > 0).sum()), "grids": grids})
            print(f"clock {size} {at_once}: {mean.mean():.3f}", flush=True)
    return {"temptation": temptation, "rounds": rounds, "rows": rows}


def pictures(small, device, temptation=1.9):
    """Grids to look at: who cooperates now (1) and in the step before (2)."""
    shots = []
    for name, rounds, at_once, params in (
            ("one defector", 60, 1.0, {"size": 141, "defectors": 0.0}),
            ("random", 200, 1.0, {"size": 141, "seed": 3}),
            ("random, half at once", 8, 0.5, {"size": 141, "seed": 3})):
        now, before = (
            run(Grid({"temptation": [temptation], "at_once": at_once, "steps": round(rounds / at_once) - back,
                      "show_progress": False, **params}), device
                ).agents_df["cooperates"].to_numpy().astype(int) for back in (0, 1))
        shots.append({"name": name, "rounds": rounds, "at_once": at_once, "size": params["size"],
                      "cells": "".join(map(str, now + 2 * before))})
    return {"temptation": temptation, "shots": shots}


def takeover(device, network, b, strength, copies, seed):
    """Number of copies that one cooperator took over."""
    people = len(network)
    model = run(Takeover({"network": network, "copies": copies, "b": b, "strength": strength,
                          "seed": seed, "steps": 100 * people, "show_progress": False}), device)
    if len(model.open):
        raise RuntimeError("the run ended before every copy was settled")
    return int(model.agents_df["cooperates"].to_numpy()[::people].sum())


def spread(small, device):
    """How often one cooperator takes over, for benefits around the critical one."""
    rows, seed = [], 5
    for name, network in networks().items():
        people = len(network)
        critical, times = critical_benefit(network)
        if small and name not in ("two stars", "families", "star"):
            continue
        around_it = [critical * f for f in (0.0, 0.5, 1.0, 1.5, 2.0)]
        for strength in (0.025, 0.2):
            scan = []
            for b in around_it if math.isfinite(critical) else (2.0, 5.0, 10.0):
                copies = 2_000 if small else 1_000_000
                batch = min(copies, 10_000_000 // people)
                done = wins = 0
                while done < copies:
                    size = min(batch, copies - done)
                    wins += takeover(device, network, b, strength, size, seed=seed)
                    seed += 1
                    done += size
                rate = wins / copies
                scan.append({"b": b, "copies": copies, "relative": rate * people,
                             "se": math.sqrt(rate * (1 - rate) / copies) * people,
                             "theory": takeover_theory(network, b, strength) * people})
            rows.append({"network": name, "people": people, "ties": int(network.sum() / 2),
                         "critical": critical if math.isfinite(critical) else None,
                         "times": times, "strength": strength, "scan": scan,
                         **crossing(scan)})
            print(f"{name} {strength}: critical {critical:.2f}, measured {rows[-1]['measured']}",
                  flush=True)
    return {"rows": rows}


def crossing(scan):
    """The benefit at which a cooperator takes over as often as by chance, with its standard
    error: where the cubic through the four points with a benefit above 0 passes 1."""
    b, y, se = np.array([[row["b"], row["relative"], row["se"]] for row in scan if row["b"] > 0]).T
    if len(b) < 4:
        return {"measured": None, "measured_se": None}
    middle, width = b.mean(), b.max() - b.min()

    def root(values):
        roots = np.polynomial.Polynomial.fit((b - middle) / width, values - 1, 3).roots()
        real = roots[np.isreal(roots)].real
        return middle + width * real[np.abs(real).argmin()] if len(real) else np.nan

    again = np.random.default_rng(0)
    spread = [root(again.normal(y, se)) for _ in range(1_000)]
    return {"measured": float(root(y)), "measured_se": float(np.nanstd(spread))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "cooperation",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
    }
    for name, part in (("temptations", temptations), ("starts", starts), ("clock", clock),
                       ("pictures", pictures), ("spread", spread)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        record[name]["seconds"] = time.perf_counter() - begun
        print(f"{name}: {record[name]['seconds']:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    print("         " + " ".join(f"{value:5.2f}" for value in TEMPTATIONS))
    for row in record["temptations"]["rows"]:
        print(f"{row['at_once']:<8} " + " ".join(f"{value:5.2f}" for value in row["share"]))
    for row in record["spread"]["rows"]:
        print(row["network"], row["strength"], row["critical"], row["measured"], row["measured_se"],
              [(round(s["relative"], 3), round(s["theory"], 3), round(s["se"], 3)) for s in row["scan"]])
    print(f"{record['seconds']:.0f} s")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=1)
    return record


def _gpu_name():
    import cupy

    return cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()


if __name__ == "__main__":
    main()
