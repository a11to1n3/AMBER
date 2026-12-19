#!/usr/bin/env python3
"""Case study: how do opinions split into groups?

People hold an opinion between 0 and 1. Two people who meet both move to the
middle of their opinions, but only if these differ by less than a tolerance.
This is the model of Deffuant and others (2000). Everyone compromises, and yet
the population can end in separate groups that no longer talk to each other.

Ben-Naim, Krapivsky and Redner (2003) solved the equations for an endless
population. Besides the large groups they found tiny ones between them and at
the edges, so small that only large populations have them. The case study
compares the model with these equations, measures how many people a simulation
needs before the tiny groups appear, and finds out how often people may
change their mind at random before all groups dissolve.

Run the whole study, as on the documentation page, and write its record::

    python examples/opinion_groups.py --gpu --out docs/science/data/opinion_groups.json

``--small`` runs a short version in a minute or two.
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


class Opinions(am.Model):
    """``towns`` separate populations of ``n`` people with opinions between 0 and 1.

    In each step a share ``dt`` of the people meet in pairs, so everyone has one
    meeting per unit of time on average. With the rate ``restless`` a person
    takes up any opinion at random. On a ``circle`` the opinions 0 and 1 are the
    same, so there are no extremes.
    """

    params = {
        "n": (int, 10_000),
        "towns": (int, 1),
        "tolerance": (float, 0.3),
        "restless": (float, 0.0),
        "circle": (bool, False),
        "dt": (float, 0.05),
    }

    def setup(self):
        people = self.p.n * self.p.towns
        self.add_agents(people, opinion=self.rng.random(people))

    def step(self):
        xp, rng = self.xp, self.rng
        shape = (self.p.towns, self.p.n)
        pairs = int(self.p.dt * self.p.n / 2 + rng.random())  # rounded up or down at random
        opinion = self.agents.array("opinion").reshape(shape).copy()
        meeting = xp.argsort(rng.random(shape), axis=1)[:, :2 * pairs]
        town = xp.arange(self.p.towns)[:, None]
        one, other = (town, meeting[:, :pairs]), (town, meeting[:, pairs:])
        apart = opinion[other] - opinion[one]
        if self.p.circle:
            apart = (apart + 0.5) % 1 - 0.5  # the short way round
        move = xp.where(xp.abs(apart) < self.p.tolerance, apart / 2, 0.0)
        opinion[one] += move
        opinion[other] -= move
        if self.p.circle:
            opinion %= 1
        if self.p.restless > 0:
            anew = rng.random(shape) < -math.expm1(-self.p.restless * self.p.dt)
            opinion = xp.where(anew, rng.random(shape), opinion)
        self.agents.opinion = opinion.ravel()


def groups(opinion, tolerance):
    """The mean opinion, the share and the width of each group.

    Two people next to each other in opinion belong to different groups if they
    are further apart than ``tolerance``. Groups that could still compromise
    count as one."""
    opinion = np.sort(opinion)
    parts = np.split(opinion, np.flatnonzero(np.diff(opinion) >= tolerance) + 1)
    return [[float(part.mean()), len(part) / len(opinion), float(part[-1] - part[0])] for part in parts]


# -- Theory --------------------------------------------------------------------


def endless(tolerance, time, cells_per_tolerance=200, dt=0.05):
    """The groups after ``time`` in an endless population, as in ``groups``.

    Solves the equation of Ben-Naim et al. on a grid of opinions with the same rule:
    everyone has one meeting per unit of time, and two people closer than
    ``tolerance`` both move to the middle."""
    cells = 2 * round(cells_per_tolerance / tolerance / 2)  # even, so that no cell is in the middle
    share = np.full(cells, 1 / cells)

    def change(share):
        new, loss = np.zeros(2 * cells), np.zeros(cells)  # ``new`` on half cells
        for apart in range(1, cells_per_tolerance + 1):
            met = share[:-apart] * share[apart:]
            if apart == cells_per_tolerance:
                met = met / 2  # half of the pairs from these two cells are too far apart
            new[apart:2 * cells - apart:2] += 2 * met
            loss[:-apart] += met
            loss[apart:] += met
        # What lands between two cells goes to both.
        gain = new[::2] + new[1::2] / 2
        gain[1:] += new[1:-2:2] / 2
        return gain - loss

    for _ in range(round(time / dt)):
        share = share + dt * change(share + dt / 2 * change(share))
    opinions = (np.arange(cells) + 0.5) / cells
    # Groups are separated by opinions that nobody holds any more.
    held = np.flatnonzero(share > 1e-10)
    parts = np.split(held, np.flatnonzero(np.diff(held) >= cells_per_tolerance / 2) + 1)
    return [[float(opinions[part] @ share[part] / share[part].sum()), float(share[part].sum()),
             float(opinions[part[-1]] - opinions[part[0]])] for part in parts]


# The ranges of tolerance with a given number of large groups, and where the tiny ones
# appear, from the bifurcations of Ben-Naim et al.: their opinions reach from -D to D
# with a tolerance of 1, so the tolerance here is 1 / (2 D).
EDGES = [1 / (2 * d) for d in (1.000, 3.289, 5.496)]    # a pair of tiny groups appears
SPLITS = [1 / (2 * d) for d in (1.871, 4.079, 6.259)]   # the middle group splits in two
MIDDLES = [1 / (2 * d) for d in (2.248, 4.455, 6.638)]  # a new group appears in the middle


def growth(wave, restless=0.0):
    """How fast a small wave in the opinions grows, in units of the tolerance.

    ``wave`` is 2 pi times the tolerance over the length of the wave, and
    ``restless`` the rate of random changes over the tolerance. People within reach
    leave at the rate ``2 + 2 sin(w) / w`` and arrive at ``8 sin(w / 2) / w``."""
    return 8 * np.sin(wave / 2) / wave - 2 - 2 * np.sin(wave) / wave - restless


def critical():
    """The rate of random changes, over the tolerance, above which no wave grows,
    and the wave that grows until then."""
    wave = np.linspace(2, 4, 200_001)
    rate = growth(wave)
    return float(rate.max()), float(wave[rate.argmax()])


# -- The study -----------------------------------------------------------------


def simulate(device, time, **params):
    """The opinions at the end, one row per town."""
    model = Opinions({"steps": round(time / params.get("dt", 0.05)), "show_progress": False, **params})
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    opinion = model.run().agents["opinion"].to_numpy().reshape(params.get("towns", 1), -1)
    gc.collect()  # free the memory of this model before the next one
    return opinion


def settled(tolerance):
    """A time after which most populations no longer change."""
    return 45 / tolerance


def ladder(small, device):
    """The groups for many tolerances, in a large and in an endless population."""
    n = 20_000 if small else 10_000_000
    rows = []
    for tolerance in (0.45, 0.25) if small else np.round(np.arange(0.1, 0.5001, 0.01), 2):
        tolerance, time = float(tolerance), settled(tolerance)
        while True:
            found = groups(simulate(device, time, n=n, tolerance=tolerance, seed=1)[0], tolerance)
            if max(width for _, _, width in found) < tolerance:
                break
            time *= 2  # a few people still link two groups
        # In an endless population a few are always late, so it gets twice the time.
        exact = endless(tolerance, 2 * time, cells_per_tolerance=100 if small else 200)
        rows.append({"tolerance": tolerance, "time": time, "groups": found, "endless": exact})
        print(f"tolerance {tolerance}: {len(rows[-1]['groups'])} groups, "
              f"{len(rows[-1]['endless'])} in theory", flush=True)
    return {"n": n, "rows": rows}


def starts(small, device):
    """The number of groups for ten random starts each, where there are many groups."""
    n, rows = 20_000 if small else 10_000_000, []
    for tolerance in (0.25,) if small else (0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.2, 0.25, 0.4):
        ends = []
        for seed in range(1, 3 if small else 11):
            time = settled(tolerance)
            while True:
                found = groups(simulate(device, time, n=n, tolerance=tolerance, seed=seed)[0], tolerance)
                if max(width for _, _, width in found) < tolerance:
                    break
                time *= 2  # a few people still link two groups
            ends.append(found)
        rows.append({"tolerance": tolerance, "ends": ends})
        print(f"tolerance {tolerance}: {[len(found) for found in ends]} groups, "
              f"{[sum(share >= 0.05 for _, share, _ in found) for found in ends]} large", flush=True)
    return {"n": n, "rows": rows}


def crowd(small, device):
    """How many people it takes to see the tiny groups."""
    rows = []
    for tolerance in (0.25,) if small else (0.4, 0.25):
        exact = endless(tolerance, settled(tolerance), cells_per_tolerance=100 if small else 400)
        _, tiny, edge = exact[0]  # share and width of a tiny group at an extreme
        for n in (100, 1_000) if small else (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000):
            towns = 100 if small else max(50, min(2_000, 10_000_000 // n))
            at_once = max(1, min(towns, 10_000_000 // n))
            seen, shares, large, places = 0, [], [], []
            for start in range(0, towns, at_once):
                for town in simulate(device, settled(tolerance), n=n, tolerance=tolerance,
                                     towns=min(at_once, towns - start), seed=2 + start):
                    found = groups(town, tolerance)
                    small_ones = [(middle, share) for middle, share, _ in found if share < 0.05]
                    seen += bool(small_ones)
                    places += [min(middle, 1 - middle) for middle, _ in small_ones]
                    shares.append(sum(share for _, share in small_ones))
                    large.append(sum(share >= 0.05 for _, share, _ in found))
            rows.append({"tolerance": tolerance, "n": n, "towns": towns, "tiny": tiny,
                         "seen": seen / towns, "expected": 1 - math.exp(-2 * n * tiny),
                         "share": float(np.mean(shares)), "large": np.bincount(large).tolist(),
                         "groups": len(places), "at_extremes": sum(place < edge for place in places)})
            print(f"tolerance {tolerance}, {n:,} people: tiny groups in {seen} of {towns}", flush=True)
    return {"rows": rows}


def restless(small, device):
    """The size of the groups against the rate of random changes of mind."""
    limit, wave = critical()
    tolerance = wave / (2 * math.pi)  # one group on the circle
    n, towns, time = (2_000, 4, 100) if small else (500_000, 4, 2_500)
    rows = []
    for rate in (0.0, 0.8) if small else (0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.65, 0.7, 0.8):
        opinion = simulate(device, time, n=n, towns=towns, tolerance=tolerance, circle=True,
                           restless=rate * tolerance, seed=3)
        order = np.abs(np.exp(2j * np.pi * opinion).mean(axis=1))
        rows.append({"rate": rate, "order": float(order.mean()), "each": order.tolist()})
        print(f"restless {rate}: order {order.mean():.3f}", flush=True)
    return {"critical": limit, "wave": wave, "tolerance": tolerance, "n": n, "towns": towns,
            "time": time, "rows": rows}


def paths(small, device):
    """Opinions over time for one tolerance, for the figure."""
    n, tolerance, shots = 20_000 if small else 10_000_000, 0.25, []
    for moment in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60):
        opinion = simulate(device, moment, n=n, tolerance=tolerance, seed=5)[0] if moment else None
        counts = np.full(200, n / 200) if opinion is None else np.histogram(opinion, 200, (0, 1))[0]
        shots.append({"time": moment, "share": (counts / n).tolist()})
    return {"n": n, "tolerance": tolerance, "shots": shots}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "opinion_groups",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "bifurcations": {"edges": EDGES, "splits": SPLITS, "middles": MIDDLES},
    }
    for name, part in (("ladder", ladder), ("starts", starts), ("crowd", crowd), ("restless", restless), ("paths", paths)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        record[name]["seconds"] = time.perf_counter() - begun
        print(f"{name}: {record[name]['seconds']:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    for row in record["ladder"]["rows"]:
        for name in ("groups", "endless"):
            print(f"{row['tolerance']:.2f} {name:<8}" + " ".join(
                f"{middle:.3f}:{share:.2g}" for middle, share, _ in row[name]))
    print(f"critical rate {record['restless']['critical']:.4f}")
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
