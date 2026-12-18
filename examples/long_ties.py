#!/usr/bin/env python3
"""Case study: do long-distance ties help a new habit spread?

People stand in a ring. In the ``short`` network everyone knows the two
nearest people on each side. In the ``long`` network everyone knows one
person on each side, and the other ties go to people picked at random, two
per person on average. A new habit starts with two neighbours. Someone with
two adopting contacts adopts; someone with only one adopts with a small
probability ``q`` in each step.

Centola and Macy (2007) showed that long ties can stop a habit that needs
two adopting contacts. Eckles, Mossel, Rahimian and Sen (2024) proved that a
small ``q`` is enough to reverse this: the habit spreads faster over the long
ties if ``q`` is large compared with ``1 / sqrt(n)`` in a population of ``n``.

The case study checks the speed of both networks against theory and then
measures how small ``q`` can be before the short ties win. It also runs the
variant in which a single contact persuades only if it stands next to you on
the ring (``single="ring"``); the paper's lower bound is for that variant.

Run the whole study, as on the documentation page, and write its record::

    python examples/long_ties.py --out docs/science/data/long_ties.json          # CPU
    python examples/long_ties.py --gpu --out docs/science/data/long_ties.json    # GPU

``--small`` runs a short version in a few seconds.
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


class NoisyContagion(am.Model):
    """A habit spreads in ``towns`` separate towns of ``n`` people each.

    The column ``when`` holds the step in which each person adopted, or -1.
    Once everyone has adopted, the remaining steps do nothing.
    """

    params = {
        "n": (int, 1_000),
        "towns": (int, 1),
        "q": (float, 0.01),        # chance to adopt with one adopting contact
        "network": (str, "long"),  # or "short"
        "single": (str, "any"),    # which single contact persuades: "any" or "ring"
    }

    def setup(self):
        n, towns = self.p.n, self.p.towns
        rng = np.random.default_rng(self.p.seed)  # on the host, also in a GPU run
        person, shift = np.arange(n), np.arange(towns)[:, None] * n
        # The ends of all ties along the ring, and of the other ties.
        ring = [(end + shift).ravel() for end in (person, (person + 1) % n)]
        other = [(end + shift).ravel() for end in (person, (person + 2) % n)]
        if self.p.network == "long":
            # n random ties per town, so two ends per person on average.
            other = list((rng.integers(0, n, (2, towns, n)) + shift).reshape(2, -1))
        # Every tie works in both directions.
        self.ring, self.other = (
            (np.concatenate([a, b]), np.concatenate([b, a])) for a, b in (ring, other))
        when = np.full(n * towns, -1)
        first = (rng.integers(0, n, towns)[:, None] + [0, 1]) % n + shift
        when[first.ravel()] = 0
        self.add_agents(n * towns, when=when, beside=np.zeros(n * towns, np.int64),
                        contacts=np.zeros(n * towns, np.int64))
        self.fresh = when == 0  # the adopters of the last step
        self.left = n * towns - 2 * towns   # people who have not adopted

    def step(self):
        if self.left == 0:
            return
        xp = self.xp
        if self.t == 0:  # setup works on the host; a GPU run needs these on the GPU
            self.ring = [xp.asarray(ends) for ends in self.ring]
            self.other = [xp.asarray(ends) for ends in self.other]
            self.fresh = xp.asarray(self.fresh)
        when, beside, contacts = self.agents.array("when", "beside", "contacts")
        size, fresh = when.size, self.fresh
        near = xp.bincount(self.ring[1], weights=fresh[self.ring[0]], minlength=size)
        far = xp.bincount(self.other[1], weights=fresh[self.other[0]], minlength=size)
        beside = beside + near.astype(xp.int64)
        contacts = contacts + (near + far).astype(xp.int64)
        one = contacts == 1 if self.p.single == "any" else (contacts == 1) & (beside == 1)
        lucky = one & (self.rng.random(size) < self.p.q)
        self.fresh = (when < 0) & ((contacts >= 2) | lucky)
        self.agents.beside, self.agents.contacts = beside, contacts
        self.agents.when = xp.where(self.fresh, self.t + 1, when)
        self.left -= int(self.fresh.sum())


def adoption_times(result, n):
    """Step in which each person (column) of each town (row) adopted, sorted."""
    times = np.sort(result.agents["when"].to_numpy().reshape(-1, n), axis=1)
    if times[:, 0].min() < 0:
        raise RuntimeError("the run ended before everyone had adopted")
    return times


# -- Theory --------------------------------------------------------------------

# A single contact persuades at rate q. Each adopter along the ring adds one
# tie to a new person on the ring and two long ties, each adopter along a long
# tie adds two ring ties and two long ties, and a used tie is gone. The number
# of open ties (ring, long) therefore grows with the matrix q * GROWTH, and so
# does the number of adopters, as long as they are few.
GROWTH = np.array([[0.0, 2.0], [2.0, 1.0]])
EARLY = float(np.linalg.eigvalsh(GROWTH).max())  # (1 + sqrt(17)) / 2

# The last people to adopt stand in runs of neighbours without long ties
# (share exp(-2) of all people). A run closes from both ends at rate q each.
# Summed over runs of all lengths, the number left falls at this rate times q.
LATE = 2 * (1 - math.exp(-2))

SLOPE = 1 / EARLY + 1 / LATE  # of q * time against log(n)


def short_time(n, q):
    """Steps until everyone has adopted in the short network.

    Each end of the adopting stretch moves on by one person in every step,
    and by two with probability ``q``.
    """
    return (n - 2) / (2 * (1 + q))


# -- The study -----------------------------------------------------------------


def simulate(device, **params):
    """Adoption times of one run, long enough for everyone to adopt."""
    n, q = params["n"], params["q"]
    if params["network"] == "short":
        steps = n
    elif params.get("single") == "ring":
        steps = int(60 * math.sqrt(n) / q)
    else:
        steps = int(4 * (math.log(n) + 5) / q)
    model = NoisyContagion({"steps": steps, "show_progress": False, **params})
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    times = adoption_times(model.run(), params["n"])
    gc.collect()  # free the memory of this model before the next one
    return times


def summary(times):
    """Mean and standard error of the time until everyone, and until half of a
    town, has adopted."""
    done = times[:, -1]
    return {"towns": len(done), "time": float(done.mean()),
            "time_se": float(done.std(ddof=1) / math.sqrt(len(done))),
            "half": float(times[:, times.shape[1] // 2].mean())}


def example(small, device):
    """The mean time to reach each share of adopters, for a frequent and a rare q."""
    n, towns = (2_000, 5) if small else (100_000, 20)
    curves = []
    for network, q in (("short", 1e-3), ("long", 1e-3), ("long", 1e-4)):
        q = q * 100_000 / n
        times = simulate(device, n=n, towns=towns, q=q, network=network, seed=1)
        marks = np.linspace(0, n - 1, 201).astype(int)
        curves.append({"network": network, "q": q, **summary(times),
                       "share": ((marks + 1) / n).tolist(),
                       "when": times[:, marks].mean(axis=0).tolist()})
    return {"n": n, "curves": curves}


def early(small, device):
    """Growth of the number of adopters while they are few."""
    n, towns, q = (10_000, 10, 0.02) if small else (1_000_000, 20, 0.01)
    times = simulate(device, n=n, towns=towns, q=q, network="long", seed=2)
    # Fit while the mean number of adopters per town is between these two.
    low, high = (20, 100) if small else (50, 500)
    steps = np.arange(int(times[:, -1].max()) + 1)
    counts = np.mean([np.searchsorted(row, steps, side="right") for row in times], axis=0)
    use = (counts >= low) & (counts <= high)
    rate = np.polyfit(steps[use], np.log(counts[use]), 1)[0]
    # In one step the number of open ties is multiplied by 1 + q * EARLY.
    return {"n": n, "towns": towns, "q": q, "low": low, "high": high, "rate": float(rate),
            "rate_theory": math.log1p(q * EARLY)}


def scaling(small, device):
    """q * time against n, for both versions of the model."""
    sizes = [300, 1_000, 3_000] if small else [300, 1_000, 3_000, 10_000, 30_000,
                                               100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
    rows = []
    for single, q, largest in (("any", 1e-3 if not small else 1e-2, sizes[-1]),
                               ("ring", 2e-2, 3_000 if small else 1_000_000)):
        for n in sizes:
            if n <= largest:
                towns = 20 if small else max(5, min(200, 5_000_000 // n))
                at_once = min(towns, max(1, 10_000_000 // n))  # in one model
                times = np.concatenate([
                    simulate(device, n=n, towns=min(at_once, towns - start), q=q,
                             network="long", single=single, seed=3 + start)
                    for start in range(0, towns, at_once)])
                rows.append({"single": single, "n": n, "q": q, **summary(times)})
    return {"rows": rows}


def crossing(small, device):
    """The q below which the short ties win, for each size of population."""
    sizes = [300, 1_000] if small else [300, 1_000, 3_000, 10_000, 30_000, 100_000]
    rows = []
    for single in ("any", "ring"):
        for n in sizes:
            guess = 1.5 * math.log(n) / n if single == "any" else 2.0 / math.sqrt(n)
            towns = 20 if small else min(400, 3_000_000 // n)
            scan = []
            for factor in (0.5, 0.7, 1.0, 1.4, 2.0):
                q = guess * factor
                times = simulate(device, n=n, towns=towns, q=q, network="long",
                                 single=single, seed=4)
                scan.append({"q": q, **summary(times)})
            rows.append({"single": single, "n": n, "scan": scan, "q_star": crossing_point(n, scan)})
    return {"rows": rows}


def crossing_point(n, scan):
    """Where the time over long ties equals the time over short ties."""
    q = np.log([row["q"] for row in scan])
    gap = np.log([row["time"] / short_time(n, row["q"]) for row in scan])
    for k in range(len(q) - 1):
        if gap[k] >= 0 > gap[k + 1]:
            return float(np.exp(q[k] - gap[k] * (q[k + 1] - q[k]) / (gap[k + 1] - gap[k])))
    return None


def short_checks(small, device):
    """The time over short ties against ``short_time``."""
    rows = []
    for n, q in ((1_000, 0.0), (1_000, 0.1), (10_000, 0.01)):
        if small and n > 1_000:
            continue
        times = simulate(device, n=n, towns=20 if small else 100, q=q, network="short", seed=5)
        rows.append({"n": n, "q": q, "theory": short_time(n, q), **summary(times)})
    return {"rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "long_ties",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "theory": {"early": EARLY, "late": LATE, "slope": SLOPE},
    }
    for name, part in (("short", short_checks), ("early", early), ("example", example),
                       ("scaling", scaling), ("crossing", crossing)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        record[name]["seconds"] = time.perf_counter() - begun
        print(f"{name}: {record[name]['seconds']:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    for row in record["short"]["rows"]:
        print(f"short ties n={row['n']:,} q={row['q']}: {row['time']:.1f} "
              f"(theory {row['theory']:.1f})")
    print("early growth", record["early"])
    for row in record["scaling"]["rows"]:
        print(f"{row['single']:<5} n={row['n']:>10,}  q*time {row['q'] * row['time']:.2f}  "
              f"q*half {row['q'] * row['half']:.2f}")
    for row in record["crossing"]["rows"]:
        q = row["q_star"] or float("nan")
        print(f"{row['single']:<5} n={row['n']:>8,}  q* {q:.3g}  q* n/ln n "
              f"{q * row['n'] / math.log(row['n']):.2f}  q* sqrt(n) {q * math.sqrt(row['n']):.2f}")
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
