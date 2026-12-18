#!/usr/bin/env python3
"""Case study: how big does an epidemic get?

One infected person arrives in a town. Each infected person is infectious for
one generation and then recovers; a susceptible person escapes infection in a
generation with probability ``exp(-beta * a * A / N)``, where ``a`` is the
person's activity, ``A`` the summed activity of the infectious people in the
town and ``N`` the size of the town. With equal activities this is the
Reed-Frost chain-binomial model with Poisson contacts.

The case study checks what the theory of stochastic epidemics predicts and
then asks how differences in activity change the answer:

* The outbreak either dies out early or infects a fraction ``z`` of the town,
  where ``z = 1 - exp(-R0 z)``. A single case starts a large outbreak with
  probability ``z``; small outbreaks follow the Borel probabilities.
* Large outbreaks in larger towns scatter less around ``z N``: their
  standard deviation grows like the square root of ``N``.
* When activity varies between people (a gamma law of shape ``k``), the
  most active are infected first, so both the final size and the herd
  immunity threshold fall below the values for equal activities.

``EpidemicTowns`` simulates many towns at once in one agent table, so one run
gives thousands of independent outbreaks. Run the whole study, as on the
documentation page, and write its record::

    python examples/epidemic_size.py --out docs/science/data/epidemic_size.json          # CPU
    python examples/epidemic_size.py --gpu --out docs/science/data/epidemic_size.json    # GPU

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

S, I, R = 0, 1, 2  # susceptible, infectious, recovered


class EpidemicTowns(am.Model):
    """Reed-Frost epidemics in ``towns`` towns of ``town_size`` people each.

    Each town starts with ``seeds`` infectious people. ``shape`` is the shape
    of the gamma law of activities, whose mean is 1; 0 gives everyone
    activity 1. ``r0`` is the basic reproduction number.
    """

    params = {
        "towns": (int, 1_000),
        "town_size": (int, 1_000),
        "r0": (float, 2.0),
        "shape": (float, 0.0),
        "seeds": (int, 1),
    }

    def setup(self):
        towns, size, shape = self.p.towns, self.p.town_size, self.p.shape
        total = towns * size
        if shape > 0:
            activity = self.rng.gamma(shape, 1 / shape, size=total)
        else:
            activity = np.ones(total)
        state = np.full(total, S, dtype=np.int8)
        first = np.arange(towns)[:, None] * size + np.arange(self.p.seeds)
        state[first.ravel()] = I
        self.add_agents(total, town=np.repeat(np.arange(towns), size),
                        activity=activity, state=state)
        # R0 is beta times the mean of activity squared over its mean.
        self.beta = self.p.r0 / (1 + 1 / shape if shape > 0 else 1)
        self.over = False

    def step(self):
        if self.over:
            return
        xp = self.xp
        state, town, activity = self.agents.array("state", "town", "activity")
        infectious = state == I
        pressure = xp.bincount(town, weights=activity * infectious,
                               minlength=self.p.towns)
        escape = xp.exp(-self.beta * activity * pressure[town] / self.p.town_size)
        infected = (state == S) & (self.rng.random(state.size) >= escape)
        self.agents.state = xp.where(infectious, R, xp.where(infected, I, state)).astype(xp.int8)
        self.over = not bool(infected.any())

    def update(self):
        if self.over:
            return
        state, activity = self.agents.array("state", "activity")
        susceptible = state == S
        self.record_model("infectious", int((state == I).sum()))
        self.record_model("touched", float(1 - susceptible.mean()))
        # The effective reproduction number: the largest eigenvalue of the
        # next-generation matrix beta * a_i * a_j / N over the people i still
        # susceptible, which is beta * (their summed activity squared) / N.
        squared = (activity * activity * susceptible).sum()
        self.record_model("r_next", float(self.beta * squared / state.size))


def final_sizes(result, towns):
    """Number of people ever infected in each town."""
    agents = result.agents
    touched = (agents["state"].to_numpy() != S).astype(np.int64)
    return np.bincount(agents["town"].to_numpy(), weights=touched, minlength=towns).astype(int)


# -- Theory --------------------------------------------------------------------


def final_size(r0, shape=0.0):
    """Fraction infected by a large outbreak (equal activities if shape=0)."""
    if r0 <= 1:
        return 0.0
    if shape <= 0:
        return bisect(lambda z: 1 - math.exp(-r0 * z) - z, 1.0)
    # A person of activity a escapes with probability exp(-a theta), where
    # theta is the summed infection pressure over the whole outbreak.
    beta = r0 / (1 + 1 / shape)
    theta = bisect(lambda t: beta * (1 - (1 + t / shape) ** (-shape - 1)) - t, 50 * r0)
    return 1 - (1 + theta / shape) ** -shape


def herd_immunity(r0, shape=0.0):
    """Fraction infected when the reproduction number falls to 1."""
    if shape <= 0:
        return 1 - 1 / r0
    return 1 - r0 ** (-shape / (shape + 2))


def final_size_sd(r0):
    """Standard deviation of a large outbreak's size, over sqrt(N)."""
    z = final_size(r0)
    return math.sqrt(z * (1 - z)) / (1 - r0 * (1 - z))


def borel(size, r0):
    """Probability that one case leads to exactly ``size`` cases in all."""
    return math.exp(-r0 * size + (size - 1) * math.log(r0 * size) - math.lgamma(size + 1))


def bisect(f, upper):
    """The root of ``f`` in (0, upper), where ``f`` is positive near 0."""
    low, high = 1e-12, upper
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) > 0 else (low, mid)
    return (low + high) / 2


# -- The study -----------------------------------------------------------------

QUIET = {"show_progress": False, "steps": 200}


def outbreak_odds(small=False, device="cpu"):
    """Probability and size of a large outbreak from one case, against R0."""
    towns, size = (500, 2_000) if small else (2_000, 5_000)
    rows = []
    for k, r0 in enumerate((1.25, 1.5, 1.75, 2.0, 2.5, 3.0)):
        model = EpidemicTowns({"towns": towns, "town_size": size, "r0": r0, "seed": 1 + k,
                               **QUIET})
        sizes = final_sizes(_run(model, device), towns)
        z = final_size(r0)
        large = sizes > z * size / 2
        rows.append({
            "r0": r0,
            "z": z,
            "large": float(large.mean()),
            "large_mean": float(sizes[large].mean() / size) if large.any() else None,
            "sizes": sizes.tolist() if r0 == 2.0 else None,
        })
    return {"towns": towns, "town_size": size, "rows": rows}


def town_sizes(small=False, device="cpu"):
    """Spread of large outbreaks and the sizes of small ones, against N."""
    r0 = 2.0
    plans = ((100, 2_000, 1), (1_000, 200, 1), (10_000, 20, 1)) if small else (
        (100, 100_000, 1), (1_000, 10_000, 1), (10_000, 1_000, 1),
        (100_000, 100, 5), (1_000_000, 10, 20))
    rows = []
    for size, towns, repeats in plans:
        sizes = np.concatenate([
            final_sizes(_run(EpidemicTowns({"towns": towns, "town_size": size, "r0": r0,
                                            "seed": 10 + k, **QUIET}), device), towns)
            for k in range(repeats)])
        z = final_size(r0)
        large = sizes > z * size / 2
        small_sizes = sizes[~large]
        rows.append({
            "n": size,
            "towns": int(sizes.size),
            "large": float(large.mean()),
            "large_towns": int(large.sum()),
            "mean": float(sizes[large].mean() / size),
            "sd_over_root_n": float(sizes[large].std(ddof=1) / math.sqrt(size)),
            "small": [float((small_sizes == k).sum() / sizes.size) for k in range(1, 11)],
        })
    return {"r0": r0, "z": final_size(r0), "sd_theory": final_size_sd(r0),
            "borel": [borel(k, r0) for k in range(1, 11)], "rows": rows}


def activity(small=False, device="cpu"):
    """Final size and herd immunity threshold when activities differ."""
    size = 200_000 if small else 10_000_000
    rows = []
    for r0 in (1.5, 2.0, 3.0):
        for shape in (0.0, 4.0, 2.0, 1.0, 0.5):
            model = EpidemicTowns({"towns": 1, "town_size": size, "r0": r0, "shape": shape,
                                   "seeds": size // 10_000, "seed": 4, **QUIET})
            result = _run(model, device)
            log = result.model.drop_nulls("r_next")
            touched, r_next = log["touched"].to_numpy(), log["r_next"].to_numpy()
            # Gamma depletion predicts r_next = r0 * S ** (1 + 2 / shape).
            law = r0 * (1 - touched) ** (1 + 2 / shape if shape > 0 else 1)
            rows.append({
                "r0": r0,
                "shape": shape,
                "final": float(final_sizes(result, 1)[0] / size),
                "final_theory": final_size(r0, shape),
                "law_gap": float(np.abs(r_next / law - 1).max()),
                "herd": herd_crossing(touched, r_next),
                "herd_theory": herd_immunity(r0, shape),
            })
    return {"n": size, "rows": rows}


def herd_crossing(touched, r_next):
    """Fraction touched where the next generation's R falls through 1.

    A generation can infect a quarter of the town at once, so the crossing
    lies between two generations far apart. ``r_next`` falls like a power of
    the share still susceptible (``r0 * S ** (1 + 2 / shape)`` in this
    model), so the two are joined by a straight line on log scales.
    """
    below = np.flatnonzero(r_next < 1)
    if below.size == 0 or below[0] == 0:
        return None
    k = int(below[0])
    s = np.log(1 - touched[k - 1 : k + 1])
    r = np.log(r_next[k - 1 : k + 1])
    return float(1 - np.exp(s[0] - r[0] * (s[1] - s[0]) / (r[1] - r[0])))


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
        "study": "epidemic_size",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "odds": outbreak_odds(args.small, device),
        "towns": town_sizes(args.small, device),
        "activity": activity(args.small, device),
    }
    record["seconds"] = time.perf_counter() - started
    for row in record["odds"]["rows"]:
        print(f"R0={row['r0']:.2f}  large outbreaks {row['large']:.3f} (theory {row['z']:.3f})  "
              f"size {row['large_mean']:.3f}")
    for row in record["towns"]["rows"]:
        print(f"N={row['n']:>9,}  {row['towns']:>6} towns  size {row['mean']:.4f}  "
              f"sd/sqrt(N) {row['sd_over_root_n']:.3f} (theory {record['towns']['sd_theory']:.3f})")
    for row in record["activity"]["rows"]:
        print(f"R0={row['r0']:.1f} k={row['shape']:<4}  final {row['final']:.4f} "
              f"({row['final_theory']:.4f})  herd {row['herd']:.4f} ({row['herd_theory']:.4f})")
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
