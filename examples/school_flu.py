#!/usr/bin/env python3
"""Case study: did a third of the boys escape the school flu of 1978?

In January 1978 influenza went through a boarding school in England. Within
two weeks 512 of its 763 boys fell ill. The numbers of boys in bed and
convalescent on each day are a classic example in textbooks. Yet a disease
that spreads as fast as this one should have reached nearly everyone.

The case study simulates the school boy by boy and tries five explanations:

``none``      every boy can catch the flu, and all meet each other
``houses``    boys meet mostly within their house (113 juniors, ten houses of 65)
``immune``    some boys were immune beforehand
``varied``    boys differ in how easily they catch it
``silent``    some boys caught the flu and passed it on, but did not feel ill

Each explanation is fitted to the data by approximate Bayesian computation:
simulate very many schools with different parameters, keep those that look
like the real one, and repeat with parameters close to the kept ones.

Run the whole study, as on the documentation page, and write its record::

    python examples/school_flu.py --gpu --out docs/science/data/school_flu.json

``--small`` runs a short version in about three minutes.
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

# Boys in bed and convalescent on 22 January to 4 February 1978.
IN_BED = np.array([3, 8, 26, 76, 225, 298, 258, 233, 189, 128, 68, 29, 14, 4])
CONVALESCENT = np.array([0, 0, 0, 0, 9, 17, 105, 162, 176, 166, 150, 85, 47, 20])
ILL = 512
BOYS = 763
HOUSES = np.repeat(np.arange(11), [113] + [65] * 10)  # the house of each boy


DAYS = len(IN_BED)
EARLIEST = 12  # days before 22 January on which a run begins


class SchoolFlu(am.Model):
    """Many copies of the school, each with its own parameters.

    Time is in days, and 0 is noon on 22 January. A boy who catches the flu
    is infectious after a while, goes to bed, gets up as a convalescent, and
    is well again. Nobody catches the flu from a boy in bed. A silent case
    is infectious for as long as the others, but never goes to bed.
    """

    params = {"per_day": (int, 8)}  # steps per day

    def setup(self):
        table = self.p.table  # one array per parameter, one value per school
        schools, boys = len(table["R"]), len(HOUSES)
        school = np.repeat(np.arange(schools), boys)
        zero = np.zeros(schools * boys)
        self.add_agents(schools * boys, school=school, house=np.tile(HOUSES, schools) + school * 11,
                        caught=zero, latent=zero, to_bed=zero, up=zero, well=zero, easy=zero,
                        silent=zero)
        self.counts = {"in_bed": [], "convalescent": []}

    def begin(self):
        """Draw the course of the flu of every boy, in case he catches it."""
        xp, rng, school = self.xp, self.rng, self.agents.array("school")
        p = {name: xp.asarray(values, dtype=float) for name, values in self.p.table.items()}
        size, schools = school.size, len(p["R"])

        def days(mean, shape):
            return p[mean][school] * gamma(p[shape][school])

        def gamma(shape):  # with mean 1
            return rng.standard_gamma(shape, size) / shape

        latent = days("latent", "shape")
        to_bed = latent + days("infectious", "shape")
        up = to_bed + days("in_bed", "bed_shape")
        well = up + days("convalescent", "up_shape")
        # How easily a boy catches the flu: 0 if he is immune, 1 on average if not.
        easy = (rng.random(size) >= p["immune"][school]).astype(float)
        if float(p["varied"].max()) > 0:
            easy = easy * gamma(1 / p["varied"][school] ** 2)
        caught = xp.full(size, xp.inf)
        first = rng.integers(0, size // schools, schools) + xp.arange(schools) * (size // schools)
        caught[first] = -p["start"]
        self.agents.set(caught=caught, latent=latent, to_bed=to_bed, up=up, well=well,
                        silent=(rng.random(size) < p["silent"][school]).astype(float),
                        easy=easy * (p["R"] / p["infectious"])[school])
        self.own = p["own"][:, None]  # the share of contacts within the house
        self.house_size = xp.bincount(xp.asarray(HOUSES))

    def step(self):
        if self.t == 0:
            self.begin()
        xp, dt = self.xp, 1 / self.p.per_day
        now = self.t * dt - EARLIEST
        house, caught, latent, to_bed, easy = self.agents.array(
            "house", "caught", "latent", "to_bed", "easy")
        since = now - caught
        infectious = (since >= latent) & (since < to_bed)
        sick = xp.bincount(house, weights=infectious, minlength=11 * len(self.own)).reshape(-1, 11)
        # The chance that a contact is infectious, for the boys of each house.
        risk = (self.own * sick / self.house_size
                + (1 - self.own) * sick.sum(axis=1, keepdims=True) / len(HOUSES)).ravel()
        catches_it = self.rng.random(caught.size) < -xp.expm1(-easy * risk[house] * dt)
        self.agents.caught = xp.where(xp.isinf(caught) & catches_it, now + dt, caught)
        day, rest = divmod(self.t + 1, self.p.per_day)
        if rest == 0 and day >= EARLIEST:
            self.count(day - EARLIEST)

    def count(self, now):
        """Boys in bed and convalescent in every school at noon of day ``now``."""
        xp = self.xp
        school, caught, to_bed, up, well, silent = self.agents.array(
            "school", "caught", "to_bed", "up", "well", "silent")
        since, schools = now - caught, len(self.own)

        def boys(state):
            return am.to_host(xp.bincount(school, weights=state, minlength=schools))

        falls_ill = (silent == 0) & (since >= to_bed)
        self.counts["in_bed"].append(boys(falls_ill & (since < up)))
        self.counts["convalescent"].append(boys(falls_ill & (since >= up) & (since < well)))
        self.ill = boys(falls_ill)
        self.infected = boys(since >= 0)


def run_schools(table, seed, device="cpu", per_day=8, days=DAYS):
    """Simulate one school per row of ``table``.

    Returns the numbers of boys in bed and convalescent (school, day), and of
    those who fell ill and who were infected (school)."""
    schools = len(table["R"])
    table = {**{name: np.zeros(schools) for name in ("own", "immune", "varied", "silent")}, **table}
    model = SchoolFlu({"table": table, "per_day": per_day, "seed": seed, "show_progress": False,
                       "steps": (EARLIEST + days - 1) * per_day})
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    model.run()
    result = (np.array(model.counts["in_bed"]).T, np.array(model.counts["convalescent"]).T,
              model.ill, model.infected)
    del model
    gc.collect()
    return result


# -- Fitting -------------------------------------------------------------------

# Lowest and highest value of each parameter. The fit works on their logarithm.
COMMON = {
    "R": (1.0, 30.0),           # boys infected by the first one, if nobody is immune
    "latent": (0.1, 4.0),       # days until a boy is infectious
    "infectious": (0.3, 5.0),   # days from then until he goes to bed
    "shape": (0.5, 30.0),       # how regular these two times are
    "in_bed": (1.0, 8.0),       # days in bed
    "bed_shape": (0.5, 30.0),
    "convalescent": (0.5, 6.0),  # days until he is well
    "up_shape": (0.5, 30.0),
    "start": (1.0, 12.0),       # days from the first infection to 22 January
}
# Shares of boys or of contacts, and the coefficient of variation of "varied".
EXPLANATIONS = {
    "none": {},
    "houses": {"own": (0.0, 1.0)},
    "immune": {"immune": (0.0, 0.9)},
    "varied": {"varied": (0.05, 4.0)},
    "silent": {"silent": (0.0, 0.9)},
}


def distance(in_bed, convalescent, ill, infected=None, data=(IN_BED, CONVALESCENT, ILL)):
    """How far a school is from the data, in boys.

    The root mean square of three differences: in the daily number in bed, in
    the daily number of convalescents, and in the number who fell ill."""
    square = (((in_bed - data[0]) ** 2).mean(axis=1) + ((convalescent - data[1]) ** 2).mean(axis=1)
              + (ill - data[2]) ** 2)
    return np.sqrt(square / 3)


class Prior:
    """Uniform on the logarithm of the common parameters and on the extra ones.

    The fit works on a scale without bounds, the logit of the position of a
    parameter between its lowest and highest value."""

    def __init__(self, explanation):
        extra = EXPLANATIONS[explanation]
        self.names = [*COMMON, *extra]
        self.logs = np.array([name in COMMON for name in self.names])
        bounds = np.array([*COMMON.values(), *extra.values()], dtype=float)
        bounds[self.logs] = np.log(bounds[self.logs])
        self.low, self.high = bounds.T

    def draw(self, rng, count):
        return rng.logistic(size=(count, len(self.names)))

    def density(self, points):
        return np.prod(0.25 / np.cosh(points / 2) ** 2, axis=1)

    def table(self, points):
        values = self.low + (self.high - self.low) / (1 + np.exp(-points))
        values[:, self.logs] = np.exp(values[:, self.logs])
        return dict(zip(self.names, values.T))


def fit(explanation, seed, device, keep=1_000, batch=10_000, rounds=20, least=0.01, score=distance):
    """Sequential approximate Bayesian computation (Beaumont et al. 2009).

    Each round draws new parameters close to the kept ones, simulates a school
    for each, and keeps those closer to the data than the median of the round
    before. It stops when fewer than ``least`` of the new schools are that
    close.
    """
    prior, rng = Prior(explanation), np.random.default_rng(seed)

    def gaps_of(points):
        return np.concatenate([
            score(*run_schools(prior.table(points[start:start + batch]), int(rng.integers(2**31)), device))
            for start in range(0, len(points), batch)])

    points = prior.draw(rng, 10 * keep)
    gaps = gaps_of(points)
    best = np.argsort(gaps)[:keep]
    points, gaps, weights = points[best], gaps[best], np.full(keep, 1 / (10 * keep))
    log = [{"drawn": 10 * keep, "kept": keep, "limit": float(gaps.max())}]
    for _ in range(rounds):
        limit, share = np.median(gaps), weights / weights.sum()
        centre = share @ points
        spread = 2 * ((points - centre).T * share @ (points - centre))
        root = np.linalg.cholesky(spread + 1e-10 * np.eye(len(centre)))
        found, found_gaps, drawn = [], [], 0
        while sum(map(len, found)) < keep and drawn < keep / least:
            new = points[rng.choice(len(points), batch, p=share)] + rng.normal(size=(batch, len(centre))) @ root.T
            new_gaps = gaps_of(new)
            found.append(new[new_gaps < limit])
            found_gaps.append(new_gaps[new_gaps < limit])
            drawn += batch
        if sum(map(len, found)) < keep:
            log[-1]["drawn_in_vain"] = drawn
            break
        found = np.concatenate(found)
        # Weight = density of the prior / density of the proposals.
        scaled, old = np.linalg.solve(root, found.T).T, np.linalg.solve(root, points.T).T
        density = np.exp(-0.5 * ((scaled[:, None] - old[None]) ** 2).sum(axis=2)) @ share
        density /= (2 * np.pi) ** (len(centre) / 2) * np.prod(np.diag(root))
        points, gaps, weights = found, np.concatenate(found_gaps), prior.density(found) / (density * drawn)
        log.append({"drawn": drawn, "kept": len(found), "limit": float(limit)})
    return prior, points, weights, gaps, log


def closeness(weights, gaps, limit):
    """The probability that a school with parameters from the prior lies within ``limit``
    of the data. ``limit`` must not exceed the last limit of the fit."""
    return float(weights[gaps < limit].sum())


# Mean generation times of H1N1 flu in days, from the virus that infected volunteers shed
# (Carrat et al. 2008).
USUAL = (1.5, 2.7)


def generation_time(table, per_day=8):
    """Mean time in days from a boy's infection to the infections he causes.

    The infectious period ``I`` starts after the latent period, and an infection
    falls on average ``E[I**2] / (2 * E[I])`` after its start. A boy whom he infects
    during a step counts as infected at its end, which adds one step."""
    return table["latent"] + table["infectious"] * (1 + 1 / table["shape"]) / 2 + 1 / per_day


# -- Theory --------------------------------------------------------------------


def textbook(days=DAYS):
    """The textbook fit: everyone can catch the flu, and the boys in bed are the infectious ones.

    Solves ``S' = -b S I / N``, ``I' = b S I / N - c I`` from three boys on 22 January
    and picks the ``b`` and ``c`` with the smallest squares."""
    def curve(b, c):
        s, i = np.full(b.shape, BOYS - 3.0), np.full(b.shape, 3.0)
        rows, h = [i], 1 / 20

        def slope(s, i):
            new = b * s * i / BOYS
            return -new, new - c * i

        for _ in range((days - 1) * 20):  # Runge-Kutta steps
            k1 = slope(s, i)
            k2 = slope(s + h / 2 * k1[0], i + h / 2 * k1[1])
            k3 = slope(s + h / 2 * k2[0], i + h / 2 * k2[1])
            k4 = slope(s + h * k3[0], i + h * k3[1])
            s = s + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            i = i + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            rows.append(i)
        return np.array(rows[::20])

    b, c, width = 2.0, 0.5, 0.4
    for _ in range(12):
        grid_b, grid_c = np.meshgrid(b * np.exp(np.linspace(-width, width, 21)),
                                     c * np.exp(np.linspace(-width, width, 21)))
        error = ((curve(grid_b, grid_c) - IN_BED[:, None, None]) ** 2).mean(axis=0)
        best = np.unravel_index(error.argmin(), error.shape)
        b, c, width = grid_b[best], grid_c[best], width / 2
    left = 0.5  # share never ill: left = exp(-b / c * (1 - left)) * (share at the start)
    for _ in range(1_000):
        left = (BOYS - 3) / BOYS * math.exp(-b / c * (1 - left))
    return {"R": float(b / c), "infectious": float(1 / c), "ill": float(BOYS * (1 - left)),
            "error": float(math.sqrt(error.min())),
            "in_bed": curve(np.array(b), np.array(c)).tolist()}


def final_sizes(boys, r):
    """Probability of each number of infected boys if all can catch the flu and the
    infectious period is exponential.

    Then the next event is an infection with probability ``x / (x + 1)``, where ``x``
    is ``r`` times the share of boys not infected yet."""
    ends = np.zeros(boys + 1)
    now = np.zeros(boys + 1)  # probability of each number infectious, after n infections
    now[1] = 1.0
    for n in range(1, boys + 1):
        x = r * (boys - n) / boys
        up = x / (x + 1)
        # Recoveries until the next infection or the end.
        following = np.zeros(boys + 1)
        carry = 0.0
        for k in range(n, 0, -1):
            carry += now[k]
            following[k + 1 if k < boys else k] = carry * up
            carry *= 1 - up
        ends[n] = carry
        now = following
    return ends


# -- The study -----------------------------------------------------------------


def check(small, device):
    """The model against the exact distribution of the final size, and shorter steps."""
    schools = 200 if small else 20_000
    rows = []
    for r in (1.7, 3.0):
        table = {name: np.full(schools, value) for name, value in dict(
            R=r, latent=0.3, infectious=1.0, shape=1.0, in_bed=1.0, bed_shape=1.0,
            convalescent=1.0, up_shape=1.0, start=EARLIEST).items()}
        infected = run_schools(table, 1, device, days=40 if r < 2 else 25)[3]
        exact, sizes = final_sizes(BOYS, r), np.arange(BOYS + 1)
        large = sizes >= BOYS / 5
        rows.append({
            "R": r, "schools": schools,
            "large": float((infected >= BOYS / 5).mean()), "large_exact": float(exact[large].sum()),
            "mean": float(infected[infected >= BOYS / 5].mean()),
            "mean_exact": float((exact * sizes)[large].sum() / exact[large].sum()),
            "sd": float(infected[infected >= BOYS / 5].std()),
        })
        spread = (exact * (sizes - rows[-1]["mean_exact"]) ** 2)[large].sum() / exact[large].sum()
        rows[-1]["sd_exact"] = float(math.sqrt(spread))
    return {"rows": rows}


QUANTILES = (0.05, 0.5, 0.95)


def quantiles(values, weights):
    order = np.argsort(values)
    share = np.cumsum(weights[order]) / weights.sum()
    return [float(values[order][min(np.searchsorted(share, q), len(values) - 1)]) for q in QUANTILES]


def explain(explanation, seed, device, small):
    """Fit one explanation and describe the schools that come close to the data."""
    begun = time.perf_counter()
    size = {"keep": 100, "batch": 250, "rounds": 2} if small else {"keep": 2_000}
    prior, points, weights, gaps, log = fit(explanation, seed, device, **size)
    table = prior.table(points)
    table["generation"] = generation_time(table)
    # New schools with the fitted parameters, as close to the data as the kept ones.
    rng = np.random.default_rng(seed)
    count = 250 if small else 10_000
    again = points[rng.choice(len(points), count, p=weights / weights.sum())]
    schools = {step: run_schools(prior.table(again), seed + 100, device, per_day=step) for step in (8, 24)}
    curves = {}
    for step, school in schools.items():
        near = distance(*school) < log[-1]["limit"]
        curves[step] = {"near": float(near.mean()), **{
            name: np.quantile(values[near], QUANTILES, axis=0).tolist()
            for name, values in zip(("in_bed", "convalescent", "ill", "infected"), school)}}
    few = rng.choice(len(points), 400, p=weights / weights.sum())
    return {
        "seed": seed, "log": log, "best": float(gaps.min()),
        "drawn": sum(entry["drawn"] + entry.get("drawn_in_vain", 0) for entry in log),
        "effective": float(weights.sum() ** 2 / (weights**2).sum()),
        "fitted": {name: quantiles(values, weights) for name, values in table.items()},
        "points": {name: np.round(table[name][few], 4).tolist()
                   for name in ("R", "generation", *EXPLANATIONS[explanation])},
        "schools": curves[8], "schools_short_steps": curves[24],
        "seconds": time.perf_counter() - begun,
    }, (table, weights, gaps)


def explanations(small, device):
    """All five fits, and how often each explanation comes close to the data."""
    fits, kept = {}, {}
    for name in EXPLANATIONS:
        for seed in (1,) if small else (1, 2, 3):
            result, kept[name, seed] = explain(name, seed, device, small)
            fits.setdefault(name, []).append(result)
            print(f"{name} {seed}: limit {result['log'][-1]['limit']:.0f}, "
                  f"{result['seconds']:.0f} s", flush=True)
    limit = min(gaps.max() for _, _, gaps in kept.values())
    for name, runs in fits.items():
        for run in runs:
            table, weights, gaps = kept[name, run["seed"]]
            near = np.where(gaps <= limit, weights, 0)
            run["near"] = float(near.sum())
            run["near_if_slow"] = {str(days): float(near[table["generation"] >= days].sum())
                                   for days in (0.5, 1.0, 1.5)}
            usual = (table["generation"] >= USUAL[0]) & (table["generation"] <= USUAL[1])
            run["usual"] = int(usual.sum())
            run["R_if_usual"] = quantiles(table["R"][usual], weights[usual]) if usual.sum() >= 50 else None
    return {"limit": float(limit), "fits": fits}


def recovery(small, device, explanation="silent"):
    """Fit made-up schools whose parameters are known."""
    size = {"keep": 50, "batch": 250, "rounds": 1} if small else {"keep": 1_000, "least": 0.02}
    prior, points, weights, _, _ = fit(explanation, 11, device, **size)
    rng = np.random.default_rng(11)
    truths = points[rng.choice(len(points), 200, p=weights / weights.sum())]
    school = run_schools(prior.table(truths), 12, device)
    large = np.flatnonzero(school[2] >= BOYS / 5)[:1 if small else 12]
    rows = []
    for which in large:
        data = [values[which] for values in school[:3]]
        fitted = fit(explanation, 13, device, score=lambda *new: distance(*new, data=data), **size)
        table, truth = prior.table(fitted[1]), prior.table(truths[which:which + 1])
        rows.append({name: {"truth": float(truth[name][0]), "fitted": quantiles(table[name], fitted[2])}
                     for name in prior.names})
        print(f"made-up school {len(rows)}: {explanation} {rows[-1][explanation]}", flush=True)
    return {"explanation": explanation, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "school_flu",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "data": {"in_bed": IN_BED.tolist(), "convalescent": CONVALESCENT.tolist(),
                 "ill": ILL, "boys": BOYS},
        "textbook": textbook(),
    }
    print("textbook fit", {k: v for k, v in record["textbook"].items() if k != "in_bed"})
    for name, part in (("check", check), ("explanations", explanations), ("recovery", recovery)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        record[name]["seconds"] = time.perf_counter() - begun
        print(f"{name}: {record[name]['seconds']:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    for row in record["check"]["rows"]:
        print(row)
    print(f"schools within {record['explanations']['limit']:.0f} boys of the data:")
    for name, runs in record["explanations"]["fits"].items():
        for run in runs:
            show = {key: [round(v, 2) for v in values] for key, values in run["fitted"].items()
                    if key in ("R", "generation", *EXPLANATIONS[name])}
            print(f"{name:<7} {run['near']:.2e} {run['near_if_slow']} infected "
                  f"{run['schools']['infected']} R usual {run['R_if_usual']} {show}")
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
