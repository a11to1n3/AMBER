#!/usr/bin/env python3
"""Case study: can chance alone drive the lynx cycle?

The number of lynx trapped in Canada rose and fell about every ten years
from 1821 to 1934. The classical equations for a predator and a prey with
limited room settle to a constant level instead. McKane and Newman (2005)
showed that this is an effect of the averaging: if predators and prey are
individuals that are born and die at random, the same rules give cycles that
never die out.

``PredatorPrey`` simulates that model. A patch has ``n`` places, each empty
or taken by one prey or one predator. In every short step the places of a
patch meet in random pairs: a prey next to an empty place fills it with
offspring, a predator eats the prey it meets and may replace it by offspring.
Then individuals die at random.

The case study checks size and rhythm of the cycles against a calculation
for large patches, and then puts the model to the test on the lynx record:

* Do the cycles keep their rhythm as long as those of the lynx?
* Are they as large, and could they be with other rates?

Run the whole study, as on the documentation page, and write its record::

    python examples/lynx_cycles.py --out docs/science/data/lynx_cycles.json          # CPU
    python examples/lynx_cycles.py --gpu --out docs/science/data/lynx_cycles.json    # GPU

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
from ambr.gpu import to_host

# Lynx trapped per year in the Mackenzie River district of Canada, 1821-1934
# (Elton and Nicholson 1942), as in the data set ``lynx`` of R.
LYNX = np.array([
    269, 321, 585, 871, 1475, 2821, 3928, 5943, 4950, 2577, 523, 98,
    184, 279, 409, 2285, 2685, 3409, 1824, 409, 151, 45, 68, 213,
    546, 1033, 2129, 2536, 957, 361, 377, 225, 360, 731, 1638, 2725,
    2871, 2119, 684, 299, 236, 245, 552, 1623, 3311, 6721, 4254, 687,
    255, 473, 358, 784, 1594, 1676, 2251, 1426, 756, 299, 201, 229,
    469, 736, 2042, 2811, 4431, 2511, 389, 73, 39, 49, 59, 188,
    377, 1292, 4031, 3495, 587, 105, 153, 387, 758, 1307, 3465, 6991,
    6313, 3794, 1836, 345, 382, 808, 1388, 2713, 3800, 3091, 2985, 3790,
    674, 81, 80, 108, 229, 399, 1132, 2432, 3574, 2935, 1537, 529,
    485, 662, 1000, 1590, 2657, 3396,
])

PERIOD = 9.6  # years per cycle: after five cycles the record is most like itself 48 years on

EMPTY, PREY, PREDATOR = 0, 1, 2

# The rates of the figures of McKane and Newman (2005): births of prey, deaths
# of predators and of prey, prey eaten with and without offspring of the
# predator. ``SLOWER`` has slower births and slower hunting.
RATES = {"birth": 0.5, "death": 0.1, "prey_death": 0.0, "breed": 0.5, "eat": 0.1}
SLOWER = {"birth": 0.1, "death": 0.1, "prey_death": 0.0, "breed": 0.25, "eat": 0.05}


class PredatorPrey(am.Model):
    """Predators and prey in ``patches`` separate patches of ``n`` places.

    ``counts`` holds the numbers of predators and of prey of each patch,
    noted every ``every`` steps of length ``dt``.
    """

    params = {
        "n": (int, 3_200),        # places per patch (even)
        "patches": (int, 100),
        "birth": (float, 0.5),
        "death": (float, 0.1),
        "prey_death": (float, 0.0),
        "breed": (float, 0.5),
        "eat": (float, 0.1),
        "dt": (float, 0.1),
        "every": (int, 10),
        "predators": (float, 0.0),  # shares at the start; 0 for the balance
        "prey": (float, 0.0),
    }

    def setup(self):
        n, patches = self.p.n, self.p.patches
        rates = {name: self.p[name] for name in RATES}
        predators, prey = self.p.predators, self.p.prey
        if predators == 0:
            predators, prey = balance(**rates)
        start = np.full(n, EMPTY, dtype=np.int8)
        hunters = round(n * predators)
        start[:hunters] = PREDATOR
        start[hunters : hunters + round(n * prey)] = PREY
        self.add_agents(n * patches, patch=np.repeat(np.arange(patches), n),
                        state=np.tile(start, patches))
        self.counts = [self.count()]

    def count(self):
        """Predators and prey in each patch, as an array of two rows."""
        state = self.agents.array("state").reshape(self.p.patches, self.p.n)
        return to_host(self.xp.stack([(state == kind).sum(axis=1)
                                      for kind in (PREDATOR, PREY)]))

    def step(self):
        xp, p = self.xp, self.p
        state = self.agents.array("state").copy()
        # Shuffle the places of each patch and let neighbours meet.
        order = xp.argsort(self.rng.random((p.patches, p.n)), axis=1)
        order += xp.arange(p.patches)[:, None] * p.n
        one, two = order[:, 0::2].ravel(), order[:, 1::2].ravel()
        first, second = state[one], state[two]
        luck = self.rng.random(one.size) / (2 * p.dt)
        # A prey and an empty place: the place fills with offspring.
        born = (first + second == PREY) & (luck < p.birth)
        # A predator and a prey: the prey is eaten, with or without offspring.
        met = first + second == PREY + PREDATOR
        breeds = met & (luck < p.breed)
        eats = met & (luck >= p.breed) & (luck < p.breed + p.eat)
        state[one] = xp.where(born, PREY, xp.where(breeds, PREDATOR, xp.where(
            eats & (first == PREY), EMPTY, first))).astype(xp.int8)
        state[two] = xp.where(born, PREY, xp.where(breeds, PREDATOR, xp.where(
            eats & (second == PREY), EMPTY, second))).astype(xp.int8)
        luck = self.rng.random(state.size) / p.dt
        dies = (state == PREDATOR) & (luck < p.death)
        dies |= (state == PREY) & (luck < p.prey_death)
        self.agents.state = xp.where(dies, EMPTY, state).astype(xp.int8)

    def update(self):
        if self.t % self.p.every == 0:
            self.counts.append(self.count())


def series(model):
    """Counts of a finished run: (predators or prey, time, patch)."""
    return np.stack(model.counts, axis=1).astype(float)


# -- Theory --------------------------------------------------------------------


def average_step(shares, dt=0.1, birth=0.5, death=0.1, prey_death=0.0, breed=0.5, eat=0.1):
    """Shares of predators and prey after one step in an endless patch."""
    predators, prey = shares
    empty = 1 - predators - prey
    eaten = 2 * dt * predators * prey
    return np.array([(predators + breed * eaten) * (1 - death * dt),
                     (prey + 2 * dt * birth * prey * empty - (breed + eat) * eaten)
                     * (1 - prey_death * dt)])


def balance(dt=0.1, birth=0.5, death=0.1, prey_death=0.0, breed=0.5, eat=0.1):
    """Shares at which the average step changes nothing."""
    prey = death / (2 * breed * (1 - death * dt))
    lost = prey_death / (2 * (1 - prey_death * dt))
    return np.array([(birth * (1 - prey) - lost) / (birth + breed + eat), prey])


def slope(shares, **rates):
    """Derivative of the average step."""
    move = 1e-6 * np.eye(2)
    return np.stack([(average_step(shares + m, **rates) - average_step(shares - m, **rates)) / 2e-6
                     for m in move], axis=1)


def step_noise(shares, dt=0.1, birth=0.5, death=0.1, prey_death=0.0, breed=0.5, eat=0.1):
    """Covariance of one step, times the number of places, in a large patch.

    The numbers of predator-prey pairs and of prey-empty pairs of a random
    pairing vary themselves; ``spare`` is that part of their covariance that
    independent pairs would not have.
    """
    a, b = shares
    e = 1 - a - b
    pairs = np.array([a * b, a * b, b * e])  # breed, eat, birth
    chance = 2 * dt * np.array([breed, eat, birth])
    hunt, grow = a * b * (2 * a * b - a - b), b * e * (2 * b * e - b - e)
    both = a * b * e * (2 * b - 1)
    spare = np.array([[hunt, hunt, both], [hunt, hunt, both], [both, both, grow]])
    events = np.outer(chance, chance) * spare + np.diag(chance * pairs)
    change = np.array([[1.0, 0.0, 0.0], [-1.0, -1.0, 1.0]])  # predators, prey
    stay = np.diag([1 - death * dt, 1 - prey_death * dt])
    left = shares + change @ (chance * pairs)
    loss = np.array([death * dt * (1 - death * dt), prey_death * dt * (1 - prey_death * dt)])
    return stay @ change @ events @ change.T @ stay + np.diag(loss * left)


def spread(dt=0.1, **rates):
    """Covariance of the shares over time, times the number of places."""
    shares = balance(dt=dt, **rates)
    move, noise = slope(shares, dt=dt, **rates), step_noise(shares, dt=dt, **rates)
    return np.linalg.solve(np.eye(4) - np.kron(move, move), noise.ravel()).reshape(2, 2)


def spectrum(frequency, dt=0.1, **rates):
    """Power of the predators' share at each frequency (cycles per unit of
    time), times the number of places."""
    shares = balance(dt=dt, **rates)
    move, noise = slope(shares, dt=dt, **rates), step_noise(shares, dt=dt, **rates)
    power = []
    for f in np.atleast_1d(frequency):
        gain = np.linalg.inv(np.exp(2j * math.pi * f * dt) * np.eye(2) - move)
        power.append(dt * (gain @ noise @ gain.conj().T)[0, 0].real)
    return np.array(power)


# -- The lynx ------------------------------------------------------------------


def autocorrelation(records, years=58):
    """Correlation of the logarithms of yearly records, (year, record), with
    the same record 0, 1, 2, ... years later."""
    y = np.log10(records)
    y = y - y.mean(axis=0)
    together = [(y[: len(y) - lag] * y[lag:]).sum(axis=0) for lag in range(years)]
    return np.array(together) / (y**2).sum(axis=0)


def rhythm(records, period=PERIOD):
    """What is left of the rhythm after 1 to 5 cycles.

    This is the highest autocorrelation within four years of that many
    periods, so a somewhat shorter or longer period does not count against a
    record.
    """
    correlation = autocorrelation(records)
    centres = [round(k * period) for k in range(1, 6)]
    return np.array([correlation[c - 4 : c + 5].max(axis=0) for c in centres])


def other_rates(count, seed=1):
    """Theory for ``count`` random sets of rates, each between 0.01 and 1.

    Keeps the sets with a balance and a cycle. Returns the regularity ``Q`` of
    each, which loses its phase over ``Q / pi`` periods, the share of predators
    and the standard deviation of their number, divided by its mean and times
    the root of ``n``.
    """
    rng = np.random.default_rng(seed)
    found = []
    for k in range(count):
        rates = dict(zip(RATES, 10 ** rng.uniform(-2, 0, len(RATES))))
        if k % 2:
            rates["prey_death"] = 0.0
        shares = balance(**rates)
        if shares.min() <= 0 or shares.sum() >= 1:
            continue
        root = np.linalg.eigvals(slope(shares, **rates))[0]
        if abs(root) < 1 and abs(root.imag) > 1e-9:
            found.append((-abs(np.angle(root)) / (2 * math.log(abs(root))), shares[0],
                          math.sqrt(spread(**rates)[0, 0]) / shares[0]))
    return np.array(found).T


# -- The study -----------------------------------------------------------------


def simulate(device, seed, warmup, length, **params):
    """Counts noted every ``every`` steps after a warm-up, both in time units."""
    dt = params.get("dt", 0.1)
    every = params.get("every", 10)
    steps = round((warmup + length) / dt)
    model = PredatorPrey({"steps": steps, "seed": seed, "show_progress": False, **params})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()
    return series(model)[:, round(warmup / dt / every) + 1 :]


def example(small, device):
    """One patch, the average over patches and the averaged equations."""
    patches, length = (50, 100) if small else (500, 400)
    counts = simulate(device, 1, 0, length, patches=patches, predators=0.2, prey=0.2)
    shares, line = np.array([0.2, 0.2]), []
    for step in range(1, round(length / 0.1) + 1):
        shares = average_step(shares)
        if step % 10 == 0:
            line.append(shares[0])
    share = counts[0] / 3_200
    return {"n": 3_200, "patches": patches, "time": list(range(1, length + 1)),
            "one": share[:, 0].tolist(), "mean": share.mean(axis=1).tolist(), "equations": line,
            "gap": float(np.abs(share.mean(axis=1) - line).max())}


def cycles(small, device):
    """Spectrum of the predators in patches of 3,200 places."""
    patches, length = (50, 256) if small else (500, 1_024)
    counts = simulate(device, 2, 200, length, patches=patches)
    share = counts[0] / 3_200
    share = share - share.mean()
    window = np.hanning(length)[:, None]
    power = np.abs(np.fft.rfft(share * window, axis=0)) ** 2 / (window**2).sum()
    power = power.mean(axis=1) * 3_200
    frequency = np.fft.rfftfreq(length)
    keep = (frequency > 0.01) & (frequency < 0.15)
    theory = spectrum(frequency[keep])

    def peak(values):
        return float(frequency[keep][np.argmax(values)])

    return {"n": 3_200, "patches": patches, "length": length,
            "frequency": frequency[keep].tolist(), "power": power[keep].tolist(),
            "theory": theory.tolist(), "peak": peak(power[keep]), "peak_theory": peak(theory),
            "total_ratio": float(power[keep].sum() / theory.sum())}


def sizes(small, device):
    """Size of the cycles in patches of different size."""
    root = math.sqrt(spread()[0, 0]) / balance()[0]
    rows = []
    for n in ((200, 1_000) if small else (100, 200, 400, 800, 1_600, 3_200, 10_000, 100_000)):
        patches = 100 if small else max(16, 1_600_000 // n)
        counts = simulate(device, 3, 200, 200 if small else 500, n=n, patches=patches)
        alive = counts.min(axis=(0, 1)) > 0
        kept = counts[0][:, alive]
        rows.append({"n": n, "patches": patches, "extinct": float(1 - alive.mean()),
                     "relative_sd": float(kept.std() / kept.mean()) if alive.any() else None,
                     "theory": root / math.sqrt(n)})
    return {"root": root, "rows": rows}


def lynx(small, device):
    """The lynx record against simulated records of the same length."""
    size = float(np.log10(LYNX).std())
    real = rhythm(LYNX[:, None])[:, 0]
    rows = []
    for name, rates in (("main", RATES), ("slower", SLOWER)):
        root = np.linalg.eigvals(slope(balance(**rates), **rates))[0]
        turn = 2 * math.pi * 0.1 / abs(np.angle(root))
        every = round(turn / PERIOD / 0.1)  # steps per simulated year
        for n in ((3_200,) if small else (400, 800, 1_600, 3_200, 12_800)):
            patches = 20 if small else max(125, min(1_000, 1_600_000 // n))
            year = every * 0.1
            counts = simulate(device, 4, 100 * year, 114 * year, n=n, patches=patches,
                              every=every, **rates)[0, :114]
            records = counts[:, counts.min(axis=0) > 0]
            left = rhythm(records)
            row = {"rates": name, "n": n, "patches": patches, "year": year,
                   "regularity": float(-abs(np.angle(root)) / (2 * math.log(abs(root)))),
                   "extinct": 1 - records.shape[1] / patches,
                   "rhythm": np.quantile(left, [0.05, 0.5, 0.95], axis=1).tolist(),
                   "below": (left < real[:, None]).mean(axis=1).tolist(),
                   "size": np.quantile(np.log10(records).std(axis=0), [0.05, 0.5, 0.95]).tolist()}
            if name == "main" and n == 3_200:
                row["sample"] = records[:, 0].tolist()
                row["correlation"] = np.round(np.quantile(
                    autocorrelation(records), [0.05, 0.5, 0.95], axis=1), 4).tolist()
            rows.append(row)
    regularity, share, swing = other_rates(1_000 if small else 20_000)
    # In a patch with as many predators as lynx were trapped in the best year:
    sizes = swing / np.sqrt(LYNX.max() / share) / math.log(10)
    after_five = np.exp(-5 * math.pi / regularity)
    return {"size": size, "rhythm": real.tolist(),
            "correlation": np.round(autocorrelation(LYNX[:, None])[:, 0], 4).tolist(), "rows": rows,
            "search": {"tried": 1_000 if small else 20_000, "cycling": int(regularity.size),
                       "as_regular": int((after_five >= real[-1]).sum()),
                       "size": np.quantile(sizes, [0.5, 1.0]).tolist()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "lynx_cycles",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "balance": balance(**RATES).tolist(),
    }
    for name, part in (("example", example), ("cycles", cycles), ("sizes", sizes), ("lynx", lynx)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        print(f"{name}: {time.perf_counter() - begun:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    print(f"average of the patches and the equations differ by at most {record['example']['gap']:.4f}")
    found = record["cycles"]
    print(f"spectrum: peak at {found['peak']:.4f} (theory {found['peak_theory']:.4f}), "
          f"total {found['total_ratio']:.3f} of the theory")
    for row in record["sizes"]["rows"]:
        size = row["relative_sd"] or float("nan")
        print(f"n={row['n']:>7,}  relative sd {size:.4f} (theory {row['theory']:.4f})  "
              f"died out {row['extinct']:.1%}")
    found = record["lynx"]
    print(f"lynx: sd of log10 {found['size']:.3f}, after 1 to 5 cycles {np.round(found['rhythm'], 2)}")
    for row in found["rows"]:
        print(f"{row['rates']:<7} n={row['n']:>6,}  size {row['size'][1]:.3f}  "
              f"after 1 to 5 cycles {np.round(row['rhythm'][1], 2)}  "
              f"below the lynx {np.round(row['below'], 3)}  died out {row['extinct']:.1%}")
    print(f"other rates: {found['search']}")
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
