#!/usr/bin/env python3
"""Case study: does a flock form gradually or all at once?

Birds fly at the same speed, and each turns in every step to the mean heading of
all birds within a distance of 1, with an error. With large errors every bird
goes its own way, with small errors they fly together. Vicsek and others (1995)
found that order grows gradually as the errors shrink. Grégoire and Chaté (2004)
found a sudden jump in larger flocks. The dispute lasted for years.

The case study simulates both versions of the error:

``steering``    the bird knows the mean heading, but misses it
``perception``  the bird misjudges all headings it sees in the same direction

It compares 8,192 birds with the measurements of Chaté et al. (2008), follows
flocks of 512 to 131,072 birds, and watches how order and crowding change
together in four flocks close to the jump. Then it gives all birds new places in
every step. No region can stay crowded then, so no band can form, and theory
gives the error at which order begins.

Run the whole study, as on the documentation page, and write its record::

    python examples/flocking.py --gpu --out docs/science/data/flocking.json

``--small`` runs a short version in about a minute.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np

import ambr as am


class Flock(am.Model):
    """Birds on squares of ``size`` times ``size`` that wrap around, one per ``noise``.

    ``noise`` is a list with a number from 0 (no error) to 1 for each square. The order
    of a flock is 1 if all birds have the same heading and about 0 if every bird
    goes its own way.
    """

    params = {
        "size": (int, 32),
        "density": (float, 2.0),        # birds per unit of area
        "speed": (float, 0.5),
        "error": (str, "steering"),     # or "perception"
        "mixed": (bool, False),         # new places for all birds in every step
        "aligned": (bool, False),       # everyone starts with the same heading
    }

    def setup(self):
        size, flocks = self.p.size, len(self.p.noise)
        birds = round(self.p.density * size**2)
        self.add_agents(birds * flocks, flock=np.repeat(np.arange(flocks), birds),
                        x=self.rng.random(birds * flocks) * size, y=self.rng.random(birds * flocks) * size,
                        heading=self.rng.random(birds * flocks) * (0 if self.p.aligned else 2 * np.pi))
        # The nine cells, with sides of 1, around each cell of each square.
        row, column = np.divmod(np.arange(size**2), size)
        around = np.stack([(row + i) % size * size + (column + j) % size
                           for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=1)
        self.around = (around + np.arange(flocks)[:, None, None] * size**2).reshape(-1, 9)
        self.order = []

    def step(self):
        xp, rng, size, flocks = self.xp, self.rng, self.p.size, len(self.p.noise)
        if self.t == 0:
            self.around = xp.asarray(self.around)
            self.noise = xp.asarray(self.p.noise, dtype=float)
        flock, x, y, heading = self.agents.array("flock", "x", "y", "heading")
        if self.p.mixed:
            x, y = rng.random(x.size) * size, rng.random(x.size) * size
        bird, other = self.neighbours(flock, x, y)
        seen = xp.bincount(bird, minlength=x.size)
        east = xp.bincount(bird, weights=xp.cos(heading)[other], minlength=x.size)
        north = xp.bincount(bird, weights=xp.sin(heading)[other], minlength=x.size)
        any_way = (rng.random(x.size) * 2 - 1) * np.pi
        if self.p.error == "perception":
            east = east + self.noise[flock] * seen * xp.cos(any_way)
            north = north + self.noise[flock] * seen * xp.sin(any_way)
            any_way = 0
        heading = xp.arctan2(north, east) + self.noise[flock] * any_way
        east, north = xp.cos(heading), xp.sin(heading)
        self.agents.set(x=(x + self.p.speed * east) % size, y=(y + self.p.speed * north) % size,
                        heading=heading)
        self.order.append(xp.hypot(xp.bincount(flock, weights=east, minlength=flocks),
                                   xp.bincount(flock, weights=north, minlength=flocks)) * flocks / x.size)

    def neighbours(self, flock, x, y):
        """All pairs of birds within a distance of 1, each bird with itself included."""
        xp, size = self.xp, self.p.size
        cell = flock * size**2 + xp.minimum(y.astype(int), size - 1) * size + xp.minimum(x.astype(int), size - 1)
        by_cell = xp.argsort(cell)
        count = xp.bincount(cell, minlength=len(self.around))
        first = xp.cumsum(count) - count      # where the birds of a cell start in ``by_cell``
        near = self.around[cell].ravel()      # nine cells for each bird
        number = count[near]
        ends = xp.cumsum(number)
        pair = xp.arange(int(ends[-1]))
        which = xp.searchsorted(ends, pair, side="right")
        bird = which // 9
        other = by_cell[first[near[which]] + pair - (ends - number)[which]]
        across, up = (xp.abs(v[bird] - v[other]) for v in (x, y))
        close = xp.minimum(across, size - across) ** 2 + xp.minimum(up, size - up) ** 2 < 1
        return bird[close], other[close]


# -- Theory for mixed birds ----------------------------------------------------


def response(noise, error, density, birds=1_000_000, seed=0):
    """How strongly a bird follows a slight common heading of all birds, if they are mixed.

    If the headings of all birds lean slightly to one side, the new heading of a
    bird leans ``response`` times as much. The number of other birds it sees is a
    Poisson number, as their places are random. Order grows from nothing if
    ``response`` is above 1."""
    rng = np.random.default_rng(seed)
    total = np.zeros(birds, complex)
    seen = 1 + rng.poisson(density * np.pi, birds)
    for k in range(seen.max()):
        total += (seen > k) * np.exp(2j * np.pi * rng.random(birds))
    if error == "steering":
        return float(np.abs(total).mean() * np.sinc(noise))  # sin(pi noise) / (pi noise)
    result = total + noise * seen * np.exp(2j * np.pi * rng.random(birds))
    return float((total * result.conj()).real @ (1 / np.abs(result)) / birds)


def order_begins(error, density, **sample):
    """The error below which order grows from nothing among mixed birds."""
    low, high = 0.0, 1.0
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (middle, high) if response(middle, error, density, **sample) > 1 else (low, middle)
    return (low + high) / 2


# -- The study -----------------------------------------------------------------


def simulate(device, steps, skip, **params):
    """Order of each flock after the first ``skip`` steps (step, flock), and the model."""
    model = Flock({"steps": steps, "show_progress": False, **params})
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    model.run()
    order = model.order[skip:]
    order = np.concatenate([am.to_host(model.xp.stack(order[start:start + 1_000]))
                            for start in range(0, len(order), 1_000)])
    gc.collect()  # free the memory of earlier models
    return order, model


def describe(order, noise):
    """Mean order of each flock, its variance, the Binder cumulant and a histogram."""
    square, fourth = (order**2).mean(axis=0), (order**4).mean(axis=0)
    return [{"noise": float(value), "order": float(order[:, k].mean()), "variance": float(order[:, k].var()),
             "binder": float(1 - fourth[k] / (3 * square[k] ** 2)),
             "histogram": np.histogram(order[:, k], 50, (0, 1))[0].tolist()}
            for k, value in enumerate(noise)]


def known(small, device):
    """The two transitions that Chaté et al. (2008) measured for 8,192 birds."""
    rows = []
    for error, middle in (("perception", 0.6144), ("steering", 0.478)):
        width = 0.012 if error == "perception" else 0.08
        noise = np.linspace(middle - width, middle + width, 5 if small else 17)
        order, _ = simulate(device, 400 if small else 220_000, 200 if small else 20_000, size=16 if small else 64,
                            error=error, noise=noise.tolist(), seed=1)
        flocks = describe(order, noise)
        rows.append({"error": error, "published": middle, "flocks": flocks,
                     "measured": max(flocks, key=lambda flock: flock["variance"])["noise"]})
        print(f"{error}: most variable at {rows[-1]['measured']:.4f}, published {middle}", flush=True)
    return {"rows": rows}


def sizes(small, device):
    """Errors in steering, for larger and larger flocks, from disorder and from order."""
    plans = {16: ([0.3, 0.6], 400)} if small else {
        16: (np.linspace(0.36, 0.60, 13).tolist(), 200_000),
        32: (np.linspace(0.36, 0.60, 13).tolist(), 200_000),
        64: (np.linspace(0.40, 0.54, 15).tolist(), 150_000),
        128: ([0.44, 0.45, 0.46, 0.465, 0.47, 0.475, 0.48, 0.49, 0.50], 100_000),
        256: ([0.45, 0.46, 0.465, 0.47, 0.475, 0.48, 0.49], 60_000)}
    rows = []
    for size, (noise, steps) in plans.items():
        for aligned in (False, True):
            order, _ = simulate(device, steps, steps // 3, size=size, noise=noise, aligned=aligned, seed=2)
            thin = order[:: max(1, len(order) // 400)]
            rows.append({"size": size, "birds": 2 * size**2, "aligned": aligned, "steps": steps,
                         "flocks": describe(order, noise), "course": np.round(thin.T, 3).tolist()})
            print(f"{rows[-1]['birds']} birds, aligned {aligned}: "
                  f"{[round(flock['order'], 2) for flock in rows[-1]['flocks']]}", flush=True)
    return {"rows": rows}


def mixed(small, device):
    """Birds at new places in every step, against theory."""
    rows, size = [], 16 if small else 128
    sample = {"birds": 50_000} if small else {"birds": 4_000_000}
    for error in ("steering", "perception"):
        begins = order_begins(error, 2.0, **sample)
        noise = begins + np.linspace(-0.1, 0.08, 4 if small else 19)
        for aligned in (False, True):
            order, _ = simulate(device, 400 if small else 6_000, 200 if small else 3_000, size=size,
                                error=error, noise=noise.tolist(), mixed=True, aligned=aligned, seed=3)
            rows.append({"error": error, "begins": begins, "aligned": aligned, "birds": 2 * size**2,
                         "flocks": describe(order, noise)})
        print(f"mixed, {error}: order begins at {begins:.4f}", flush=True)
    return {"rows": rows}


class Watched(Flock):
    """A flock that keeps a map of its birds, in squares of 2 by 2, every 500 steps."""

    def setup(self):
        super().setup()
        self.maps, self.headings = [], []

    def step(self):
        super().step()
        if (self.t + 1) % 500:
            return
        xp, wide, flocks = self.xp, self.p.size // 2, len(self.p.noise)
        flock, x, y, heading = self.agents.array("flock", "x", "y", "heading")
        across, up = (xp.minimum(v.astype(int) // 2, wide - 1) for v in (x, y))
        count = xp.bincount((flock * wide + up) * wide + across, minlength=flocks * wide**2)
        self.maps.append(am.to_host(count).reshape(flocks, wide, wide))
        self.headings.append(am.to_host(xp.arctan2(xp.bincount(flock, weights=xp.sin(heading), minlength=flocks),
                                                   xp.bincount(flock, weights=xp.cos(heading), minlength=flocks))))


def crowded(maps):
    """The share of the birds in the most crowded quarter of the square, in boxes of 8 by 8."""
    boxes = maps.reshape(*maps.shape[:-2], maps.shape[-2] // 4, 4, -1, 4).sum(axis=(-3, -1))
    boxes = np.sort(boxes.reshape(*maps.shape[:-2], -1))
    return boxes[..., -boxes.shape[-1] // 4:].sum(axis=-1) / boxes.sum(axis=-1)


def bands(small, device):
    """Four flocks next to the jump: is there a dense band when there is order?"""
    size, flocks, steps, skip = (32, 2, 2_000, 500) if small else (128, 4, 200_000, 20_000)
    model = Watched({"size": size, "noise": [0.47] * flocks, "steps": steps, "seed": 5, "show_progress": False})
    model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
    model.run()
    order = np.concatenate([am.to_host(model.xp.stack(model.order[start:start + 1_000]))
                            for start in range(0, steps, 1_000)])
    maps, headings = np.array(model.maps)[skip // 500:], np.array(model.headings)[skip // 500:]
    order = order[skip:]
    course = order.reshape(-1, 500, flocks).mean(axis=1)  # means over the 500 steps before each map
    k = int(np.ptp(course, axis=0).argmax())
    shots = [{"step": skip + 500 * (int(at) + 1), "order": float(order[500 * int(at) + 499, k]),
              "heading": float(headings[at, k]), "birds": maps[at, k].ravel().tolist()}
             for at in (course[:, k].argmin(), course[:, k].argmax())]
    return {"size": size, "birds": 2 * size**2, "noise": 0.47, "steps": steps, "skip": skip,
            "flocks": describe(order, [0.47] * flocks), "order": np.round(course.T, 4).tolist(),
            "crowded": np.round(crowded(maps).T, 4).tolist(), "shown": k, "shots": shots}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "flocking",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
    }
    for name, part in (("mixed", mixed), ("known", known), ("bands", bands), ("sizes", sizes)):
        begun = time.perf_counter()
        record[name] = part(args.small, device)
        record[name]["seconds"] = time.perf_counter() - begun
        print(f"{name}: {record[name]['seconds']:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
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
