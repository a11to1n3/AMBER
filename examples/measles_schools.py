#!/usr/bin/env python3
"""Case study: where would measles spread?

In the school year 2016-17, 3.1% of the pupils in the school records of
Washington State had an exemption from the measles vaccine. If these pupils
were spread evenly, one case would infect 0.9 others on average. They were not
spread evenly. This case study puts every pupil of the records into one agent
table, lets one case of measles arrive in each county, and asks where large
outbreaks follow.

* A pupil with an exemption is susceptible. Every other pupil counts as
  vaccinated and is susceptible with probability 1 - 0.97.
* An infected pupil makes ``r0`` contacts that could infect, a fraction
  ``within`` of them in the own school and the rest anywhere in the county.
* ``placement="even"`` deals the same susceptible pupils of each county out
  at random over its schools, as a calculation from the county's average
  vaccination rate assumes.

With even placement the model is checked against branching-process theory,
and with the real schools against the final-size equations of an epidemic in
many groups. The script also compares two ways of giving the same number of
extra vaccinations.

The school records are in ``docs/science/data/wa_schools_2016_17.csv``; the
script downloads that file if it is not there. Run the whole study::

    python examples/measles_schools.py --out docs/science/data/measles_schools.json          # CPU
    python examples/measles_schools.py --gpu --out docs/science/data/measles_schools.json    # GPU

``--small`` runs a short version in a few seconds.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

import ambr as am

S, I, R, V = 0, 1, 2, 3  # susceptible, infectious, recovered, immune by vaccine
EFFICACY = 0.97  # two doses of MMR vaccine (CDC)
DATA = Path(__file__).resolve().parent.parent / "docs/science/data/wa_schools_2016_17.csv"
DATA_URL = ("https://raw.githubusercontent.com/a11to1n3/AMBER/main/"
            "docs/science/data/wa_schools_2016_17.csv")


def load_schools(path=DATA):
    """The schools of Washington State: county, pupils, exempt pupils, and
    pupils with neither a complete record of vaccinations nor an exemption."""
    if not Path(path).exists():
        path, _ = urllib.request.urlretrieve(DATA_URL)
    return pl.read_csv(path).sort("county", maintain_order=True)


class MeaslesSchools(am.Model):
    """One case of measles arrives in every county of every copy of a state.

    ``schools`` is the table of ``load_schools``. One step is one generation
    of infections. ``copies`` independent copies of the state are simulated
    in one agent table, and no infection crosses a county line, so a run
    gives ``copies`` independent outbreaks for each county.
    """

    params = {
        "schools": (pl.DataFrame, None),
        "copies": (int, 1),
        "r0": (float, 15.0),
        "within": (float, 0.5),          # share of contacts in the own school
        "placement": (str, "schools"),   # or "even"
    }

    def setup(self):
        schools, copies = self.p.schools, self.p.copies
        rng = np.random.default_rng(self.p.seed)  # on the host, also in a GPU run
        pupils = np.tile(schools["pupils"].to_numpy(), copies)
        exempt = np.tile(schools["exempt"].to_numpy(), copies)
        county = schools["county"].rle_id().to_numpy().astype(np.int64)
        self.counties = int(county.max()) + 1
        county = (county + np.arange(copies)[:, None] * self.counties).ravel()
        school = np.repeat(np.arange(pupils.size), pupils)
        # The first pupils of each school are the exempt ones.
        rank = np.arange(school.size) - (np.cumsum(pupils) - pupils)[school]
        susceptible = rank < exempt[school]
        susceptible |= rng.random(school.size) >= EFFICACY
        place = county[school]
        if self.p.placement == "even":
            # Shuffle who is susceptible within each county of each copy.
            susceptible = susceptible[np.argsort(place + rng.random(school.size))]
        state = np.where(susceptible, S, V).astype(np.int8)
        # One susceptible pupil of each county, drawn at random, is infected.
        # The pupils are in the order of their counties.
        pool = np.flatnonzero(susceptible)
        number = np.bincount(place[pool], minlength=self.counties * copies)
        drawn = np.cumsum(number) - number + (rng.random(number.size) * number).astype(int)
        state[pool[drawn[number > 0]]] = I
        self.add_agents(school.size, school=school, county=place, state=state)
        self.per_school = pupils.astype(float)
        self.per_county = np.bincount(place, minlength=self.counties * copies).astype(float)
        self.over = False

    def step(self):
        if self.over:
            return
        xp = self.xp
        school, county, state = self.agents.array("school", "county", "state")
        infectious = state == I
        near = xp.bincount(school, weights=infectious, minlength=self.per_school.size)
        far = xp.bincount(county, weights=infectious, minlength=self.per_county.size)
        near = near / xp.asarray(self.per_school)
        far = far / xp.asarray(self.per_county)
        within = self.p.within
        pressure = self.p.r0 * (within * near[school] + (1 - within) * far[county])
        infected = (state == S) & (self.rng.random(state.size) < -xp.expm1(-pressure))
        state = xp.where(infected, I, xp.where(infectious, R, state))
        self.agents.state = state.astype(xp.int8)
        self.over = not bool(infected.any())


def outbreak_sizes(result, schools, copies):
    """Pupils infected by one case, for each copy (row) and county (column)."""
    agents = result.agents
    counties = schools["county"].n_unique()
    infected = agents.filter(pl.col("state").is_in([I, R]))
    sizes = np.bincount(infected["county"].to_numpy(), minlength=counties * copies)
    return sizes.reshape(copies, counties).astype(int)


# -- Theory --------------------------------------------------------------------


def susceptible_share(pupils, exempt):
    """Expected share of susceptible pupils."""
    return (exempt + (pupils - exempt) * (1 - EFFICACY)) / pupils


def first_case(pupils, share, r0=15.0, within=0.5):
    """Pupils infected by the first case, a susceptible pupil drawn at random.

    Susceptible pupils sit in schools with more susceptible pupils than the
    average, so this is above ``r0`` times the average share.
    """
    susceptible = pupils * share
    near = np.sum(susceptible * share) / susceptible.sum()
    far = susceptible.sum() / pupils.sum()
    return r0 * (within * near + (1 - within) * far)


def mean_small_outbreak(r):
    """Mean number of cases from one case, if each infects ``r < 1`` others."""
    return 1 / (1 - r)


def large_outbreak(pupils, share, r0=15.0, within=0.5):
    """Share of each school infected by a large outbreak, if schools are large.

    Solves ``z_j = s_j (1 - exp(-r0 (within z_j + (1 - within) z)))``, where
    ``s_j`` is the susceptible share of school ``j`` and ``z`` the infected
    share of the whole county.
    """
    z = share.copy()
    for _ in range(10_000):
        overall = np.sum(pupils * z) / pupils.sum()
        new = share * -np.expm1(-r0 * (within * z + (1 - within) * overall))
        if np.abs(new - z).max() < 1e-12:
            break
        z = new
    return z


# -- The study -----------------------------------------------------------------


def simulate(schools, copies, device, seed, batch=10, **params):
    """Outbreak sizes of ``copies`` copies, at most ``batch`` in one model."""
    sizes = []
    for start in range(0, copies, batch):
        count = min(batch, copies - start)
        model = MeaslesSchools({"schools": schools, "copies": count, "steps": 1_000,
                                "seed": seed + start, "show_progress": False, **params})
        model = model.gpu() if device == "gpu" else model.cpu(mode="vectorized")
        sizes.append(outbreak_sizes(model.run(), schools, count))
        gc.collect()  # free the memory of this model before the next one
    return np.concatenate(sizes)


def by_county(schools):
    """Pupils, exempt pupils and reproduction number of each county."""
    return (schools.group_by("county", maintain_order=True)
            .agg(pl.col("pupils").sum(), pl.col("exempt").sum(), pl.len().alias("schools")))


def statewide(schools, small, device):
    """Outbreaks if the susceptible pupils were spread evenly over the state.

    With ``within=0`` every contact is anywhere in the state, as branching
    theory assumes.
    """
    state = schools.with_columns(county=pl.lit("Washington"))
    share = susceptible_share(state["pupils"].sum(), state["exempt"].sum())
    rows = []
    for within, copies in ((0.0, 2 if small else 5_000), (0.5, 2 if small else 1_000)):
        sizes = simulate(state, copies, device, seed=5_000, placement="even", within=within)[:, 0]
        rows.append({"within": within, "copies": copies, "mean": float(sizes.mean()),
                     "mean_se": float(sizes.std() / math.sqrt(copies)),
                     "p20": float((sizes >= 20).mean()), "p71": float((sizes >= 71).mean()),
                     "largest": int(sizes.max())})
    return {"r": 15.0 * share, "susceptible": share,
            "mean_theory": mean_small_outbreak(15.0 * share), "rows": rows}


def counties(schools, small, device):
    """Outbreaks in every county, with real and with even placement."""
    copies = 2 if small else 1_000
    table = by_county(schools)
    r = 15.0 * susceptible_share(table["pupils"].to_numpy(), table["exempt"].to_numpy())
    real = simulate(schools, copies, device, seed=10_000)
    even = simulate(schools, copies, device, seed=20_000, placement="even")
    rows = []
    for k, row in enumerate(table.iter_rows(named=True)):
        here = schools.filter(pl.col("county") == row["county"])
        rows.append({
            **row,
            "r": float(r[k]),
            "first": float(first_case(here["pupils"].to_numpy(), susceptible_share(
                here["pupils"].to_numpy(), here["exempt"].to_numpy()))),
            "real_mean": float(real[:, k].mean()),
            "real_se": float(real[:, k].std() / math.sqrt(copies)),
            "real_median": float(np.median(real[:, k])),
            "real_20": float((real[:, k] >= 20).mean()),
            "real_71": float((real[:, k] >= 71).mean()),
            "real_q90": float(np.quantile(real[:, k], 0.9)),
            "even_mean": float(even[:, k].mean()),
            "even_sd": float(even[:, k].std()),
            "even_20": float((even[:, k] >= 20).mean()),
            "even_theory": mean_small_outbreak(r[k]) if r[k] < 1 else None,
        })
    return {"copies": copies, "within": 0.5, "r0": 15.0, "rows": rows}


def sensitivity(schools, small, device):
    """Every county again with other numbers and places of contacts."""
    copies = 2 if small else 1_000
    rows = []
    for r0, within in ((12.0, 0.5), (18.0, 0.5), (15.0, 0.0), (15.0, 0.25), (15.0, 0.75)):
        for placement in ("schools", "even"):
            sizes = simulate(schools, copies, device, seed=60_000, r0=r0, within=within,
                             placement=placement)
            rows.append({"r0": r0, "within": within, "placement": placement,
                         "mean": sizes.mean(axis=0).tolist(),
                         "se": (sizes.std(axis=0) / math.sqrt(copies)).tolist(),
                         "p20": (sizes >= 20).mean(axis=0).tolist()})
    return {"copies": copies, "counties": by_county(schools)["county"].to_list(), "rows": rows}


def clark(schools, small, device):
    """Clark County in detail: the size of outbreaks and what changes them."""
    here = schools.filter(pl.col("county") == "Clark")
    copies = 10 if small else 5_000
    pupils, exempt = here["pupils"].to_numpy(), here["exempt"].to_numpy()
    share = susceptible_share(pupils, exempt)
    rows = []
    for within in (0.0, 0.25, 0.5, 0.75):
        for r0 in ((15.0,) if within != 0.5 else (12.0, 15.0, 18.0)):
            sizes = simulate(here, copies, device, seed=30_000, batch=200,
                             r0=r0, within=within)[:, 0]
            z = large_outbreak(pupils, share, r0, within)
            large = sizes > 0.5 * float(np.sum(pupils * z))
            rows.append({
                "within": within, "r0": r0, "mean": float(sizes.mean()),
                "p20": float((sizes >= 20).mean()), "p71": float((sizes >= 71).mean()),
                "large_theory": float(np.sum(pupils * z)),
                "large": float(large.mean()),
                "large_mean": float(sizes[large].mean()) if large.any() else None,
            })
    sizes = simulate(here, copies, device, seed=40_000, batch=200)[:, 0]
    edges = np.geomspace(1, 10_000, 41)
    return {"copies": copies, "pupils": int(pupils.sum()), "exempt": int(exempt.sum()),
            "schools": int(pupils.size), "rows": rows,
            "edges": edges.tolist(), "sizes": np.histogram(sizes, edges)[0].tolist()}


def vaccinate(schools, doses, how, rng):
    """Vaccinate ``doses`` exempt pupils of a table of schools.

    ``how="random"`` picks them among all exempt pupils. ``how="lowest"``
    takes the school with the largest share of exempt pupils each time.
    """
    pupils, exempt = schools["pupils"].to_numpy(), schools["exempt"].to_numpy().copy()
    if how == "random":
        chosen = rng.choice(np.repeat(np.arange(exempt.size), exempt), doses, replace=False)
        exempt -= np.bincount(chosen, minlength=exempt.size)
    else:
        for _ in range(doses):
            exempt[np.argmax(exempt / pupils)] -= 1
    return schools.with_columns(exempt=exempt)


def doses(schools, small, device):
    """The same number of vaccinations in Clark County, given in two ways."""
    here = schools.filter(pl.col("county") == "Clark")
    copies = 10 if small else 5_000
    rng = np.random.default_rng(6)
    rows = []
    for within, counts in ((0.5, (0, 250, 500, 1_000, 1_500, 2_000)), (0.0, (500,)),
                           (0.25, (500,)), (0.75, (500,))):
        for count in counts:
            for how in ("random", "lowest"):
                sizes = simulate(vaccinate(here, count, how, rng), copies, device,
                                 seed=50_000, batch=200, within=within)[:, 0]
                rows.append({"within": within, "doses": count, "how": how,
                             "mean": float(sizes.mean()),
                             "mean_se": float(sizes.std() / math.sqrt(sizes.size)),
                             "p20": float((sizes >= 20).mean())})
    return {"copies": copies, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    schools = load_schools()
    record = {
        "study": "measles_schools",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
        "pupils": int(schools["pupils"].sum()),
        "exempt": int(schools["exempt"].sum()),
        "schools": schools.height,
    }
    for part in (statewide, counties, sensitivity, clark, doses):
        begun = time.perf_counter()
        record[part.__name__] = part(schools, args.small, device)
        print(f"{part.__name__}: {time.perf_counter() - begun:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    print("state average:", record["statewide"])
    top = sorted(record["counties"]["rows"], key=lambda row: -row["real_mean"])[:12]
    for row in top:
        print(f"{row['county']:<14}{row['pupils']:>8,} pupils  R {row['r']:.2f}  "
              f"mean {row['real_mean']:7.1f} (even {row['even_mean']:6.1f})  "
              f"20+ {row['real_20']:.3f} (even {row['even_20']:.3f})")
    names = record["sensitivity"]["counties"]
    for row in record["sensitivity"]["rows"]:
        order = sorted(zip(row["mean"], names), reverse=True)[:6]
        print(f"R0 {row['r0']:.0f}  within {row['within']:.2f}  {row['placement']:<8}",
              ", ".join(f"{name} {mean:.0f}" for mean, name in order))
    for row in record["clark"]["rows"] + record["doses"]["rows"]:
        print(row)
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
