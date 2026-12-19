#!/usr/bin/env python3
"""Case study: why do wild days on stock markets come in clusters?

Large daily gains and losses of the stock market are far more common than a
bell curve allows, and they come together: a wild day is followed by more
wild days for months. One explanation needs no news at all. Traders copy the
mood of other traders, so nervous and calm times arise by themselves (Kirman
1993; Alfarano, Lux and Wagner 2005).

``Market`` simulates this idea. Each trader is calm or nervous. In every
round a trader may take over the mood of another trader met at random, and
once in a while changes mood without being asked. Calm traders trade towards
the value of the companies and keep the price in place; nervous ones push it
around. The return of a day is therefore drawn with a spread in proportion to
the number of nervous traders per calm trader.

The case study fits the model's four numbers to 100 years of daily returns
of the U.S. market, three to the sizes of the returns and one to how long calm
and nervous times last, and then asks:

* Do the wild days cluster as they do in the real market?
* Does copying still matter if the market has many traders?

The returns are the factor ``Mkt-RF`` in the data library of Kenneth R.
French, which the script downloads. Run the whole study::

    python examples/market_moods.py --out docs/science/data/market_moods.json          # CPU
    python examples/market_moods.py --gpu --out docs/science/data/market_moods.json    # GPU

``--small`` runs a short version in a few seconds, without the download.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import platform
import time
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy as np

import ambr as am

DATA_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Research_Data_Factors_daily_CSV.zip")

CALM, NERVOUS = 0, 1

# The result of ``fit`` and ``fit_memory`` for the daily returns from July
# 1926 to October 2026: strength of the pull to each mood, the spread of the
# returns with as many nervous as calm traders, and the memory in days.
TO_NERVOUS, TO_CALM, SPREAD, MEMORY = 9.65, 4.52, 0.00316, 210.0

LAGS = (1, 5, 10, 20, 50, 100, 200, 400)
WILD = (3, 4, 5, 10)  # in standard deviations


class Market(am.Model):
    """``markets`` separate markets of ``traders`` traders each.

    A step is a round; ``rounds`` rounds make a day. ``shares`` holds the
    share of nervous traders of each market at the end of each day, and
    ``returns`` the return of the day.
    """

    params = {
        "traders": (int, 1_000),
        "markets": (int, 1),
        "rounds": (int, 1),
        "imitate": (float, 0.5),     # chance per round to copy another trader
        "to_nervous": (float, 0.0),  # chances per round to change without copying
        "to_calm": (float, 0.0),
        "spread": (float, SPREAD),
    }

    def setup(self):
        n, markets = self.p.traders, self.p.markets
        rng = self.rng  # in setup a NumPy generator, also in a GPU run
        share = self.p.to_nervous / (self.p.to_nervous + self.p.to_calm)
        self.add_agents(n * markets, mood=(rng.random(n * markets) < share).astype(np.int8))
        self.shares, self.returns = [], []

    def step(self):
        xp, n, markets = self.xp, self.p.traders, self.p.markets
        mood = self.agents.array("mood")
        other = self.rng.integers(0, n, (markets, n)) + xp.arange(markets)[:, None] * n
        copies = self.rng.random(mood.size) < self.p.imitate
        mood = xp.where(copies, mood[other.ravel()], mood)
        luck = self.rng.random(mood.size)
        self.agents.mood = xp.where(mood == CALM, luck < self.p.to_nervous,
                                    luck >= self.p.to_calm).astype(xp.int8)

    def update(self):
        if self.t % self.p.rounds == 0:
            n, markets = self.p.traders, self.p.markets
            nervous = self.agents.array("mood").reshape(markets, n).sum(axis=1)
            per_calm = nervous / self.xp.maximum(n - nervous, 1)
            self.shares.append(nervous / n)
            self.returns.append(self.p.spread * per_calm * self.rng.standard_normal(markets))


# -- Theory --------------------------------------------------------------------
#
# Kirman's model has one number per mood: how often a trader changes to it
# without copying, against how often two given traders copy each other. In a
# market of many traders the share of nervous traders then follows a beta
# distribution with these two numbers as parameters, and the ratio of nervous
# to calm traders a beta prime distribution. Returns have a power-law tail
# whose exponent is ``to_calm``.


def rules(traders, to_nervous=TO_NERVOUS, to_calm=TO_CALM, memory=MEMORY):
    """Parameters of ``Market`` with these two numbers and this memory.

    In one round two given traders copy each other at the effective rate
    ``imitate * (1 - imitate / 2) / traders``; the second factor corrects for all
    traders copying at the same time.
    """
    daily = traders / (memory * (to_nervous + to_calm))
    rounds = max(1, math.ceil(daily / 0.4))
    imitate = 1 - math.sqrt(1 - 2 * daily / rounds)
    pair = daily / rounds / traders
    return {"traders": traders, "rounds": rounds, "imitate": imitate,
            "to_nervous": to_nervous * pair, "to_calm": to_calm * pair}


def mood_ratio(to_nervous, to_calm):
    """Values and weights of the number of nervous traders per calm trader."""
    log_ratio = np.linspace(-9, 9, 601)
    norm = math.lgamma(to_nervous) + math.lgamma(to_calm) - math.lgamma(to_nervous + to_calm)
    weight = np.exp(to_nervous * log_ratio - norm
                    - (to_nervous + to_calm) * np.logaddexp(0, log_ratio))
    return np.exp(log_ratio), weight * (log_ratio[1] - log_ratio[0])


def density(returns, to_nervous=TO_NERVOUS, to_calm=TO_CALM, spread=SPREAD):
    """Density of the daily return."""
    ratio, weight = mood_ratio(to_nervous, to_calm)
    sd = spread * ratio
    bell = np.exp(-0.5 * (np.asarray(returns)[:, None] / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    return bell @ weight


def beyond(size, to_nervous=TO_NERVOUS, to_calm=TO_CALM):
    """Share of days beyond ``size`` standard deviations.

    The returns have a standard deviation only if ``to_calm`` is above 2.
    """
    if to_calm <= 2:
        return None
    ratio, weight = mood_ratio(to_nervous, to_calm)
    limit = size * math.sqrt(weight @ ratio**2) / ratio
    return float(sum(w * math.erfc(x / math.sqrt(2)) for w, x in zip(weight, limit)))


def clustering(lags, memory, to_nervous=TO_NERVOUS, to_calm=TO_CALM, traders=400):
    """Autocorrelation of absolute returns, from the moves of the number of
    nervous traders up and down by one."""
    pair = 1 / (memory * (to_nervous + to_calm))
    nervous = np.arange(traders + 1.0)
    up = (traders - nervous) * pair * (to_nervous + nervous)
    down = nervous * pair * (to_calm + traders - nervous)
    log_share = np.concatenate([[0], np.cumsum(np.log(up[:-1] / down[1:]))])
    share = np.exp(log_share - log_share.max())
    share /= share.sum()
    link = np.sqrt(up[:-1] * down[1:])
    rates, modes = np.linalg.eigh(np.diag(-up - down) + np.diag(link, 1) + np.diag(link, -1))
    ratio = nervous / np.maximum(traders - nervous, 1)
    parts = (modes.T @ (np.sqrt(share) * ratio)) ** 2
    mean = share @ ratio
    together = np.array([parts @ np.exp(rates * lag) for lag in lags]) - mean**2
    return 2 / math.pi * together / (share @ ratio**2 - 2 / math.pi * mean**2)


# -- The real market -----------------------------------------------------------


def load_returns(url=DATA_URL):
    """Dates and daily returns of the U.S. market above the interest rate."""
    with urllib.request.urlopen(url, timeout=60) as reply:
        archive = zipfile.ZipFile(io.BytesIO(reply.read()))
    table = [line.split(",") for line in archive.read(archive.namelist()[0]).decode("latin1").splitlines()]
    table = [line for line in table if len(line) >= 5 and len(line[0].strip()) == 8
             and line[0].strip().isdigit()]
    return (np.array([int(line[0]) for line in table]),
            np.array([float(line[1]) for line in table]) / 100)


def likelihood(returns, to_nervous, to_calm):
    """Log-likelihood and the spread that gives the mean absolute return."""
    ratio, weight = mood_ratio(to_nervous, to_calm)
    spread = np.abs(returns).mean() * math.sqrt(math.pi / 2) / (weight @ ratio)
    values, count = np.unique(returns, return_counts=True)
    return count @ np.log(density(values, to_nervous, to_calm, spread)), spread


def fit(returns):
    """The two pulls and the spread with the largest likelihood.

    Searches in smaller and smaller steps. The days count as independent,
    so the fit uses how often a return occurs, not its place in time.
    """
    returns = returns - returns.mean()
    here, step = np.log([5.0, 4.0]), 0.4
    best = likelihood(returns, *np.exp(here))[0]
    moves = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    while step > 1e-3:
        found = [likelihood(returns, *np.exp(here + step * move))[0] for move in moves]
        if max(found) > best:
            here, best = here + step * moves[int(np.argmax(found))], max(found)
        else:
            step /= 2
    to_nervous, to_calm = np.exp(here)
    return float(to_nervous), float(to_calm), float(likelihood(returns, to_nervous, to_calm)[1])


def fit_memory(returns, to_nervous, to_calm):
    """Memory in days with the closest autocorrelation over 400 days."""
    lags = np.arange(1, 401)
    real = autocorrelation(np.abs(returns - returns.mean()), lags)
    choices = np.arange(20, 1_001, 10)
    misses = [np.sum((clustering(lags, memory, to_nervous, to_calm, 200) - real) ** 2)
              for memory in choices]
    return float(choices[int(np.argmin(misses))])


# -- Measures ------------------------------------------------------------------


def autocorrelation(values, lags):
    values = values - values.mean()
    return np.array([(values[:-lag] * values[lag:]).mean() for lag in lags]) / values.var()


def tail_exponent(returns, share=0.01):
    """Hill's estimate from the largest ``share`` of the absolute returns."""
    size = np.sort(np.abs(returns))[::-1]
    count = round(share * size.size)
    return float(1 / np.mean(np.log(size[:count] / size[count])))


def measures(returns):
    """What the study compares between the real and the simulated markets."""
    returns = returns - returns.mean()
    size = np.abs(returns) / returns.std()
    return {"sd": float(returns.std()), "largest": float(size.max()),
            "beyond": [float((size > k).mean()) for k in WILD],
            "tail_exponent": tail_exponent(returns),
            "clustering": autocorrelation(size, LAGS).tolist(),
            "returns": autocorrelation(returns, LAGS).tolist()}


def curve(returns, points=60):
    """Share of days beyond each size, in standard deviations."""
    size = np.sort(np.abs(returns - returns.mean()) / returns.std())
    at = np.geomspace(0.1, 30, points)
    return (1 - np.searchsorted(size, at) / size.size).tolist()


# -- The study -----------------------------------------------------------------


def simulate(device, days, markets, seed, warmup=1_000, **params):
    """Returns and nervous shares (day, market) after a warm-up."""
    model = Market({"steps": (warmup + days) * params["rounds"], "markets": markets,
                    "seed": seed, "show_progress": False, **params})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()
    columns = [np.asarray(am.gpu.to_host(model.xp.stack(rows)))[-days:]
               for rows in (model.returns, model.shares)]
    return columns


def real_market():
    """The measures of the U.S. market and the fit of the model to it."""
    date, returns = load_returns()
    found = fit(returns)
    half = returns.size // 2
    halves = []
    for part in (returns[:half], returns[half:]):
        own = fit(part)
        halves.append({"fit": own, "memory": fit_memory(part, *own[:2]),
                       "clustering": autocorrelation(np.abs(part - part.mean()), LAGS).tolist()})
    month = date // 100
    starts = np.flatnonzero(np.diff(month, prepend=0))
    size = np.abs(returns - returns.mean())
    return {"first": int(date[0]), "last": int(date[-1]), "days": int(returns.size),
            **measures(returns), "curve": curve(returns),
            "fit": {"to_nervous": found[0], "to_calm": found[1], "spread": found[2],
                    "memory": fit_memory(returns, *found[:2])},
            "halves": halves, "half": int(date[half]),
            "months": month[starts].tolist(),
            "monthly": np.round(np.add.reduceat(size, starts)
                                / np.diff(starts, append=size.size), 6).tolist()}


def comparison(small, device, days):
    """Simulated markets of the same length as the real record."""
    markets = 10 if small else 400
    returns, shares = simulate(device, days, markets, seed=1, **rules(1_000))
    each = [measures(column) for column in returns.T]
    ranges = {}
    for name in ("sd", "largest", "beyond", "tail_exponent", "clustering", "returns"):
        values = np.array([one[name] for one in each])
        ranges[name] = np.quantile(values, [0.05, 0.5, 0.95], axis=0).tolist()
    months = returns[: days // 21 * 21, 0].reshape(-1, 21)
    return {"traders": 1_000, "markets": markets, "days": days, **ranges,
            "share_mean": float(shares.mean()), "share_sd": float(shares.std()),
            "share_sd_theory": beta_sd(TO_NERVOUS, TO_CALM),
            "curve": np.mean([curve(column) for column in returns.T], axis=0).tolist(),
            "monthly": np.round(np.abs(months).mean(axis=1), 6).tolist(),
            "theory": {"beyond": [beyond(k) for k in WILD],
                       "clustering": clustering(LAGS, MEMORY).tolist()}}


def beta_sd(a, b):
    """Standard deviation of a beta distribution."""
    return math.sqrt(a * b / (a + b + 1)) / (a + b)


def sizes(small, device):
    """Markets of more and more traders, with two rules of copying.

    ``"share"`` keeps the chance that two given traders meet, so that each
    trader copies more others a day in a larger market. ``"fixed"`` keeps the
    number of others that a trader copies at that of 1,000 traders.
    """
    days = 2_000 if small else 20_000
    base = rules(1_000)
    rows = []
    for rule, all_sizes in (("share", (100, 1_000, 10_000, 100_000)),
                            ("fixed", (100, 1_000, 10_000, 100_000, 1_000_000))):
        for n in all_sizes[:2] if small else all_sizes:
            params = rules(n) if rule == "share" else {**base, "traders": n}
            length, markets = days, 10 if small else max(4, min(200, 1_000_000 // n))
            if rule == "share" and n == 100_000:
                length, markets = 5_000, 10
            returns, shares = simulate(device, length, markets, seed=2, warmup=1_000, **params)
            size = np.abs(returns) / returns.std()
            pull = (TO_NERVOUS, TO_CALM)
            if rule == "fixed":
                pull = (TO_NERVOUS * n / 1_000, TO_CALM * n / 1_000)
            rows.append({"rule": rule, "traders": n, "markets": markets, "days": length,
                         "copied": params["imitate"] * params["rounds"],
                         "share_sd": float(shares.std()), "share_sd_theory": beta_sd(*pull),
                         "beyond": [float((size > k).mean()) for k in WILD],
                         "beyond_theory": [beyond(k, *pull) for k in WILD],
                         "clustering": float(np.mean([autocorrelation(np.abs(column), (20,))[0]
                                                      for column in returns.T]))})
    return {"rows": rows, "bell": [math.erfc(k / math.sqrt(2)) for k in WILD]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true", help="run the models on the GPU")
    parser.add_argument("--small", action="store_true", help="a short run")
    parser.add_argument("--out", help="write the record to this JSON file")
    args = parser.parse_args(argv)
    device = "gpu" if args.gpu else "cpu"
    started = time.perf_counter()
    record = {
        "study": "market_moods",
        "ambr": am.__version__,
        "device": device,
        "gpu": _gpu_name() if args.gpu else None,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "small": args.small,
    }
    if not args.small:
        record["real"] = real_market()
        print(f"fit: {record['real']['fit']}, halves {record['real']['halves']}")
    days = 2_000 if args.small else record["real"]["days"]
    for name, part in (("model", lambda: comparison(args.small, device, days)),
                       ("sizes", lambda: sizes(args.small, device))):
        begun = time.perf_counter()
        record[name] = part()
        print(f"{name}: {time.perf_counter() - begun:.0f} s", flush=True)
    record["seconds"] = time.perf_counter() - started
    for name in ("sd", "largest", "beyond", "tail_exponent", "clustering", "returns"):
        if "real" in record:
            print(f"{name:<14} real  {np.round(record['real'][name], 4)}")
        for label, values in zip(("5%", "median", "95%"), record["model"][name]):
            print(f"{name:<14} {label:<6}{np.round(values, 4)}")
    print("theory", {k: np.round(v, 4) for k, v in record["model"]["theory"].items()})
    for row in record["sizes"]["rows"]:
        wild = row["beyond_theory"][1]  # None when the returns have no standard deviation
        print(f"{row['rule']:<6}{row['traders']:>10,} traders  sd of the share {row['share_sd']:.4f} "
              f"(theory {row['share_sd_theory']:.4f})  beyond 4 sd {row['beyond'][1]:.5f} "
              f"(theory {'none' if wild is None else format(wild, '.5f')})  "
              f"clustering {row['clustering']:.3f}")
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
