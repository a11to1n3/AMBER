#!/usr/bin/env python3
"""Draw the figures of the case studies from their records.

The records are written by the case-study scripts::

    python examples/wealth_tails.py --gpu --out docs/science/data/wealth_tails.json
    python examples/epidemic_size.py --gpu --out docs/science/data/epidemic_size.json
    python docs/science/make_figures.py

The figures are written to ``docs/science/images/`` as SVG. The colours and
fonts are those of the example gallery (``docs/make_gallery.py``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IMAGES = HERE / "images"


def _gallery():
    spec = importlib.util.spec_from_file_location("make_gallery", HERE.parent / "make_gallery.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_gallery"] = module  # its dataclasses look the module up
    spec.loader.exec_module(module)
    return module


G = _gallery()
SERIES = (G.BLUE, G.ORANGE, G.AQUA, G.CHARCOAL, G.YELLOW)


def _figure(plt, width=7.2, height=2.9):
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    for axis in axes:
        axis.grid(True, which="major")
    return fig, axes


def _label(axis, letter, title):
    axis.set_title(f"{letter}  {title}", loc="left", fontsize=9.5, color=G.INK, pad=8)


def _save(fig, name, out):
    fig.tight_layout()
    path = out / name
    fig.savefig(path, format="svg", metadata={"Date": None})
    print(f"wrote {path}")


# -- Wealth tails ----------------------------------------------------------------


def wealth_laws(plt, record, out):
    laws = record["laws"]
    fig, (left, right) = _figure(plt)
    edges = np.asarray(laws["exponential"]["edges"])
    density = np.asarray(laws["exponential"]["density"])
    left.stairs(density, edges, fill=True, color=G.BLUE, alpha=0.35, label="simulation")
    grid = np.linspace(0, edges[-1], 200)
    left.plot(grid, np.exp(-grid), color=G.CHARCOAL, label=r"$e^{-w}$")
    left.set_xlabel("wealth (mean = 1)")
    left.set_ylabel("share of agents per unit wealth")
    left.legend(frameon=False)
    _label(left, "a", "No saving: an exponential law")

    rates = laws["rates"]
    lam = np.linspace(0, 0.95, 200)
    from math import exp, lgamma, pi, sqrt

    def theory(value):
        shape = 1 + 3 * value / (1 - value)
        return exp(lgamma(shape + 0.5) - lgamma(shape + 1)) / sqrt(pi)

    right.plot(lam, [theory(v) for v in lam], color=G.CHARCOAL, label="gamma law")
    right.plot([r["lam"] for r in rates], [r["gini"] for r in rates], "o", color=G.ORANGE,
               label="simulation")
    right.set_xlabel(r"saving rate $\lambda$, the same for everyone")
    right.set_ylabel("Gini coefficient")
    right.set_ylim(0, 0.55)
    right.legend(frameon=False)
    _label(right, "b", "Equal saving: a gamma law")
    _save(fig, "wealth_laws.svg", out)


def wealth_tail(plt, record, out):
    snapshots = record["tail"]["snapshots"]
    fig, (left, right) = _figure(plt)
    for colour, (t, snap) in zip(SERIES, snapshots.items()):
        label = f"after {int(t):,} rounds"
        inverse = np.asarray(snap["inverse"])
        left.plot(inverse, snap["mean"], "o", ms=3.5, color=colour, label=label)
        left.plot(inverse, snap["c"] * inverse, "--", lw=1.0, color=colour)
        above = np.asarray(snap["above"])
        keep = above > 0
        right.plot(np.asarray(snap["levels"])[keep], above[keep], color=colour)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel(r"$1 / (1 - \lambda)$")
    left.set_ylabel("mean wealth of agents")
    left.legend(frameon=False, fontsize=8)
    _label(left, "a", r"Mean wealth heads for $c / (1 - \lambda)$")
    guide = np.geomspace(1, 1e4, 10)
    right.plot(guide, 0.3 / guide, ":", color=G.INK_2, lw=1.2, label="slope $-1$")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_ylim(1e-7, 1.5)
    right.set_xlabel("wealth $w$ (mean = 1)")
    right.set_ylabel("share of agents with more than $w$")
    right.legend(frameon=False, fontsize=8, loc="upper right")
    _label(right, "b", "A Pareto tail that keeps growing")
    _save(fig, "wealth_tail.svg", out)


def wealth_settling(plt, record, out):
    settling = record["settling"]
    fig, (left, right) = _figure(plt)
    infinite = settling["infinite"]
    for axis, key in ((left, "top1"), (right, "c")):
        axis.plot(infinite["t"], infinite[key], "--", color=G.INK_2, lw=1.2,
                  label="mean field, endless economy")
    for colour, run in zip(SERIES, settling["runs"]):
        label = f"{run['n']:,} agents"
        left.plot(run["t"], run["top1"], color=colour, label=label)
        left.plot([run["t"][-1] * 1.6], [run["settled_top1"]], "<", color=colour, ms=6)
        right.plot(run["t"], run["c"], color=colour, label=label)
    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_xlabel("rounds of trade")
    left.set_ylabel("share of the richest 1%")
    left.set_ylim(0, 1)
    left.legend(frameon=False, fontsize=8, loc="upper left")
    _label(left, "a", "The richest 1% keep gaining")
    right.set_ylabel(r"$c$, mean wealth of a non-saver")
    right.set_ylim(0, 0.5)
    _label(right, "b", "Everyone else keeps losing")
    _save(fig, "wealth_settling.svg", out)


# -- Epidemic size -----------------------------------------------------------------


def epidemic_odds(plt, record, out):
    odds = record["odds"]
    fig, (left, right) = _figure(plt)
    row = next(r for r in odds["rows"] if r["r0"] == 2.0)
    sizes = np.asarray(row["sizes"]) / odds["town_size"]
    left.hist(sizes, bins=np.linspace(0, 1, 51), color=G.BLUE, alpha=0.6, edgecolor="none")
    left.axvline(row["z"], color=G.CHARCOAL, lw=1.2, ls="--")
    left.text(row["z"] - 0.03, left.get_ylim()[1] * 0.5, f"z = {row['z']:.3f}", ha="right",
              color=G.INK_2, fontsize=8)
    left.set_yscale("log")
    left.set_ylim(bottom=0.7)
    left.set_xlabel("share of the town ever infected")
    left.set_ylabel("towns")
    _label(left, "a", f"{odds['towns']:,} towns of {odds['town_size']:,}, $R_0$ = 2")
    r0 = np.linspace(1.01, 3.2, 200)
    from math import exp

    def z(value):
        low, high = 1e-12, 1.0
        for _ in range(80):
            mid = (low + high) / 2
            low, high = (mid, high) if 1 - exp(-value * mid) - mid > 0 else (low, mid)
        return low

    right.plot(r0, [z(v) for v in r0], color=G.CHARCOAL, label="$z$, from $z = 1 - e^{-R_0 z}$")
    rows = odds["rows"]
    right.plot([r["r0"] for r in rows], [r["large_mean"] for r in rows], "s", mfc="white",
               ms=9, color=G.BLUE, label="share infected in a large outbreak")
    right.plot([r["r0"] for r in rows], [r["large"] for r in rows], "o", ms=4.5,
               color=G.ORANGE, label="share of towns with a large outbreak")
    right.set_xlabel("$R_0$")
    right.set_ylim(0, 1)
    right.legend(frameon=False, fontsize=8, loc="lower right")
    _label(right, "b", "One number gives both odds and size")
    _save(fig, "epidemic_odds.svg", out)


def epidemic_towns(plt, record, out):
    towns = record["towns"]
    fig, (left, right) = _figure(plt)
    rows = towns["rows"]
    n = [r["n"] for r in rows]
    left.axhline(towns["sd_theory"], color=G.CHARCOAL, lw=1.2, ls="--", label="theory")
    # Two standard errors of a standard deviation from m large outbreaks.
    spread = [2 * r["sd_over_root_n"] / np.sqrt(2 * (r["large_towns"] - 1)) for r in rows]
    left.errorbar(n, [r["sd_over_root_n"] for r in rows], yerr=spread, fmt="o", capsize=3,
                  color=G.ORANGE, label="simulation, ±2 standard errors")
    left.set_xscale("log")
    left.set_ylim(0, 1.0)
    left.set_xlabel("people per town $N$")
    left.set_ylabel(r"standard deviation / $\sqrt{N}$")
    left.legend(frameon=False, fontsize=8)
    _label(left, "a", r"Large outbreaks scatter like $\sqrt{N}$")
    k = np.arange(1, 11)
    right.plot(k, towns["borel"], color=G.CHARCOAL, lw=1.2, label="Borel probabilities")
    many = [row for row in rows if row["towns"] >= 1_000]
    for colour, row in zip(SERIES, many):
        # Sizes that no town reached have no place on the log scale.
        seen = np.asarray(row["small"]) > 0
        right.plot(k[seen], np.asarray(row["small"])[seen], "o", ms=3.5, color=colour,
                   alpha=0.85, label=f"N = {row['n']:,}")
    right.set_yscale("log")
    right.set_xlabel("people infected in all")
    right.set_ylabel("share of towns")
    right.legend(frameon=False, fontsize=8, loc="lower left")
    _label(right, "b", "Sizes of small outbreaks")
    _save(fig, "epidemic_towns.svg", out)


def epidemic_activity(plt, record, out):
    rows = record["activity"]["rows"]
    fig, (left, right) = _figure(plt)
    cv2 = np.linspace(0, 2.1, 200)
    for colour, r0 in zip(SERIES, sorted({r["r0"] for r in rows})):
        mine = [r for r in rows if r["r0"] == r0]
        x = [1 / r["shape"] if r["shape"] > 0 else 0.0 for r in mine]
        left.plot(x, [r["final"] for r in mine], "o", color=colour, label=f"$R_0$ = {r0:g}")
        right.plot(x, [r["herd"] for r in mine], "o", color=colour, label=f"$R_0$ = {r0:g}")
        right.plot(cv2, 1 - r0 ** (-1 / (1 + 2 * cv2)), color=colour, lw=1.2)
        left.plot(cv2, [_final(r0, v) for v in cv2], color=colour, lw=1.2)
    for axis in (left, right):
        axis.set_xlabel("variation in activity, CV$^2$ = $1/k$")
        axis.set_ylim(0, 1)
        axis.legend(frameon=False, fontsize=8)
    left.set_ylabel("share ever infected")
    _label(left, "a", "Final size")
    right.set_ylabel("share infected when R falls to 1")
    _label(right, "b", "Herd immunity threshold")
    _save(fig, "epidemic_activity.svg", out)


def _final(r0, cv2):
    if cv2 == 0:
        low, high = 1e-12, 1.0
        f = lambda z: 1 - np.exp(-r0 * z) - z  # noqa: E731
    else:
        k = 1 / cv2
        beta = r0 / (1 + cv2)
        low, high = 1e-12, 50 * r0
        f = lambda t: beta * (1 - (1 + t / k) ** (-k - 1)) - t  # noqa: E731
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) > 0 else (low, mid)
    return low if cv2 == 0 else 1 - (1 + low * cv2) ** (-1 / cv2)


# -- Lynx cycles --------------------------------------------------------------------


def lynx_patch(plt, record, out):
    example, cycles = record["example"], record["cycles"]
    fig, (left, right) = _figure(plt)
    time = example["time"]
    left.plot(time, example["one"], color=G.ORANGE, lw=1.0, label="one patch")
    left.plot(time, example["mean"], color=G.BLUE, lw=2.2, label=f"mean of {example['patches']} patches")
    left.plot(time, example["equations"], "--", color=G.CHARCOAL, lw=1.0, label="averaged equations")
    left.set_xlabel("time")
    left.set_ylabel("share of predators")
    left.set_ylim(0.15, 0.62)
    left.legend(frameon=False, fontsize=8, loc="upper right")
    _label(left, "a", "Each patch keeps cycling, their mean settles")
    right.plot(cycles["frequency"], cycles["power"], "o", ms=3, color=G.ORANGE, label="simulation")
    right.plot(cycles["frequency"], cycles["theory"], color=G.CHARCOAL, label="theory")
    right.set_xlabel("frequency (cycles per unit of time)")
    right.set_ylabel(r"power of the predators $\times\ n$")
    right.set_ylim(bottom=0)
    right.legend(frameon=False, fontsize=8)
    _label(right, "b", "Chance is amplified at one rhythm")
    _save(fig, "lynx_patch.svg", out)


def lynx_sizes(plt, record, out):
    rows = record["sizes"]["rows"]
    fig, (left, right) = _figure(plt)
    n = np.array([row["n"] for row in rows])
    alive = [row for row in rows if row["relative_sd"]]
    left.plot(n, record["sizes"]["root"] / np.sqrt(n), color=G.CHARCOAL, label=r"theory, $\sim 1/\sqrt{n}$")
    left.plot([row["n"] for row in alive], [row["relative_sd"] for row in alive], "o",
              color=G.ORANGE, label="simulation")
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("places per patch $n$")
    left.set_ylabel("standard deviation / mean")
    left.legend(frameon=False, fontsize=8)
    _label(left, "a", "Larger patches have smaller cycles")
    right.plot(n, [row["extinct"] for row in rows], "o-", color=G.BLUE)
    right.set_xscale("log")
    right.set_xlabel("places per patch $n$")
    right.set_ylabel("share of patches")
    _label(right, "b", "Patches that lost a species")
    _save(fig, "lynx_sizes.svg", out)


def lynx_record(plt, record, out):
    found = record["lynx"]
    row = next(r for r in found["rows"] if "sample" in r)
    fig, (left, right) = _figure(plt)
    years = np.arange(1821, 1935)
    real = np.log10(_script("lynx_cycles").LYNX)
    model = np.log10(row["sample"])
    left.plot(years, real - real.mean(), color=G.CHARCOAL, label="lynx")
    left.plot(years, model - model.mean(), color=G.ORANGE, label=f"model, {row['n']:,} places")
    left.set_xlabel("year")
    left.set_ylabel(r"$\log_{10}$ of the number, from its mean")
    left.set_ylim(-1.35, 1.6)
    left.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)
    _label(left, "a", "The swings of the lynx are far larger")
    low, middle, high = row["correlation"]
    years = np.arange(len(middle))
    right.axhline(0, color=G.INK_2, lw=0.6)
    right.fill_between(years, low, high, color=G.ORANGE, alpha=0.25, lw=0,
                       label=f"middle 90% of {row['patches']} simulations")
    right.plot(years, middle, color=G.ORANGE, lw=1.4, label="median")
    right.plot(years, found["correlation"], color=G.CHARCOAL, lw=1.4, label="lynx")
    right.set_ylim(-0.75, 1.5)
    right.set_xlabel("years between")
    right.set_ylabel("correlation with itself")
    right.legend(frameon=False, fontsize=8, loc="upper right")
    _label(right, "b", "The lynx keep their rhythm longer")
    _save(fig, "lynx_record.svg", out)


# -- Market moods -------------------------------------------------------------------


def market_century(plt, record, out):
    real, model = record["real"], record["model"]
    fig, axes = _figure(plt)
    months = np.asarray(real["months"])
    years = months // 100 + (months % 100 - 0.5) / 12
    axes[0].plot(years, 100 * np.asarray(real["monthly"]), color=G.CHARCOAL, lw=0.7)
    axes[1].plot(np.arange(len(model["monthly"])) / 12, 100 * np.asarray(model["monthly"]),
                 color=G.ORANGE, lw=0.7)
    top = 1.05 * 100 * max(max(real["monthly"]), max(model["monthly"]))
    for axis in axes:
        axis.set_ylim(0, top)
        axis.set_ylabel("mean daily move in a month (%)")
    axes[0].set_xlabel("year")
    axes[1].set_xlabel("year of the simulation")
    _label(axes[0], "a", "U.S. stock market")
    _label(axes[1], "b", f"One market of {model['traders']:,} simulated traders")
    _save(fig, "market_century.svg", out)


def market_facts(plt, record, out):
    from math import erfc

    real, model = record["real"], record["model"]
    fig, (left, right) = _figure(plt)
    at = np.geomspace(0.1, 30, len(real["curve"]))
    for curve, style, colour, label in ((real["curve"], "o", G.CHARCOAL, "U.S. market"),
                                        (model["curve"], "-", G.ORANGE, "model")):
        curve = np.asarray(curve)
        seen = curve > (0.5 / real["days"] if style == "o" else 1e-6)
        left.plot(at[seen], curve[seen], style, ms=3.5, color=colour, label=label)
    left.plot(at, [erfc(x / 2**0.5) for x in at], "--", color=G.INK_2, lw=1.2, label="bell curve")
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_ylim(1e-5, 1.5)
    left.set_xlim(0.3, 30)
    left.set_xlabel("size of the move (standard deviations)")
    left.set_ylabel("share of days with a larger move")
    left.legend(frameon=False, fontsize=8, loc="lower left")
    _label(left, "a", "The fit: sizes of the moves")
    lags = _script("market_moods").LAGS
    low, middle, high = np.asarray(model["clustering"])
    right.fill_between(lags, low, high, color=G.ORANGE, alpha=0.25, lw=0,
                       label=f"middle 90% of {model['markets']} simulations")
    right.plot(lags, middle, color=G.ORANGE, label="median")
    right.plot(lags, real["clustering"], "o", ms=4, color=G.CHARCOAL, label="U.S. market")
    right.set_xscale("log")
    right.set_xlabel("days between two moves")
    right.set_ylabel("correlation of their sizes")
    right.set_ylim(-0.05, 0.6)
    right.legend(frameon=False, fontsize=8)
    _label(right, "b", "The test: how the moves cluster")
    _save(fig, "market_facts.svg", out)


def market_sizes(plt, record, out):
    sizes, script = record["sizes"], _script("market_moods")
    fig, (left, right) = _figure(plt)
    grid = np.geomspace(100, 1_000_000, 60)
    for colour, marker, rule, label in (
            (G.ORANGE, "o", "share", "copies more in larger markets"),
            (G.BLUE, "s", "fixed", "copies a fixed number")):
        rows = [row for row in sizes["rows"] if row["rule"] == rule]
        n = [row["traders"] for row in rows]
        fine = grid[grid <= 1.01 * max(n)]
        pulls = [(script.TO_NERVOUS * k, script.TO_CALM * k)
                 for k in (fine / 1_000 if rule == "fixed" else np.ones(fine.size))]
        left.plot(fine, [script.beta_sd(*pull) for pull in pulls], color=colour, lw=1.0)
        left.plot(n, [row["share_sd"] for row in rows], marker, color=colour, label=label)
        # For fewer traders with fixed copying, the law has a huge or no sd.
        kept = [(size, pull) for size, pull in zip(fine, pulls)
                if rule == "share" or size >= 950]
        right.plot([size for size, _ in kept], [script.beyond(4, *pull) for _, pull in kept],
                   color=colour, lw=1.0)
        right.plot(n, [row["beyond"][1] for row in rows], marker, color=colour)
    right.axhline(record["real"]["beyond"][1], ls=":", lw=1.5, color=G.CHARCOAL, label="U.S. market")
    right.axhline(sizes["bell"][1], ls="--", lw=1.2, color=G.INK_2, label="bell curve")
    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("traders in the market")
    left.legend(frameon=False, fontsize=8, loc="lower left")
    right.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 0.08))
    left.set_ylabel("sd of the nervous share")
    _label(left, "a", "How far the mood swings")
    right.set_ylabel("share of days beyond 4 sd")
    _label(right, "b", "How many days are wild")
    _save(fig, "market_sizes.svg", out)


# -- Measles ------------------------------------------------------------------------


def measles_counties(plt, record, out):
    rows = record["counties"]["rows"]
    fig, (left, right) = _figure(plt)
    size = [12 + row["pupils"] / 2_500 for row in rows]
    r = [row["r"] for row in rows]
    for axis, even, real in ((left, "even_mean", "real_mean"), (right, "even_20", "real_20")):
        axis.scatter(r, [row[even] for row in rows], s=size, color=G.BLUE, alpha=0.6, lw=0,
                     label="dealt out evenly")
        axis.scatter(r, [row[real] for row in rows], s=size, color=G.ORANGE, alpha=0.75, lw=0,
                     label="in their real schools")
        axis.axvline(1, ls=":", lw=1.2, color=G.INK_2)
        axis.set_xlabel("infections per case if spread evenly, $R$")
    for name, shift in (("King", (-12, 0)), ("Snohomish", (-9, 6)), ("Clark", (8, 4))):
        here = next(row for row in rows if row["county"] == name)
        left.annotate(name, (here["r"], here["real_mean"]), xytext=shift, textcoords="offset points",
                      fontsize=8, color=G.INK, ha="right" if shift[0] < 0 else "left")
    grid = np.linspace(0.5, 0.985, 100)
    left.plot(grid, 1 / (1 - grid), color=G.CHARCOAL, lw=1.0, label="$1/(1 - R)$")
    left.set_yscale("log")
    left.set_ylim(1, 3_000)
    left.set_ylabel("mean number of cases")
    left.legend(frameon=False, fontsize=8, loc="lower right")
    _label(left, "a", "One case in each county")
    right.set_ylim(0, 1)
    right.set_ylabel("chance of 20 cases or more")
    _label(right, "b", "How often an outbreak follows")
    _save(fig, "measles_counties.svg", out)


def measles_clark(plt, record, out):
    clark = record["clark"]
    fig, (left, right) = _figure(plt)
    # Two bins of the record make one, so that every bin holds a whole number.
    edges = np.asarray(clark["edges"])[::2]
    counts = np.asarray(clark["sizes"]).reshape(-1, 2).sum(axis=1)
    left.stairs(counts, edges, fill=True, color=G.ORANGE, alpha=0.6)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("cases")
    left.set_ylabel(f"of {clark['copies']:,} outbreaks")
    _label(left, "a", "One case in Clark County")
    doses = [row for row in record["doses"]["rows"] if row["within"] == 0.5]
    for colour, marker, how, label in ((G.BLUE, "s", "random", "any exempt pupils"),
                                       (G.ORANGE, "o", "lowest", "schools with most exempt first")):
        mine = [row for row in doses if row["how"] == how]
        right.errorbar([row["doses"] for row in mine], [row["mean"] for row in mine],
                       yerr=[2 * row["mean_se"] for row in mine], fmt=marker + "-", ms=5,
                       capsize=3, color=colour, label=label)
    right.set_xlabel("exempt pupils vaccinated in Clark County")
    right.set_ylabel("mean number of cases")
    right.set_ylim(bottom=0)
    right.legend(frameon=False, fontsize=8)
    _label(right, "b", "Whom the same vaccinations reach")
    _save(fig, "measles_clark.svg", out)


# -- Long ties ----------------------------------------------------------------------


def ties_constant(record):
    """The constant in ``q * time = slope * log(n) + constant``, from the large
    towns of the simulation, weighted by their standard errors."""
    rows = [row for row in record["scaling"]["rows"]
            if row["single"] == "any" and 10_000 <= row["n"] <= 1_000_000]
    gap = [row["q"] * row["time"] - record["theory"]["slope"] * np.log(row["n"]) for row in rows]
    return float(np.average(gap, weights=[1 / (row["q"] * row["time_se"]) ** 2 for row in rows]))


def ties_curves(plt, record, out):
    fig, (left, right) = _figure(plt)
    example = record["example"]
    for colour, curve in zip((G.CHARCOAL, G.ORANGE, G.BLUE), example["curves"]):
        label = "short ties" if curve["network"] == "short" else f"long ties, $q$ = {curve['q']:g}"
        left.plot(np.asarray(curve["when"]) / 1_000, curve["share"], color=colour, label=label)
    left.set_xlabel("steps (thousands)")
    left.set_ylabel("share who adopted")
    left.legend(frameon=False, fontsize=8, loc="lower right")
    _label(left, "a", f"Towns of {example['n']:,} people")
    rows = [row for row in record["scaling"]["rows"] if row["single"] == "any"]
    n = np.array([row["n"] for row in rows], dtype=float)
    scaled = np.array([row["q"] * row["time"] for row in rows])
    slope = record["theory"]["slope"]
    right.plot(n, slope * np.log(n) + ties_constant(record), color=G.CHARCOAL,
               label=f"slope {slope:.2f} from theory")
    right.plot(n, scaled, "o", color=G.ORANGE, label="simulation")
    right.set_xscale("log")
    right.set_xlabel("people $n$")
    right.set_ylabel(r"$q\ \times$ steps until all adopted")
    right.legend(frameon=False, fontsize=8)
    _label(right, "b", "Long ties: time grows like $\\log n$")
    _save(fig, "ties_curves.svg", out)


def ties_crossing(plt, record, out):
    fig, (left, right) = _figure(plt)
    rows = record["crossing"]["rows"]
    n = np.geomspace(300, 100_000, 50)
    large = n >= 1_000
    law = 2 * (record["theory"]["slope"] * np.log(n) + ties_constant(record)) / n
    left.plot(n[large], law[large], color=G.CHARCOAL, lw=1.2,
              label=rf"$(1.94\,\log n - {-2 * ties_constant(record):.1f})/n$")
    right.plot(n, 1.23 / np.sqrt(n), color=G.CHARCOAL, lw=1.2, label=r"$1.23/\sqrt{n}$")
    for axis, single, colour, height in ((left, "any", G.ORANGE, 0.62), (right, "ring", G.BLUE, 0.7)):
        mine = [row for row in rows if row["single"] == single]
        axis.plot([row["n"] for row in mine], [row["q_star"] for row in mine], "o", color=colour,
                  label="simulation: equally fast")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylim(5e-5, 0.3)
        axis.set_xlabel("people $n$")
        axis.set_ylabel("$q$")
        axis.text(0.95, height, "long ties faster", transform=axis.transAxes, fontsize=8,
                  color=G.INK_2, ha="right")
        axis.text(0.05, 0.08, "short ties faster", transform=axis.transAxes, fontsize=8,
                  color=G.INK_2)
        axis.legend(frameon=False, fontsize=8, loc="upper right")
    _label(left, "a", "Any single contact can persuade")
    _label(right, "b", "Only a neighbour can persuade alone")
    _save(fig, "ties_crossing.svg", out)


# -- School flu ---------------------------------------------------------------------

EXPLAINED = (("none", "all alike"), ("houses", "separate houses"), ("immune", "some immune"),
             ("varied", "varied"), ("silent", "some not ill"))


def flu_school(plt, record, out):
    fig, (left, right) = _figure(plt)
    days, fits = np.arange(14), record["explanations"]["fits"]["silent"][0]["schools"]
    for axis, name, title in ((left, "in_bed", "In bed"), (right, "convalescent", "Convalescent")):
        low, middle, high = fits[name]
        axis.fill_between(days, low, high, color=G.BLUE, alpha=0.25, lw=0)
        axis.plot(days, middle, color=G.BLUE, label="school model, some not ill")
        axis.plot(days, record["data"][name], "o", color=G.CHARCOAL, ms=4, label="school of 1978")
        axis.set_xticks([0, 4, 8, 12], ["22 Jan", "26 Jan", "30 Jan", "3 Feb"])
        axis.set_ylabel("boys")
        _label(axis, "a" if axis is left else "b", title)
    left.plot(days, record["textbook"]["in_bed"], color=G.ORANGE, label="textbook model")
    left.legend(frameon=False, fontsize=8, loc="upper right")
    left.set_ylim(0, 560)
    right.set_ylim(0, None)
    _save(fig, "flu_school.svg", out)


def flu_explanations(plt, record, out):
    fig, (left, right) = _figure(plt)
    fits, height = record["explanations"]["fits"], np.arange(len(EXPLAINED))[::-1]
    for y, (name, _) in zip(height, EXPLAINED):
        near = [run["near"] for run in fits[name]]
        left.plot(near, [y] * len(near), "o", color=G.BLUE, ms=5, alpha=0.6, mew=0)
    left.set_xscale("log")
    left.set_xlim(2e-5, 2e-3)
    left.set_ylim(-0.5, 4.5)
    left.set_yticks(height, [label for _, label in EXPLAINED])
    left.grid(False, axis="y")
    left.set_xlabel(f"share of schools within {record['explanations']['limit']:.0f} boys of the data")
    _label(left, "a", "How often each explanation fits")
    right.axvspan(1.5, 2.7, color=G.CHARCOAL, alpha=0.12, lw=0)
    for name, label, colour in (("none", "all alike", G.ORANGE), ("silent", "some not ill", G.BLUE)):
        points = fits[name][0]["points"]
        right.plot(points["generation"], points["R"], "o", color=colour, ms=2.5, alpha=0.5, mew=0, label=label)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    right.set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    right.set_ylim(1.2, 75)
    right.minorticks_off()
    right.text(2.02, 1.3, "volunteers", fontsize=8, color=G.INK_2, ha="center")
    right.set_xlabel("days from one infection to the next")
    right.set_ylabel("infections per case, $R$")
    right.legend(frameon=False, fontsize=8, loc="upper left")
    _label(right, "b", "Parameters of schools that fit")
    _save(fig, "flu_explanations.svg", out)


# -- Cooperation --------------------------------------------------------------------


def coop_pictures(plt, record, out):
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    colours = ListedColormap([G.CHARCOAL, G.AQUA, G.ORANGE, "#f4efe4"])  # now + 2 * before
    titles = ("One defector, all at once", "Random start, all at once", "Random start, half at once")
    for axis, letter, title, shot in zip(axes, "abc", titles, record["pictures"]["shots"]):
        cells = np.array(list(shot["cells"]), dtype=int).reshape(shot["size"], -1)
        axis.imshow(cells, cmap=colours, vmin=0, vmax=3, interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel(f"round {shot['rounds']}")
        axis.set_title(f"{letter}  {title}", loc="left", fontsize=8.5, color=G.INK, pad=6)
    _save(fig, "coop_pictures.svg", out)


def coop_clock(plt, record, out):
    fig, (left, right) = _figure(plt)
    runs = record["temptations"]
    edges = [1.0, *runs["ratios"]]
    labels = {1.0: "all at once", 0.5: "half at once", 0.1: "1 in 10 at once", 0.01: "1 in 100 at once"}
    for colour, row in zip((G.CHARCOAL, G.BLUE, G.AQUA, G.ORANGE), runs["rows"]):
        left.stairs(row["share"], edges, baseline=None, color=colour, lw=1.4, label=labels[row["at_once"]])
    left.set_xlabel("temptation to defect, $T$")
    left.set_ylabel("share of cooperators")
    left.set_ylim(0, 1.02)
    left.legend(frameon=False, fontsize=8, loc="lower left")
    _label(left, "a", "With and without the clock")
    clock = record["clock"]
    sizes = sorted({row["size"] for row in clock["rows"]})
    for colour, marker, width, size in zip((G.BLUE, G.ORANGE), ("o-", "x"), (6, 4), sizes):
        rows = [row for row in clock["rows"] if row["size"] == size]
        right.plot([row["at_once"] for row in rows], [row["share"] for row in rows], marker, ms=width,
                   color=colour, lw=1, label=f"{size:,} × {size:,} people")
    right.set_xlabel("share of people who act at once")
    right.set_ylabel("share of cooperators")
    right.set_ylim(bottom=-0.01)
    right.legend(frameon=False, fontsize=8, loc="upper left")
    _label(right, "b", f"$T$ = {clock['temptation']}")
    _save(fig, "coop_clock.svg", out)


def coop_networks(plt, record, out):
    fig, (left, right) = _figure(plt)
    rows = record["spread"]["rows"]
    for name, colour in (("grid", G.BLUE), ("karate club", G.ORANGE), ("star", G.CHARCOAL)):
        for row in rows:
            if row["network"] == name and row["strength"] == 0.025:
                b = [point["b"] for point in row["scan"]]
                left.plot(b, [point["theory"] for point in row["scan"]], color=colour, lw=1.2)
                left.errorbar(b, [point["relative"] for point in row["scan"]],
                              [2 * point["se"] for point in row["scan"]], fmt="o", ms=4, color=colour, label=name)
    left.axhline(1, color=G.INK_2, lw=0.8, ls="--")
    left.set_xlabel("benefit over cost")
    left.set_ylabel("takeovers, chance = 1")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    _label(left, "a", "One cooperator among defectors")
    for strength, colour, marker in ((0.025, G.BLUE, "o"), (0.2, G.ORANGE, "s")):
        mine = [row for row in rows if row["strength"] == strength and row["critical"]]
        right.errorbar([row["critical"] for row in mine], [row["measured"] for row in mine],
                       [2 * row["measured_se"] for row in mine], fmt=marker, ms=4, color=colour,
                       label=f"influence {strength:g}")
    places = {"ring": (-5, 6, "right"), "two stars": (8, -6, "left"), "families": (-7, 4, "right"),
              "grid": (8, -5, "left"), "karate club": (8, -8, "left")}
    for row in rows:
        if row["strength"] == 0.025 and row["critical"]:
            x, y, side = places[row["network"]]
            right.annotate(row["network"], (row["critical"], row["measured"]), xytext=(x, y), ha=side,
                           textcoords="offset points", fontsize=7.5, color=G.INK_2)
        right.set_xlim(1, 9.9)
    right.set_ylim(1, 9.9)
    right.plot([1.2, 9.7], [1.2, 9.7], color=G.CHARCOAL, lw=1)
    right.set_xlabel("critical benefit, theory")
    right.set_ylabel("critical benefit, simulation")
    right.legend(frameon=False, fontsize=8, loc="upper left")
    _label(right, "b", "Critical benefit")
    _save(fig, "coop_networks.svg", out)


# -- Opinion groups -----------------------------------------------------------------


def opinion_ladder(plt, record, out):
    fig, (left, right) = _figure(plt, height=3.1)
    paths = record["paths"]
    times = [shot["time"] for shot in paths["shots"]]
    share = np.array([shot["share"] for shot in paths["shots"]]) * len(paths["shots"][0]["share"])
    even = np.linspace(times[0], times[-1], 121)
    image = np.array([np.interp(even, times, np.log10(column + 1e-4)) for column in share.T])
    shown = left.imshow(image, aspect="auto", origin="lower", extent=(times[0], times[-1], 0, 1),
                        cmap="cividis", vmin=-4, vmax=1.5, interpolation="nearest")
    bar = fig.colorbar(shown, ax=left, pad=0.02, ticks=[-4, -2, 0])
    bar.ax.set_yticklabels(["0.0001", "0.01", "1"], fontsize=7.5)
    bar.set_label("people, even spread = 1", fontsize=8)
    left.grid(False)
    left.set_xlabel("meetings per person")
    left.set_ylabel("opinion")
    _label(left, "a", f"Tolerance {paths['tolerance']}")
    for row in record["ladder"]["rows"]:
        for middle, part, _ in row["endless"]:
            right.plot(row["tolerance"], middle, "_", color=G.CHARCOAL, ms=6, mew=1)
        for middle, part, _ in row["groups"]:
            large = part > 0.05
            right.plot(row["tolerance"], middle, "o", ms=4.5 if large else 2.2,
                       color=G.BLUE if large else G.ORANGE, mew=0)
    for label, colour, size in (("large group", G.BLUE, 4.5), ("tiny group", G.ORANGE, 2.2)):
        right.plot([], [], "o", color=colour, ms=size, mew=0, label=label)
    right.plot([], [], "_", color=G.CHARCOAL, ms=6, label="endless population")
    right.legend(frameon=False, fontsize=7.5, loc="lower center", ncols=3, columnspacing=0.6,
                 handlelength=1.2, handletextpad=0.2, bbox_to_anchor=(0.5, -0.03))
    right.set_ylim(-0.12, 1.03)
    right.set_xlabel("tolerance")
    right.set_ylabel("opinion")
    _label(right, "b", f"Groups among {record['ladder']['n']:,} people")
    _save(fig, "opinion_ladder.svg", out)


def opinion_crowd(plt, record, out):
    fig, (left, right) = _figure(plt)
    for tolerance, colour in ((0.4, G.BLUE), (0.25, G.ORANGE)):
        rows = [row for row in record["crowd"]["rows"] if row["tolerance"] == tolerance]
        if not rows:
            continue
        n = np.geomspace(rows[0]["n"], rows[-1]["n"], 200)
        left.plot(n, 1 - np.exp(-2 * n * rows[0]["tiny"]), color=colour, lw=1.2)
        left.plot([row["n"] for row in rows], [row["seen"] for row in rows], "o", color=colour, ms=4,
                  label=f"tolerance {tolerance}")
    left.set_xscale("log")
    left.set_xlabel("people in the simulation")
    left.set_ylabel("share with a tiny group")
    left.legend(frameon=False, fontsize=8, loc="lower right")
    _label(left, "a", "Where tiny groups appear")
    restless = record["restless"]
    right.axvline(restless["critical"], color=G.CHARCOAL, lw=1.2, label="theory")
    right.plot([row["rate"] for row in restless["rows"]], [row["order"] for row in restless["rows"]], "o-",
               color=G.BLUE, ms=4, lw=1, label="simulation")
    right.set_xlabel("rate of random changes / tolerance")
    right.set_ylabel("strength of the groups")
    right.legend(frameon=False, fontsize=8, loc="lower left")
    _label(right, "b", "Random changes dissolve groups")
    _save(fig, "opinion_crowd.svg", out)


# -- Flocking -----------------------------------------------------------------------


def _flock_map(axis, shot, size):
    """Where the birds are, in squares of 2 by 2, with an arrow for their mean heading."""
    density = np.array(shot["birds"]).reshape(size // 2, size // 2) / 4
    shown = axis.imshow(density, origin="lower", extent=(0, size, 0, size), cmap="cividis", vmin=0, vmax=8,
                        interpolation="nearest")
    if shot["order"] > 0.2:
        corners = [(x, y) for x in (0.16, 0.84) for y in (0.84, 0.16)]
        k = len(density) // 3
        empty = min(corners, key=lambda at: density[-k if at[1] > 0.5 else 0:None if at[1] > 0.5 else k,
                                                    -k if at[0] > 0.5 else 0:None if at[0] > 0.5 else k].mean())
        middle, way = size * np.array(empty), size * 0.1 * np.array([np.cos(shot["heading"]), np.sin(shot["heading"])])
        axis.annotate("", middle + way, middle - way, arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.8})
    axis.set_xticks([])
    axis.set_yticks([])
    return shown


def flock_order(plt, record, out):
    fig, (left, right) = _figure(plt)
    rows = [row for row in record["sizes"]["rows"] if not row["aligned"]]
    for colour, row in zip((G.YELLOW, G.AQUA, G.BLUE, G.ORANGE, G.CHARCOAL), rows):
        left.plot([flock["noise"] for flock in row["flocks"]], [flock["order"] for flock in row["flocks"]],
                  "o-", ms=3, lw=1.1, color=colour, label=f"{row['birds']:,} birds")
    left.set_xlabel("size of the errors in steering")
    left.set_ylabel("order")
    left.legend(frameon=False, fontsize=7.5)
    _label(left, "a", "Flocks")
    for row in record["mixed"]["rows"]:
        colour = G.BLUE if row["error"] == "steering" else G.ORANGE
        right.plot([flock["noise"] for flock in row["flocks"]], [flock["order"] for flock in row["flocks"]],
                   "o" if row["aligned"] else "x", ms=6 if row["aligned"] else 3.5, mfc="none", color=colour)
        right.axvline(row["begins"], color=colour, lw=1, ls="--")
    right.plot([], [], "x", ms=3.5, color=G.INK_2, label="from disorder")
    right.plot([], [], "o", ms=6, mfc="none", color=G.INK_2, label="from order")
    right.text(0.465, 0.8, "errors in\nperception", color=G.ORANGE, fontsize=8, va="top")
    right.text(0.678, 0.3, "errors in\nsteering", color=G.BLUE, fontsize=8, va="top")
    right.set_xlabel("size of the errors")
    right.set_ylabel("order")
    right.set_xlim(0.46, 0.765)
    right.legend(frameon=False, fontsize=7.5, loc="lower left", handletextpad=0.1)
    _label(right, "b", "Birds with new places in every step")
    _save(fig, "flock_order.svg", out)


def flock_band(plt, record, out):
    bands = record["bands"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), width_ratios=(1.75, 1, 1), layout="constrained")
    steps = np.arange(bands["skip"], bands["steps"], 500) + 500
    k = bands["shown"]
    axes[0].plot(steps / 1000, bands["crowded"][k], color=G.ORANGE, lw=1, label="birds in the most crowded quarter")
    axes[0].plot(steps / 1000, bands["order"][k], color=G.CHARCOAL, lw=1, label="order")
    shots = sorted(bands["shots"], key=lambda shot: shot["step"])
    for letter, shot in zip("bc", shots):
        axes[0].axvline(shot["step"] / 1000, color=G.INK_2, lw=0.8, ls="--")
        axes[0].text(shot["step"] / 1000, 0.01, f" {letter}", color=G.INK_2, fontsize=8)
    axes[0].set_ylim(0, 0.75)
    axes[0].set_xlabel("thousands of steps")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    _label(axes[0], "a", f"{bands['birds']:,} birds, error {bands['noise']:g}")
    for axis, letter, shot in zip(axes[1:], "bc", shots):
        shown = _flock_map(axis, shot, bands["size"])
        _label(axis, letter, f"Order {shot['order']:.2f}")
    bar = fig.colorbar(shown, ax=axes[1:], fraction=0.045, extend="max")
    bar.set_label("birds per unit of area", fontsize=8)
    path = out / "flock_band.svg"
    fig.savefig(path, format="svg", metadata={"Date": None}, bbox_inches="tight")
    print(f"wrote {path}")


def _script(name):
    """A case-study script, for the data it holds."""
    path = HERE.parents[1] / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"figures_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# -- Pictures for the overview page -------------------------------------------------


def picture(plt, name, record, out):
    """A small picture of one study, without numbers on its axes."""
    fig, axis = plt.subplots(figsize=(2.9, 2.2))
    axis.set_xticks([])
    axis.set_yticks([])
    if name == "wealth_tails":
        for colour, snap in zip(SERIES, record["tail"]["snapshots"].values()):
            above = np.asarray(snap["above"])
            axis.loglog(np.asarray(snap["levels"])[above > 0], above[above > 0], color=colour)
        axis.set_xlabel("wealth")
        axis.set_ylabel("share of agents with more")
    elif name == "epidemic_size":
        row = next(r for r in record["odds"]["rows"] if r["r0"] == 2.0)
        sizes = np.asarray(row["sizes"]) / record["odds"]["town_size"]
        axis.hist(sizes, bins=np.linspace(0, 1, 31), color=G.BLUE, alpha=0.7, log=True)
        axis.set_xlabel("share of the town infected")
        axis.set_ylabel("towns")
    elif name == "lynx_cycles":
        years = np.arange(1821, 1935)
        axis.plot(years, _script(name).LYNX, color=G.CHARCOAL, lw=1.4)
        axis.set_yscale("log")
        axis.set_xlabel("1821 to 1934")
        axis.set_ylabel("lynx trapped")
    elif name == "market_moods":
        axis.plot(record["real"]["monthly"], color=G.CHARCOAL, lw=0.6)
        axis.set_xlabel("1926 to 2026")
        axis.set_ylabel("size of daily moves")
    elif name == "measles_schools":
        rows = record["counties"]["rows"]
        for key, colour in (("even_mean", G.BLUE), ("real_mean", G.ORANGE)):
            axis.scatter([row["r"] for row in rows], [row[key] for row in rows], lw=0, alpha=0.7,
                         s=[12 + row["pupils"] / 2_500 for row in rows], color=colour)
        axis.set_yscale("log")
        axis.set_xlabel("infections per case")
        axis.set_ylabel("cases in all")
    elif name == "long_ties":
        for colour, curve in zip((G.CHARCOAL, G.ORANGE, G.BLUE), record["example"]["curves"]):
            axis.plot(curve["when"], curve["share"], color=colour)
        axis.set_xlabel("time")
        axis.set_ylabel("share who adopted")
    elif name == "school_flu":
        axis.plot(record["textbook"]["in_bed"], color=G.ORANGE)
        for key, colour in (("in_bed", G.CHARCOAL), ("convalescent", G.BLUE)):
            axis.plot(record["data"][key], "o", color=colour, ms=3.5)
        axis.set_xlabel("two weeks in 1978")
        axis.set_ylabel("boys")
    elif name == "cooperation":
        from matplotlib.colors import ListedColormap

        shot = record["pictures"]["shots"][0]
        axis.imshow(np.array(list(shot["cells"]), dtype=int).reshape(shot["size"], -1), vmin=0, vmax=3,
                    cmap=ListedColormap([G.CHARCOAL, G.AQUA, G.ORANGE, "#f4efe4"]), interpolation="nearest")
        axis.set_xlabel("people on a grid")
    elif name == "opinion_groups":
        share = np.array([shot["share"] for shot in record["paths"]["shots"]]) * 200
        axis.imshow(np.log10(share.T + 1e-4), aspect="auto", cmap="cividis", vmin=-4, vmax=1.5)
        axis.set_xlabel("time")
        axis.set_ylabel("opinion")
    elif name == "flocking":
        _flock_map(axis, record["bands"]["shots"][-1], record["bands"]["size"])
        axis.set_xlabel(f"{record['bands']['birds']:,} birds")
    axis.minorticks_off()
    axis.tick_params(labelbottom=False, labelleft=False, length=0)
    _save(fig, f"picture_{name}.svg", out)


FIGURES = (
    ("wealth_tails", wealth_laws), ("wealth_tails", wealth_tail),
    ("wealth_tails", wealth_settling), ("epidemic_size", epidemic_odds),
    ("epidemic_size", epidemic_towns), ("epidemic_size", epidemic_activity),
    ("lynx_cycles", lynx_patch), ("lynx_cycles", lynx_sizes), ("lynx_cycles", lynx_record),
    ("market_moods", market_century), ("market_moods", market_facts),
    ("market_moods", market_sizes), ("measles_schools", measles_counties),
    ("measles_schools", measles_clark), ("long_ties", ties_curves), ("long_ties", ties_crossing),
    ("school_flu", flu_school), ("school_flu", flu_explanations), ("cooperation", coop_pictures),
    ("cooperation", coop_clock), ("cooperation", coop_networks), ("opinion_groups", opinion_ladder),
    ("opinion_groups", opinion_crowd), ("flocking", flock_order), ("flocking", flock_band),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=IMAGES)
    parser.add_argument("--only", help="draw the figures of this study only")
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(G.STYLE)
    plt.rcParams["svg.hashsalt"] = "ambr-case-studies"
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES:
        if args.only not in (None, name):
            continue
        draw(plt, json.loads((args.data / f"{name}.json").read_text()), args.out)
        plt.close("all")
    for name in dict(FIGURES):
        if args.only in (None, name):
            picture(plt, name, json.loads((args.data / f"{name}.json").read_text()), args.out)
            plt.close("all")


if __name__ == "__main__":
    main()
