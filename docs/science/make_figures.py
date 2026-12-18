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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=IMAGES)
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(G.STYLE)
    plt.rcParams["svg.hashsalt"] = "ambr-case-studies"
    args.out.mkdir(parents=True, exist_ok=True)
    wealth = json.loads((args.data / "wealth_tails.json").read_text())
    epidemic = json.loads((args.data / "epidemic_size.json").read_text())
    for draw, record in ((wealth_laws, wealth), (wealth_tail, wealth), (wealth_settling, wealth),
                         (epidemic_odds, epidemic), (epidemic_towns, epidemic),
                         (epidemic_activity, epidemic)):
        draw(plt, record, args.out)
        plt.close("all")


if __name__ == "__main__":
    main()
