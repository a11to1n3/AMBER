"""The case studies under docs/science: their models, records and pages.

The models are run at small scale against the theory they are checked
against on the pages. The pages quote the records in
``docs/science/data``; these tests recompute each quoted number from the
record. The notebooks carry copies of the model code of the scripts, which
must stay the same.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SCIENCE = ROOT / "docs/science"
QUIET = {"show_progress": False}


def _module(name):
    spec = importlib.util.spec_from_file_location(f"case_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wealth = _module("wealth_tails")
epidemic = _module("epidemic_size")
WEALTH = json.loads((SCIENCE / "data/wealth_tails.json").read_text())
EPIDEMIC = json.loads((SCIENCE / "data/epidemic_size.json").read_text())
CPU = json.loads((SCIENCE / "data/cpu_times.json").read_text(encoding="utf-8"))


def _page(name: str) -> str:
    return " ".join((SCIENCE / f"{name}.rst").read_text(encoding="utf-8").split())


# -- The models ------------------------------------------------------------------


def test_agents_trade_only_within_their_own_economy():
    model = wealth.WealthExchange({"n": 200, "economies": 5, "saving": "random", "steps": 30,
                                   "records": 0, "seed": 1, **QUIET})
    agents = model.run().agents.sort("id")
    totals = np.bincount(agents["economy"].to_numpy(), weights=agents["wealth"].to_numpy())
    assert np.allclose(totals, 200.0)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8])
def test_equal_saving_gives_the_gini_of_the_gamma_law(lam):
    model = wealth.WealthExchange({"n": 40_000, "saving": "fixed" if lam else "none",
                                   "lam": lam, "steps": 200, "records": 0, "seed": 2, **QUIET})
    simulated = wealth.gini(model.run().agents["wealth"].to_numpy())[0]
    assert abs(simulated - wealth.gamma_gini(wealth.gamma_shape(lam))) < 0.015


def test_the_mean_field_tracks_the_simulated_economy():
    steps = 64
    model = wealth.WealthExchange({"n": 50_000, "saving": "random", "steps": steps,
                                   "records": 7, "seed": 3, **QUIET})
    result = model.run()
    log = result.model.drop_nulls("c")
    x = 1 - result.agents.sort("id")["saving"].to_numpy()
    theory = wealth.mean_field(x, steps, marks=log["t"].to_list())
    simulated = dict(zip(log["t"].to_list(), log["c"].to_list()))
    assert set(simulated) == set(theory) == {1, 2, 4, 8, 16, 32, 64}
    assert max(abs(simulated[t] - theory[t]["c"]) for t in theory) < 0.005


def test_the_quadrature_of_the_endless_economy_matches_a_fine_grid():
    x, weights = wealth.continuum()
    assert abs(weights.sum() - 1) < 1e-12
    grid = (np.arange(1_000_000) + 0.5) / 1_000_000
    marks = [10, 200]
    endless = wealth.mean_field(x, 200, weights, marks)
    fine = wealth.mean_field(grid, 200, marks=marks)
    for t in marks:
        assert abs(endless[t]["c"] - fine[t]["c"]) < 1e-3
        assert abs(endless[t]["top1"] - fine[t]["top1"]) < 2e-3


def test_one_case_starts_a_large_outbreak_with_probability_z():
    towns, size = 2_000, 500
    model = epidemic.EpidemicTowns({"towns": towns, "town_size": size, "r0": 2.0,
                                    "steps": 200, "seed": 5, **QUIET})
    sizes = epidemic.final_sizes(model.run(), towns)
    z = epidemic.final_size(2.0)
    large = sizes > z * size / 2
    assert abs(large.mean() - z) < 0.04
    assert abs(sizes[large].mean() / size - z) < 0.02
    assert abs((sizes == 1).mean() - epidemic.borel(1, 2.0)) < 0.03


def test_variation_in_activity_lowers_final_size_and_herd_immunity_as_predicted():
    size = 200_000
    model = epidemic.EpidemicTowns({"towns": 1, "town_size": size, "r0": 2.0, "shape": 1.0,
                                    "seeds": 20, "steps": 200, "seed": 6, **QUIET})
    result = model.run()
    log = result.model.drop_nulls("r_next")
    herd = epidemic.herd_crossing(log["touched"].to_numpy(), log["r_next"].to_numpy())
    assert abs(epidemic.final_sizes(result, 1)[0] / size - epidemic.final_size(2.0, 1.0)) < 0.01
    assert abs(herd - epidemic.herd_immunity(2.0, 1.0)) < 0.01


def test_the_theory_functions():
    assert wealth.gamma_gini(1.0) == pytest.approx(0.5)
    assert wealth.gamma_shape(0.5) == pytest.approx(4.0)
    z = epidemic.final_size(2.0)
    assert z == pytest.approx(1 - math.exp(-2 * z), abs=1e-12)
    assert z == pytest.approx(0.796812, abs=1e-6)
    assert epidemic.final_size(0.9) == 0.0
    # Small outbreaks happen with probability 1 - z in all.
    assert sum(epidemic.borel(n, 2.0) for n in range(1, 400)) == pytest.approx(1 - z, abs=1e-6)
    assert epidemic.final_size_sd(2.0) == pytest.approx(0.6778, abs=1e-4)
    # A gamma law of large shape is a population of equal people.
    assert epidemic.final_size(2.0, 1e6) == pytest.approx(z, abs=1e-4)
    assert epidemic.herd_immunity(2.0, 1e6) == pytest.approx(0.5, abs=1e-4)
    assert epidemic.herd_immunity(2.0, 1.0) == pytest.approx(1 - 2 ** (-1 / 3))
    # Along the outbreak R = r0 S^(1 + 2/k), so a herd_crossing between two
    # points of that curve is exact.
    s = np.array([0.9, 0.6])
    touched, r_next = 1 - s, 2.0 * s ** 3
    assert epidemic.herd_crossing(touched, r_next) == pytest.approx(1 - 2 ** (-1 / 3))


# -- The notebooks carry the scripts' code ---------------------------------------


def _definitions(source: str) -> dict:
    tree = ast.parse(source)
    lines = source.splitlines()
    return {node.name: "\n".join(lines[node.lineno - 1:node.end_lineno])
            for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


@pytest.mark.parametrize("name", ["wealth_tails", "epidemic_size"])
def test_the_notebook_defines_what_the_script_defines(name):
    script = _definitions((EXAMPLES / f"{name}.py").read_text(encoding="utf-8"))
    notebook = json.loads((EXAMPLES / f"{name}.ipynb").read_text(encoding="utf-8"))
    cells = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and not "".join(cell["source"]).lstrip().startswith("%"):
            cells.update(_definitions("".join(cell["source"])))
    assert cells, name
    for definition, source in cells.items():
        assert source == script[definition], f"{name}.ipynb: {definition} differs from the script"


# -- The records and the pages ---------------------------------------------------


def test_the_records_are_full_runs_on_the_gpu():
    for record in (WEALTH, EPIDEMIC):
        assert record["small"] is False
        assert record["device"] == "gpu" and record["gpu"] == "NVIDIA GeForce RTX 3090"
        assert record["ambr"] == "0.9.2"


@pytest.mark.parametrize("name", ["wealth_tails", "epidemic_size"])
def test_every_figure_of_a_page_exists(name):
    figures = re.findall(r"\.\. figure:: (images/\S+)", _page(name))
    assert len(figures) == 3
    for figure in figures:
        assert (SCIENCE / figure).is_file(), figure


def _wealth_run(n):
    return next(run for run in WEALTH["settling"]["runs"] if run["n"] == n)


def _at(run, key, t):
    return run[key][run["t"].index(t)]


def test_the_wealth_page_quotes_its_record():
    page = _page("wealth_tails")
    laws = WEALTH["laws"]
    rates = laws["rates"]
    assert (laws["n"], laws["steps"]) == (1_000_000, 2_000)
    assert max(abs(r["gini"] - r["gini_theory"]) for r in rates) < 0.001
    assert "within 0.001 of the gamma law at every saving rate" in page
    assert f"from {rates[0]['gini']:.4f} at :math:`\\lambda = 0` to {rates[-1]['gini']:.4f}" in page
    assert (rates[0]["lam"], rates[-1]["lam"]) == (0.0, 0.9)

    tail = WEALTH["tail"]
    assert tail["n"] == 10_000_000
    richest = {t: s["richest"] for t, s in tail["snapshots"].items()}
    assert (f"The richest agent holds {richest['1000']:.0f} after 1,000 rounds and "
            f"{richest['10000']:.0f} after 10,000 rounds") in page

    run = _wealth_run(1_000_000)
    shares = [f"{_at(run, 'top1', t):.0%}" for t in (100, 1_000, 100_000)]
    assert (f"rises from {shares[0]} after 100 rounds to {shares[1]} after 1,000 rounds "
            f"and {shares[2]} after 100,000 rounds") in page
    assert f"from {shares[0]} after 100 rounds of trade to {shares[2]} after 100,000 rounds" in page
    infinite = WEALTH["settling"]["infinite"]
    endless = dict(zip(infinite["t"], infinite["top1"]))
    assert set(run["t"]) <= set(endless)
    gaps = {t: share - endless[t] for t, share in zip(run["t"], run["top1"])}
    assert max(abs(gap) for gap in gaps.values()) < 0.011
    assert "endless economy by less than 0.011 throughout" in page
    largest = max(gaps, key=lambda t: abs(gaps[t]))
    assert largest <= 10 and f"the largest difference, {gaps[largest]:.3f}, comes in the first rounds" in page
    assert f":math:`c` falls from {_at(run, 'c', 100):.2f} to {run['c'][-1]:.3f}" in page
    assert f"the richest 1% own {endless[1_000_000]:.0%} after 1,000,000 rounds" in page
    c = dict(zip(infinite["t"], infinite["c"]))
    c_log_t = [c[t] * math.log(t) for t in (100, 10_000, 1_000_000)]
    assert c_log_t == sorted(c_log_t) and c_log_t[-1] < 1
    assert (f"with :math:`c \\ln t` at {c_log_t[0]:.2f} after 100 rounds and "
            f"{c_log_t[-1]:.2f} after 1,000,000") in page

    settled = [f"{_wealth_run(n)['settled_top1']:.1%}" for n in (1_000, 10_000, 100_000, 1_000_000)]
    assert (f"{settled[0]} for economies of 1,000 agents, averaged over the 1,000 economies of "
            f"the run, {settled[1]} for 10,000 agents, {settled[2]} for 100,000 and {settled[3]} "
            "for the single economy of 1,000,000") in page
    assert all(run["t"][-1] == 100_000 and run["n"] * run["economies"] == 1_000_000
               for run in WEALTH["settling"]["runs"])
    small, large = _wealth_run(1_000), _wealth_run(10_000)
    assert _wealth_run(1_000_000)["economies"] == 1 and small["economies"] == 1_000
    short = small["settled_top1"] - _at(small, "top1", 31_623)
    assert 0 < short < 0.003 and "within 0.003 of their level after 31,623 rounds" in page
    assert f"still {large['settled_top1'] - large['top1'][-1]:.3f} short of theirs after 100,000 rounds" in page

    spread = WEALTH["settling"]["spread"]
    assert [s["n"] for s in spread] == [1_000, 10_000, 100_000, 1_000_000]
    assert all(s["draws"] >= 100 for s in spread)
    means = [s["mean"] for s in spread]
    assert means == sorted(means)
    assert (f"averages {means[0]:.0%} for economies of 1,000 agents, {means[1]:.0%} for 10,000, "
            f"{means[2]:.0%} for 100,000 and {means[3]:.0%} for 1,000,000, with standard "
            f"deviations of {spread[0]['sd'] * 100:.0f}, {spread[1]['sd'] * 100:.0f}, "
            f"{spread[2]['sd'] * 100:.0f} and {spread[3]['sd'] * 100:.0f} percentage points") in page
    assert f"the {settled[3]} of the single economy of 1,000,000 above is one such draw" in page

    trades = 1_000_000 // 2 * 100_000
    assert trades == 5 * 10**10 and ":math:`5 \\times 10^{10}` trades for each of the four runs" in page

    assert f"the whole study took {WEALTH['seconds'] / 60:.0f} minutes" in page
    assert f"10,000 rounds took {tail['seconds']:.0f} seconds" in page
    cpu = CPU["wealth_tails"]
    hours = {row["name"]: row["hours"] for row in cpu["rounds"]}
    assert CPU["cpu"] == "Intel Core i9-11900KF" and CPU["threads"] == 1
    assert (f"On one thread of an {CPU['cpu']} CPU, timed rounds put the same study at about "
            f"{cpu['estimated_hours']:.0f} hours, {hours['tail']:.0f} of them") in page
    assert f"takes {cpu['small_seconds']:.0f} seconds on that CPU" in page


def test_the_epidemic_page_quotes_its_record():
    page = _page("epidemic_size")
    odds = EPIDEMIC["odds"]
    assert (odds["towns"], odds["town_size"]) == (2_000, 5_000)
    assert "2,000 towns of 5,000 people" in page
    assert [r["r0"] for r in odds["rows"]][::5] == [1.25, 3.0]
    assert max(abs(r["large"] - r["z"]) for r in odds["rows"]) < 0.009
    assert max(abs(r["large_mean"] - r["z"]) for r in odds["rows"]) < 0.004
    assert "within 0.009 of :math:`z`, and the mean size of a large outbreak within 0.004" in page

    towns = EPIDEMIC["towns"]
    assert f"which is {towns['sd_theory']:.3f} times :math:`\\sqrt{{N}}`" in page
    rows = {r["n"]: r for r in towns["rows"]}
    assert sorted(rows) == [100, 1_000, 10_000, 100_000, 1_000_000]
    assert all(r["n"] * r["towns"] in (10_000_000, 5 * 10_000_000, 20 * 10_000_000)
               for r in rows.values())
    # The standard error of a standard deviation from m large outbreaks.
    relative = {n: 1 / math.sqrt(2 * (r["large_towns"] - 1)) for n, r in rows.items()}
    above = {n: r["sd_over_root_n"] / towns["sd_theory"] - 1 for n, r in rows.items()}
    big = (1_000, 10_000, 100_000, 1_000_000)
    assert all(abs(above[n]) < 2 * relative[n] for n in big)
    spread = [rows[n]["large_towns"] - 1 for n in big]
    pooled = math.sqrt(sum(m * rows[n]["sd_over_root_n"] ** 2 for m, n in zip(spread, big))
                       / sum(spread))
    pooled_error = pooled / math.sqrt(2 * sum(spread))
    assert abs(pooled - towns["sd_theory"]) < pooled_error
    assert f"pooled over these sizes it is {pooled:.3f}, with a standard error of {pooled_error:.3f}" in page
    assert (f"100,000 and 1,000,000, {above[100_000]:.0%} and {above[1_000_000]:.0%} above 0.678, "
            f"rest on {rows[100_000]['large_towns']} and {rows[1_000_000]['large_towns']} large "
            f"outbreaks, so their standard errors are {relative[100_000]:.0%} and "
            f"{relative[1_000_000]:.0%}") in page
    assert (f"In towns of 100, with {rows[100]['large_towns']:,} large outbreaks and a standard "
            f"error of {relative[100]:.1%}, the value is {above[100]:.0%} above") in page
    assert f"{rows[100]['mean']:.3f} of the town for towns of 100," in page
    assert f"{rows[1_000]['mean']:.3f}" == f"{rows[10_000]['mean']:.3f}"
    assert f"{rows[1_000]['mean']:.3f} for towns of 1,000 and 10,000" in page
    assert all(f"{rows[n]['mean']:.3f}" == f"{towns['z']:.3f}" for n in (100_000, 1_000_000))
    assert f"and {towns['z']:.3f}, the value of :math:`z`, from towns of 100,000 on" in page

    ratio = [share / borel for share, borel in zip(rows[100]["small"], towns["borel"])]
    assert ratio == sorted(ratio) and rows[100]["towns"] == 100_000
    assert f"{ratio[0] - 1:.0%} above for one case in all and {ratio[-1]:.1f} times" in page
    # Outbreaks of 8 to 10 people in all that no town of 10,000 had.
    missing = [n for n, share in enumerate(rows[10_000]["small"], start=1) if share == 0]
    expected = rows[10_000]["towns"] * sum(towns["borel"][n - 1] for n in missing)
    assert missing == [8, 9, 10] and rows[10_000]["towns"] == 1_000
    assert f"which the Borel probabilities expect in {expected:.1f} of the 1,000 towns" in page
    sizes = np.asarray(next(r for r in odds["rows"] if r["r0"] == 2.0)["sizes"]) / odds["town_size"]
    assert (f"at most {sizes[sizes < 0.5].max() * odds['town_size']:.0f} people or infected between "
            f"{sizes[sizes > 0.5].min():.1%} and {sizes.max():.1%} of the town") in page

    activity = EPIDEMIC["activity"]
    assert activity["n"] == 10_000_000 and len(activity["rows"]) == 15
    assert max(abs(r["final"] - r["final_theory"]) for r in activity["rows"]) < 0.001
    assert max(abs(r["herd"] - r["herd_theory"]) for r in activity["rows"]) < 0.0004
    assert "final size is within 0.001 of the formula" in page
    assert "is within 0.0004 of the formula" in page
    varied = [r for r in activity["rows"] if r["shape"] > 0]
    assert len(varied) == 12 and "In the twelve runs with :math:`k > 0`" in page
    assert max(r["law_gap"] for r in varied) < 0.002
    assert "stays within 0.2% of :math:`R_0 S^{1 + 2/k}` in every generation" in page
    # With equal activity r_next is R0 * S to rounding, so the reading is exact.
    assert all(r["law_gap"] < 1e-9 and r["herd"] == pytest.approx(1 - 1 / r["r0"])
               for r in activity["rows"] if r["shape"] == 0)
    two = {r["shape"]: r for r in activity["rows"] if r["r0"] == 2.0}
    assert (f"the final size falls from {two[0.0]['final']:.3f} when everyone is alike to "
            f"{two[1.0]['final']:.3f} for :math:`k = 1` and {two[0.5]['final']:.3f} for "
            f":math:`k = 0.5`, and the herd immunity threshold from {two[0.0]['herd']:.3f} to "
            f"{two[1.0]['herd']:.3f} and {two[0.5]['herd']:.3f}") in page
    assert (f"from {two[0.0]['final']:.0%} to {two[1.0]['final']:.0%} and from "
            f"{two[0.0]['herd']:.0%} to {two[1.0]['herd']:.0%}") in page

    models = len(odds["rows"]) + 1 + 1 + 1 + 5 + 20 + len(activity["rows"])
    assert f"in {EPIDEMIC['seconds'] / 60:.0f} minutes for {models} models of 10,000,000 agents" in page
    cpu = CPU["epidemic_size"]
    assert f"{CPU['cpu']} CPU the same study takes {cpu['seconds'] / 60:.0f} minutes" in page
    assert f"takes {cpu['small_seconds']:.0f} seconds on that CPU" in page
