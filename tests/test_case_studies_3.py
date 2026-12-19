"""Case studies: school flu, cooperation, opinion groups and flocking.

Like ``test_case_studies.py``: small runs of the models against the theory of
their pages, and the numbers on the pages against the records in
``docs/science/data``.
"""

from __future__ import annotations

import importlib.util
import json
import math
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


def _record(name):
    return json.loads((SCIENCE / f"data/{name}.json").read_text(encoding="utf-8"))


def _page(name):
    return " ".join((SCIENCE / f"{name}.rst").read_text(encoding="utf-8").split())


def _says(page, *sentences):
    for sentence in sentences:
        assert sentence in page, sentence


flu = _module("school_flu")
cooperation = _module("cooperation")
opinions = _module("opinion_groups")
flocking = _module("flocking")


# -- School flu ------------------------------------------------------------------


def _schools(count, **changes):
    values = dict(R=8.0, latent=0.8, infectious=1.5, shape=5.0, in_bed=3.0, bed_shape=5.0,
                  convalescent=2.0, up_shape=5.0, start=5.0) | changes
    return {name: np.full(count, value) for name, value in values.items()}


def test_the_exact_final_sizes():
    sizes = flu.final_sizes(3, 1.0)
    # One of three boys is infectious. The next event is an infection with probability
    # (2/3) / (2/3 + 1) = 2/5, and later, with two infectious boys, (1/3) / (1/3 + 1) = 1/4.
    assert sizes[1] == pytest.approx(3 / 5)
    assert sizes[2] == pytest.approx(2 / 5 * (3 / 4) ** 2)
    assert sizes.sum() == pytest.approx(1)


def test_the_school_model_gives_the_exact_final_sizes():
    table = _schools(400, R=3.0, latent=0.3, infectious=1.0, shape=1.0, start=12.0)
    _, _, ill, infected = flu.run_schools(table, seed=1, days=25)
    exact, sizes = flu.final_sizes(flu.BOYS, 3.0), np.arange(flu.BOYS + 1)
    large = sizes > 150
    chance, mean = exact[large].sum(), (exact * sizes)[large].sum() / exact[large].sum()
    assert (infected > 150).mean() == pytest.approx(chance, abs=3 * math.sqrt(chance * (1 - chance) / 400))
    assert infected[infected > 150].mean() == pytest.approx(mean, abs=3)
    assert (ill <= infected).all()


def test_immune_and_silent_boys_give_the_same_curves():
    share = 0.33
    immune = flu.run_schools(_schools(150, R=8 / (1 - share), immune=share), seed=2)
    silent = flu.run_schools(_schools(150, R=8.0, silent=share), seed=3)
    # Compare them in the schools with a large outbreak, at the peak and in total.
    mine, other = (run[0][run[2] > 200] for run in (immune, silent))
    assert mine.max(axis=1).mean() == pytest.approx(other.max(axis=1).mean(), rel=0.03)
    ill = [run[2][run[2] > 200].mean() for run in (immune, silent)]
    assert ill[0] == pytest.approx(ill[1], rel=0.02) == pytest.approx(763 * (1 - share), rel=0.02)
    infected = [run[3][run[2] > 200].mean() for run in (immune, silent)]
    assert infected[0] == pytest.approx(ill[0], rel=0.01) and infected[1] > 755


def test_the_textbook_model_fits_the_curve_and_misses_the_number_of_ill_boys():
    fit = flu.textbook()
    assert fit["error"] < 17 and fit["ill"] > 740 and flu.ILL == 512
    assert len(flu.IN_BED) == len(flu.CONVALESCENT) == 14 and len(flu.HOUSES) == flu.BOYS == 763


def test_the_distance_is_zero_for_the_data_itself():
    data = [values[None] for values in (flu.IN_BED, flu.CONVALESCENT, np.array(flu.ILL))]
    assert flu.distance(*data)[0] == 0
    assert flu.distance(data[0] + 3, data[1] + 3, data[2] + 3)[0] == pytest.approx(3)


def test_the_weights_of_a_fit_measure_how_often_schools_come_close():
    fits = [flu.fit("silent", seed, "cpu", keep=100, batch=500, rounds=1) for seed in (1, 2, 3)]
    prior, limit = fits[0][0], min(log[-1]["limit"] for *_, log in fits)
    chance = np.mean([flu.closeness(weights, gaps, limit) for _, _, weights, gaps, _ in fits])
    points = prior.draw(np.random.default_rng(9), 1_000)
    near = (flu.distance(*flu.run_schools(prior.table(points), seed=9)) < limit).mean()
    assert near / 2 < chance < near * 2


# -- Cooperation -----------------------------------------------------------------


def _slow_round(cooperates, b):
    """Nowak and May's rule, person by person."""
    size = len(cooperates)

    def around(i, j):
        return [((i + di) % size, (j + dj) % size) for di in (-1, 0, 1) for dj in (-1, 0, 1)]

    score = np.array([[(1 if cooperates[i, j] else b) * sum(cooperates[place] for place in around(i, j))
                       for j in range(size)] for i in range(size)])
    after = cooperates.copy()
    for i in range(size):
        for j in range(size):
            best = max(score[place] for place in around(i, j))
            winners = {bool(cooperates[place]) for place in around(i, j) if score[place] == best}
            if len(winners) == 1:
                after[i, j] = winners.pop()
    return after


@pytest.mark.parametrize("b", [1.45, 1.9])
def test_the_grid_follows_the_rule_of_nowak_and_may(b):
    model = cooperation.Grid({"temptation": [b], "size": 12, "defectors": 0.3, "seed": 4, "steps": 3, **QUIET})
    start = []
    setup = model.setup
    model.setup = lambda: (setup(), start.append(model.agents.array("cooperates").copy()))
    model.cpu(mode="vectorized").run()
    expected = start[0].reshape(12, 12) > 0
    for _ in range(3):
        expected = _slow_round(expected, b)
    assert (model.agents.array("cooperates").reshape(12, 12) == expected).all()


def test_one_defector_makes_a_symmetric_pattern_only_if_all_act_at_once():
    def grid(at_once):
        model = cooperation.Grid({"temptation": [1.9], "size": 41, "defectors": 0.0, "at_once": at_once,
                                  "seed": 1, "steps": round(12 / at_once), **QUIET})
        model.cpu(mode="vectorized").run()
        return model.agents.array("cooperates").reshape(41, 41)

    pattern = grid(1.0)
    assert (pattern == pattern.T).all() and (pattern == pattern[::-1]).all() and 0 < pattern.mean() < 1
    assert (grid(0.5) != grid(0.5).T).any()


def test_cooperation_survives_the_clock_below_a_temptation_of_1_8():
    model = cooperation.Grid({"temptation": [1.7, 1.9], "size": 60, "at_once": 0.5, "seed": 2, "steps": 300, **QUIET})
    model.cpu(mode="vectorized").run()
    assert model.share[-1][0] > 0.5 and model.share[-1][1] == 0


def test_the_critical_benefit_of_known_networks():
    nets = cooperation.networks()
    # If everyone has k neighbours and all places are alike: (n - 2) / (n / k - 2).
    assert cooperation.critical_benefit(nets["ring"])[0] == pytest.approx(48 / 23)
    assert cooperation.critical_benefit(nets["grid"])[0] == pytest.approx(47 / 10.25)
    assert cooperation.critical_benefit(nets["star"])[0] == math.inf
    complete = np.ones((6, 6)) - np.eye(6)
    assert cooperation.critical_benefit(complete)[0] < 0
    assert {name: len(net) for name, net in nets.items()} == {
        "ring": 50, "two stars": 40, "families": 15, "grid": 49, "karate club": 34, "star": 20}


def _exact_takeover(network, b, strength):
    """The chance of a takeover, from all states of a small network."""
    n = len(network)
    meets, states = network / network.sum(axis=1, keepdims=True), 2**n
    system, right = np.eye(states), np.zeros(states)
    right[-1] = 1
    for state in range(1, states - 1):
        cooperates = np.array([(state >> i) & 1 for i in range(n)], float)
        weight = 1 + strength * (b * meets @ cooperates - cooperates)
        for person in range(n):
            chance = network[person] * weight
            up = chance @ cooperates / chance.sum()
            system[state, state | 1 << person] -= up / n
            system[state, state & ~(1 << person)] -= (1 - up) / n
    takeover = np.linalg.solve(system, right)
    return np.mean([takeover[1 << i] for i in range(n)])


def test_the_takeover_formula_and_the_model_against_the_exact_chance():
    network = np.zeros((6, 6))
    for one, other in ((0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)):
        network[one, other] = network[other, one] = 1
    weak = 1e-4
    for b in (2.0, 8.0):
        slope = (_exact_takeover(network, b, weak) * 6 - 1) / weak
        assert (cooperation.takeover_theory(network, b, weak) * 6 - 1) / weak == pytest.approx(slope, rel=0.01)
    exact, copies = _exact_takeover(network, 8.0, 0.5), 20_000
    wins = cooperation.takeover("cpu", network, 8.0, 0.5, copies, seed=1)
    assert wins / copies == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / copies))


def _ring_takeover(people, b, strength):
    """The exact chance of a takeover on a ring, where the cooperators are always one stretch."""
    def weight(cooperates, neighbours):
        return 1 + strength * (b * neighbours / 2 - cooperates)

    chance, product = 1.0, 1.0
    for number in range(1, people):
        rest = people - number
        # The one who gives up is next to the edge: a defector to the right or a cooperator to the left.
        inside, outside = weight(1, int(number > 1)), weight(0, int(rest == 2))
        grows = 1 if rest == 1 else 2 * inside / (inside + outside)
        inside, outside = weight(1, 1 if number == 2 else 2), weight(0, 1 if rest > 1 else 2)
        shrinks = 1 if number == 1 else 2 * outside / (inside + outside)
        product *= shrinks / grows
        chance += product
    return 1 / chance


def test_the_measured_critical_benefit_against_the_exact_one_on_a_ring():
    network = cooperation.networks()["ring"]
    assert _ring_takeover(50, 48 / 23, 1e-5) * 50 == pytest.approx(1, abs=1e-6)
    for strength, exact in ((0.025, 2.0884), (0.2, 2.1006)):
        scan = []
        for factor in (0.0, 0.5, 1.0, 1.5, 2.0):
            b = factor * cooperation.critical_benefit(network)[0]
            rate = _ring_takeover(50, b, strength)
            scan.append({"b": b, "relative": 50 * rate, "se": 50 * math.sqrt(rate * (1 - rate) / 1e6)})
        assert 50 * _ring_takeover(50, exact, strength) == pytest.approx(1, abs=2e-4)
        assert cooperation.crossing(scan)["measured"] == pytest.approx(exact, abs=2e-3)


# -- Opinion groups --------------------------------------------------------------


def test_two_people_meet_in_the_middle():
    model = opinions.Opinions({"n": 1_000, "towns": 3, "tolerance": 0.2, "dt": 0.1, "seed": 1, "steps": 1, **QUIET})
    before = []
    setup = model.setup
    model.setup = lambda: (setup(), before.append(model.agents.array("opinion").copy()))
    model.run()
    before, after = before[0].reshape(3, -1), model.agents.array("opinion").reshape(3, -1)
    moved = before != after
    assert (moved.sum(axis=1) <= 100).all() and moved.any()
    assert after.mean(axis=1) == pytest.approx(before.mean(axis=1))
    for town in range(3):  # those who moved form pairs that now agree
        opinion, count = np.unique(after[town][moved[town]], return_counts=True)
        assert (count == 2).all()
        for value in opinion:
            one, other = before[town][after[town] == value]
            assert abs(one - other) < 0.2 and value == pytest.approx((one + other) / 2)


def test_the_tiny_groups_of_the_equation_and_of_the_model():
    found = opinions.endless(0.4, 60, cells_per_tolerance=100)
    assert [share for _, share, _ in found] == pytest.approx([0.002, 0.996, 0.002], abs=2e-4)
    assert sum(share for _, share, _ in found) == pytest.approx(1)
    assert sum(middle * share for middle, share, _ in found) == pytest.approx(0.5)
    model = opinions.Opinions({"n": 200_000, "tolerance": 0.4, "dt": 0.1, "seed": 1, "steps": 600, **QUIET})
    edge, middle, other = opinions.groups(model.run().agents["opinion"].to_numpy(), 0.2)
    assert edge[1] + other[1] == pytest.approx(2 * found[0][1], rel=0.2)
    assert edge[0] == pytest.approx(found[0][0], abs=0.01) and middle[1] > 0.99


def test_random_changes_dissolve_the_groups_above_the_critical_rate():
    rate, wave = opinions.critical()
    assert (round(rate, 4), round(wave, 2)) == (0.5763, 2.79)
    tolerance = wave / (2 * math.pi)
    for share, ordered in ((0.6, True), (1.4, False)):
        model = opinions.Opinions({"n": 5_000, "tolerance": tolerance, "circle": True, "dt": 0.1, "seed": 2,
                                   "restless": share * rate * tolerance, "steps": 1_500, **QUIET})
        opinion = model.run().agents["opinion"].to_numpy()
        assert (abs(np.exp(2j * np.pi * opinion).mean()) > 0.3) == ordered


# -- Flocking --------------------------------------------------------------------


def test_every_bird_sees_the_birds_within_a_distance_of_one():
    model = flocking.Flock({"size": 6, "noise": [0.3, 0.4], "steps": 1, "seed": 2, **QUIET})
    seen, neighbours = [], model.neighbours
    model.neighbours = lambda *birds: seen.append((birds, neighbours(*birds))) or seen[-1][1]
    model.cpu(mode="vectorized").run()
    (flock, x, y), (bird, other) = seen[0]
    across, up = (np.abs(v[:, None] - v) for v in (x, y))
    near = np.minimum(across, 6 - across) ** 2 + np.minimum(up, 6 - up) ** 2 < 1
    expected = near & (flock[:, None] == flock)
    found = np.zeros_like(expected)
    found[bird, other] = True
    assert (found == expected).all() and len(bird) == expected.sum()


def test_without_errors_an_ordered_flock_stays_ordered():
    for error in ("steering", "perception"):
        model = flocking.Flock({"size": 8, "noise": [0.0, 0.9], "error": error, "aligned": True,
                                "seed": 1, "steps": 30, **QUIET}).cpu(mode="vectorized")
        model.run()
        assert model.order[-1][0] == pytest.approx(1) and model.order[-1][1] < 0.5


def test_mixed_birds_order_where_theory_says():
    begins = flocking.order_begins("steering", 2.0, birds=200_000)
    assert begins == pytest.approx(0.661, abs=0.002)
    assert flocking.order_begins("perception", 2.0, birds=200_000) == pytest.approx(0.576, abs=0.003)
    order, _ = flocking.simulate("cpu", 400, 200, size=24, mixed=True, noise=[begins - 0.08, begins + 0.08], seed=1)
    assert order[:, 0].mean() > 0.3 and order[:, 1].mean() < 0.12


# -- The pages quote their records -------------------------------------------------


def _full_run(record):
    assert record["small"] is False
    assert record["device"] == "gpu" and record["gpu"] == "NVIDIA GeForce RTX 3090"
    assert record["ambr"] == "0.9.2"


def test_the_school_flu_page_quotes_its_record():
    page, record = _page("school_flu"), _record("school_flu")
    _full_run(record)
    assert record["data"] == {"in_bed": flu.IN_BED.tolist(), "convalescent": flu.CONVALESCENT.tolist(),
                              "ill": 512, "boys": 763}
    assert int(np.argmax(flu.IN_BED)) == 5 and flu.IN_BED.max() == 298  # 22 + 5 = 27 January
    textbook = record["textbook"]
    assert (round(textbook["ill"]), round(textbook["error"]), round(textbook["R"], 1)) == (744, 17, 3.8)
    assert f"{textbook['ill'] / 763:.0%}" == "98%"
    _says(page, "At the peak, on 27 January, 298 boys were in bed", "predicts 744 boys who fall ill instead of 512",
          "misses them by 17 boys on average", "infects :math:`R = 3.8` others", "which gives 98%, or 744 boys")

    check = {row["R"]: row for row in record["check"]["rows"]}
    assert (f"{check[3.0]['large']:.1%}", f"{check[3.0]['large_exact']:.1%}") == ("66.2%", "66.6%")
    assert (round(check[3.0]["mean"], 1), round(check[3.0]["mean_exact"], 1)) == (716.4, 717.1)
    _says(page, "66.2% of 20,000 schools have a large outbreak, against 66.6% in theory, and 716.4 boys are "
          "infected in them on average, against 717.1", "infectious time 0.4% too short on average")
    # A boy is infectious in the steps that begin within his infectious time. With an
    # exponential latent time of 0.3 days and steps of 1/8 day, this is a little shorter.
    start = np.arange(4_000) / 8
    until = (np.exp(-start) - 0.3 * np.exp(-start / 0.3)) / 0.7  # still before going to bed
    time = (until - np.exp(-start / 0.3)).sum() / 8
    assert time == pytest.approx(0.996, abs=5e-4)
    for r, row in check.items():
        exact, sizes = flu.final_sizes(763, r * time), np.arange(764)
        large = sizes >= 763 / 5
        mean = (exact * sizes)[large].sum() / exact[large].sum()
        assert row["mean"] == pytest.approx(mean, abs=3 * row["sd"] / math.sqrt(row["large"] * row["schools"]))
        assert abs(row["large"] - row["large_exact"]) < 0.0045

    fits = record["explanations"]["fits"]
    assert list(fits) == list(flu.EXPLANATIONS) and {len(runs) for runs in fits.values()} == {3}
    assert round(record["explanations"]["limit"]) == 39
    near = {name: 1e4 * np.mean([run["near"] for run in runs]) for name, runs in fits.items()}
    assert [round(near[name]) for name in ("immune", "varied", "silent")] == [7, 5, 8]
    assert [round(near[name], 1) for name in ("none", "houses")] == [0.7, 0.6]
    assert round(sum(run["drawn"] for runs in fits.values() for run in runs) / 1e6) == 14
    _says(page, "Within 39 boys of the data lie about 7 of 10,000 schools with some immune boys, 5 with varied boys "
          "and 8 with boys who do not feel ill, but only 0.7 if all are alike and 0.6 with separate houses",
          "Each version was fitted three times, which took 14 million simulated schools in all")
    for run in fits["none"]:
        assert round(run["fitted"]["R"][1], 1) == 1.7
        assert run["schools"]["infected"][1] / 763 == pytest.approx(0.69, abs=0.01)
    for name in ("none", "houses"):
        for run in fits[name]:
            assert round(run["fitted"]["generation"][1], 1) in (0.7, 0.8)
            assert run["near_if_slow"]["1.0"] < 0.1 * run["near"]
        assert np.mean([run["fitted"]["generation"][1] for run in fits[name]]) == pytest.approx(0.7, abs=0.05)
    _says(page, "With :math:`R = 1.7` an outbreak ends by itself after it has reached about 69% of the boys",
          "follows the other after about 0.7 days on average, including the three hours that a time step adds. "
          "In more than nine out of ten of these schools it takes less than a day")
    usual = {name: np.mean([run["R_if_usual"] for run in fits[name]], axis=0) for name in ("immune", "varied", "silent")}
    assert sorted({round(middle) for _, middle, _ in usual.values()}) == [10, 11, 12]
    assert sorted(round(low, 1) for low, _, _ in usual.values())[::2] == [3.5, 4.3]
    assert np.mean([high for _, _, high in usual.values()]) == pytest.approx(26, abs=0.5)
    own = np.mean([run["fitted"]["own"] for run in fits["houses"]], axis=0)
    assert own[0] < 0.06 and own[2] == pytest.approx(0.9, abs=0.03)
    _says(page, "infects more than 3.5 to 4.3 others at the start, depending on the version, if nobody is immune",
          "the middle of the fitted values, 10 to 12, and their upper end, about 26",
          "covers almost the whole range, from 5% to 90%")
    for name in ("immune", "silent"):  # "about a third", and who was infected
        assert all(run["fitted"][name][1] == pytest.approx(1 / 3, abs=0.03) for run in fits[name])
    assert all(run["schools"]["infected"][1] == 763 for run in fits["silent"])
    assert all(run["schools"]["infected"][1] < 520 for run in fits["immune"])
    for runs in fits.values():  # steps of one hour instead of three change little
        for run in runs:
            assert abs(run["schools"]["ill"][1] - run["schools_short_steps"]["ill"][1]) <= 3

    rows = record["recovery"]["rows"]
    inside = {name: [row[name]["fitted"][0] <= row[name]["truth"] <= row[name]["fitted"][2] for row in rows]
              for name in rows[0]}
    assert len(rows) == 12 and all(inside["silent"])
    assert (sum(map(sum, inside.values())), sum(map(len, inside.values()))) == (113, 120)
    schools = [tuple(row[name]["truth"] for name in row) for row in rows]
    assert len(set(schools)) == 11
    assert np.bincount(flu.HOUSES).tolist() == [113] + [65] * 10 and flu.BOYS * 10_000 == 7_630_000
    _says(page, "two of the twelve are the same", "113 younger boys lived in one house and the others in ten houses of about 60, "
          "65 in the model", "do not feel ill in all twelve, and 113 of the 120 true parameters", "in about four hours")
    assert record["seconds"] / 3600 == pytest.approx(4, abs=0.25)


def test_the_cooperation_page_quotes_its_record():
    page, record = _page("cooperation"), _record("cooperation")
    _full_run(record)
    runs = record["temptations"]
    assert (runs["size"], runs["rounds"], len(runs["temptation"])) == (500, 1_000, 15)
    assert runs["temptation"] == pytest.approx(cooperation.TEMPTATIONS)
    share = {row["at_once"]: dict(zip(runs["temptation"], row["share"])) for row in runs["rows"]}
    assert list(share) == [1.0, 0.5, 0.1, 0.01]
    for at_once, found in share.items():
        assert min(value for b, value in found.items() if b < 1.8) > 0.5
        assert found[1.9] == (pytest.approx(0.32, abs=0.005) if at_once == 1 else 0)
        assert found[2.125] < 0.01 or at_once == 1
    assert share[1.0][2.125] == pytest.approx(0.035, abs=5e-4)
    without = [found[1.55] for at_once, found in share.items() if at_once < 1]
    assert f"{share[1.0][1.55]:.0%}" == "81%" and (round(min(without), 2), round(max(without), 2)) == (0.55, 0.59)
    for temptation in runs["temptation"]:  # nowhere below 1.8 does the clock change the share more
        if temptation < 1.8 and abs(temptation - 1.55) > 0.01:
            assert max(abs(share[1.0][temptation] - share[a][temptation]) for a in (0.5, 0.1, 0.01)) < 0.12
    starts = {(row["defectors"], row["at_once"]): row["share"] for row in record["starts"]["rows"]}
    assert (record["starts"]["temptation"], len(starts)) == (1.775, 16)
    dead = {key: sum(value == 0 for value in found) for key, found in starts.items()}
    assert {len(found) for found in starts.values()} == {8}
    assert all(number == 0 for (defectors, at_once), number in dead.items() if defectors < 0.9 or at_once == 1)
    assert sorted(number for (defectors, at_once), number in dead.items() if defectors == 0.9 and at_once < 1) == [3, 4, 5]
    _says(page, "where it is 81% with the clock and between 55% and 59% without",
          "with eight grids for each start. After 1,000 rounds cooperation survives on all of them if the grid starts "
          "with 50% or 80% defectors. With 90% it survives on all eight grids with the clock, but it dies out on three "
          "to five of the eight without")
    clock = {(row["size"], row["at_once"]): row for row in record["clock"]["rows"]}
    assert (record["clock"]["temptation"], record["clock"]["rounds"]) == (1.9, 10_000)
    assert {row["grids"] for (size, _), row in clock.items() if size == 250} == {16}
    for size in (250, 1_000):
        for at_once, quoted in ((1.0, "32%"), (0.9, "18%"), (0.87, "7%"), (0.86, "0%")):
            assert f"{clock[size, at_once]['share']:.0%}" == quoted
        assert all(row["alive"] == 0 for key, row in clock.items() if key[0] == size and key[1] <= 0.86)
    _says(page, "On a grid of 250,000 people", "it dies out once 14% of the people sit out",
          "the share is 32% if all act at once, and zero if half of them or fewer do",
          "3.5% with the clock and less than 1% without",
          "from 32% to 18% if a tenth does, and to 7% if 13% do. With 14% none are left after 10,000 rounds, "
          "neither on 16 grids of 250 by 250 people nor on one of 1,000 by 1,000",
          "in about two hours",
          "from 0.01 more on the ring to 1.2 more in the karate club, where it is 8.9",
          "for all three benefits in the simulation, 2, 5 and 10")
    assert record["seconds"] / 3600 == pytest.approx(2, abs=0.1)

    nets = cooperation.networks()
    rows = {(row["network"], row["strength"]): row for row in record["spread"]["rows"]}
    assert {point["copies"] for row in rows.values() for point in row["scan"]} == {1_000_000}
    for (name, _), row in rows.items():
        exact = cooperation.critical_benefit(nets[name])[0]
        assert row["critical"] == (None if exact == math.inf else pytest.approx(exact))
    quoted = {"ring": (2.07, 0.02, 2.09), "two stars": (2.5, 0.3, 2.6), "families": (4.2, 0.1, 4.1),
              "grid": (4.57, 0.05, 4.59), "karate club": (7.6, 0.2, 7.8)}
    for name, (measured, error, theory) in quoted.items():
        row, digits = rows[name, 0.025], len(str(measured).split(".")[1])
        assert (round(row["measured"], digits), round(row["measured_se"], digits),
                round(row["critical"], digits)) == (measured, error, theory)
        _says(page, f"{measured} ± {error}", f"({theory}")
        assert abs(row["measured"] - row["critical"]) < row["measured_se"]
        for strength in (0.025, 0.2):  # the record holds what the function makes of the scan
            again = cooperation.crossing(rows[name, strength]["scan"])
            assert (again["measured"], again["measured_se"]) == pytest.approx(
                (rows[name, strength]["measured"], rows[name, strength]["measured_se"]))
    above = {name: rows[name, 0.2]["measured"] - rows[name, 0.2]["critical"] for name in quoted}
    assert min(above.values()) == above["ring"] == pytest.approx(0.01, abs=0.002)
    assert max(above.values()) == above["karate club"] == pytest.approx(1.2, abs=0.03)
    for name in quoted:
        row = rows[name, 0.025]
        assert [point["b"] / row["critical"] for point in row["scan"]] == pytest.approx([0, 0.5, 1, 1.5, 2])
    assert round(rows["karate club", 0.2]["measured"], 1) == 8.9
    assert round(2 * rows["karate club", 0.2]["ties"] / 34, 1) == 4.6 and (nets["grid"].sum(axis=1) == 4).all()
    for strength in (0.025, 0.2):
        assert all(point["relative"] + 3 * point["se"] < 1 for point in rows["star", strength]["scan"])
        assert [point["b"] for point in rows["star", strength]["scan"]] == [2, 5, 10]


def test_a_single_defector_grows_into_a_pattern_only_above_1_8():
    b = [value for value in cooperation.TEMPTATIONS if value < 2]
    model = cooperation.Grid({"temptation": b, "size": 99, "defectors": 0.0, "steps": 40, **QUIET})
    model.cpu(mode="vectorized").run()
    defectors = (1 - model.share[-1]) * 99**2
    assert (defectors[:-1] < 9.5).all() and defectors[-1] > 1_000


def test_above_a_temptation_of_2_only_small_blocks_of_cooperators_remain():
    for at_once in (1.0, 0.5):
        model = cooperation.Grid({"temptation": [2.125], "size": 200, "at_once": at_once, "seed": 1,
                                  "steps": round(200 / at_once), **QUIET}).cpu(mode="vectorized")
        model.run()
        grid = model.agents.array("cooperates").reshape(1, 200, 200).astype(int)
        centres = cooperation.around(np, grid, np.minimum)
        blocks = cooperation.around(np, centres, np.maximum)
        assert (grid * blocks).sum() > 0.98 * grid.sum() > 0


def test_the_opinion_page_quotes_its_record():
    page, record = _page("opinion_groups"), _record("opinion_groups")
    _full_run(record)
    rows = {row["tolerance"]: row for row in record["ladder"]["rows"]}
    assert len(rows) == 41 and record["ladder"]["n"] == 10_000_000
    tiny, place_off, share_off = [], {}, {}
    for tolerance, row in rows.items():
        assert len(row["groups"]) == len(row["endless"])
        assert max(width for _, _, width in row["groups"]) < tolerance  # no group would split further
        places, shares = [], []
        for (place, share, _), (expected, theory, _) in zip(row["groups"], row["endless"]):
            places.append(abs(place - expected))
            assert (share > 0.05) == (theory > 0.05)
            if theory > 0.05:
                shares.append(abs(share - theory))
            elif expected in (row["endless"][0][0], row["endless"][-1][0]):
                tiny.append(share / theory)
        place_off[tolerance], share_off[tolerance] = max(places), max(shares)
    assert max(value for tolerance, value in place_off.items() if tolerance > 0.1) < 0.003
    assert max(value for tolerance, value in share_off.items() if tolerance > 0.1) < 0.004
    assert (round(place_off[0.1], 3), round(share_off[0.1], 3)) == (0.007, 0.015)
    assert np.median(tiny) == pytest.approx(0.96, abs=0.005)
    _says(page, "Every run has as many groups as the equations", "typically 4% smaller than in the equations")

    starts = {row["tolerance"]: row["ends"] for row in record["starts"]["rows"]}
    assert len(starts) == 10 and {len(ends) for ends in starts.values()} == {10}
    assert (min(starts), max(starts), record["starts"]["n"]) == (0.1, 0.4, 10_000_000)
    other = [(tolerance, k) for tolerance, ends in starts.items() for k, found in enumerate(ends)
             if len(found) != len(rows[tolerance]["endless"])]
    assert len(other) == 1 and other[0][0] == 0.12

    def compare(tolerance, found):  # every group with the nearest one of the equations
        theory = np.array(rows[tolerance]["endless"])
        found = np.array(found)
        nearest = np.abs(found[:, :1] - theory[:, 0]).argmin(axis=1)
        assert len(set(nearest)) == len(nearest)
        return set(range(len(theory))) - set(nearest), np.abs(found[:, :2] - theory[nearest, :2])

    gone, _ = compare(0.12, starts[0.12][other[0][1]])
    assert len(gone) == 1 and round(rows[0.12]["endless"][gone.pop()][1] * 1e7) == 3
    for tolerance, ends in starts.items():
        assert ends[0] == rows[tolerance]["groups"]  # the first start is the run of the figure
        if tolerance > 0.1:
            off = np.concatenate([compare(tolerance, found)[1] for found in ends])
            assert off[:, 0].max() < 0.003 and off[:, 1].max() < 0.0051
    sparse = [round(share * 1e7) for found in starts[0.15] for place, share, _ in found if 0.3 < place < 0.4 or 0.6 < place < 0.7]
    assert len(sparse) == 20 and (min(sparse), max(sparse)) == (10, 34)
    assert [round(share * 1e7) for place, share, _ in rows[0.15]["endless"] if 0.3 < place < 0.4] == [23]
    far = [compare(0.1, found)[1][:, 0].max() for found in starts[0.1]]
    assert sorted(far)[-2] < 0.01 and round(max(far), 2) == 0.05
    (_, _, _, beside, middle, *_), theory = starts[0.1][int(np.argmax(far))], rows[0.1]["endless"]
    assert (f"{middle[1]:.2%}", f"{theory[4][1]:.0%}", f"{beside[1]:.0%}", f"{theory[3][1]:.0%}") == ("0.02%", "11%", "33%", "22%")
    assert round(beside[0] - theory[3][0], 2) == 0.05
    _says(page, "In 99 of these 100 runs the number of groups agrees with the equations", "with a tolerance of 0.12, one tiny "
          "group is missing. The equations expect only three of the 10,000,000 people in it", "within 0.003 of its place",
          "about half a percentage point", "expect 23 people in each of them, and the runs have between 10 and 34",
          "In nine of the ten runs the groups lie within 0.01 of their places", "has 0.02% of the people instead of 11%. One "
          "of its neighbours has 33% instead of 22% and lies 0.05 closer to the middle")
    # The groups appear and split where Ben-Naim et al. say.
    assert [round(value, 3) for value in (opinions.SPLITS[0], opinions.MIDDLES[0], opinions.EDGES[1])] == [
        0.267, 0.222, 0.152]
    _says(page, "below 0.267", "below 0.222", "at 0.152 the order starts again")
    middle = {tolerance: [share for place, share, _ in row["endless"] if abs(place - 0.5) < 0.01]
              for tolerance, row in rows.items()}
    assert middle[0.26] == [] and middle[0.27][0] > 0.99 and middle[0.23] == [] and 0 < middle[0.22][0] < 1e-3
    assert len(rows[0.15]["endless"]) == 7 and len(rows[0.16]["endless"]) == 5

    towns = {(row["tolerance"], row["n"]): row for row in record["crowd"]["rows"]}
    quoted = {(0.4, 300): (0.71, 0.70), (0.4, 1_000): (0.98, 0.98), (0.25, 100): (0.21, 0.03)}
    for key, (seen, expected) in quoted.items():
        assert (round(towns[key]["seen"], 2), round(towns[key]["expected"], 2)) == (seen, expected)
    assert (round(towns[0.25, 10_000]["seen"], 3), round(towns[0.25, 10_000]["expected"], 3)) == (0.946, 0.955)
    assert round(towns[0.4, 100]["tiny"], 4) == 0.0020 and round(towns[0.25, 100]["tiny"], 6) == 0.000155
    assert sum(rows[0.4]["groups"][place][1] for place in (0, -1)) == pytest.approx(0.004, abs=2e-4)
    small = towns[0.25, 100]  # more people left behind, both at the extremes and elsewhere
    assert small["at_extremes"] > 2 * small["towns"] * 2 * 100 * small["tiny"]
    assert small["groups"] - small["at_extremes"] > 0.5 * small["groups"]
    _says(page, "they hold 0.4% of the people", ":math:`s = 0.0020`", "only 0.000155",
          "in 70% of the towns with 300 people and 98% of those with 1,000, and the simulation finds 71% and 98%",
          "94.6% have a tiny group, against 95.5% from the formula",
          "21% instead of 3% of the towns with 100 people")

    restless = record["restless"]
    order = {row["rate"]: row["order"] for row in restless["rows"]}
    assert (restless["n"], restless["towns"], round(restless["tolerance"], 3)) == (500_000, 4, 0.444)
    assert [f"{order[rate]:.2f}" for rate in (0.0, 0.56, 0.58)] == ["1.00", "0.13", "0.01"]
    rates = [0.5, 0.52, 0.54, 0.56]
    slope, level = np.polyfit(rates, [order[rate] ** 2 for rate in rates], 1)
    assert round(-level / slope, 3) == 0.571
    # With steps dt a wave stops growing if (1 + m* dt) (1 - p) = 1, where p is the chance of a
    # random change in a step, 1 - exp(-m dt).
    per_step = restless["critical"] * restless["tolerance"] * 0.05
    assert round(math.log1p(per_step) / per_step * restless["critical"], 3) == 0.573
    assert (round(restless["critical"], 3), round(restless["wave"], 2)) == (0.576, 2.79)
    assert round(1 / (0.2 * restless["critical"])) == 9
    _says(page, "It falls from 1.00 without random changes to 0.13 at a rate of 0.56 times the tolerance, and to 0.01 "
          "at 0.58", "which reaches zero at 0.571", "the theory gives 0.573",
          "one random change in about nine meetings", "at 0.42 times the tolerance for a tolerance of 0.3",
          "in about 5.3 hours")
    whole = [opinions.growth(2 * math.pi * waves * 0.3) for waves in range(1, 6)]  # whole waves around the circle
    assert round(max(whole), 2) == 0.42
    assert record["seconds"] / 3600 == pytest.approx(5.3, abs=0.06)


def test_the_flocking_page_quotes_its_record():
    page, record = _page("flocking"), _record("flocking")
    _full_run(record)
    rows = {(row["birds"], row["aligned"]): row for row in record["sizes"]["rows"]}
    assert [birds for birds, aligned in rows if aligned] == [512, 2_048, 8_192, 32_768, 131_072]
    flocks = {key: {round(flock["noise"], 3): flock for flock in row["flocks"]} for key, row in rows.items()}
    order = {key: {noise: flock["order"] for noise, flock in found.items()} for key, found in flocks.items()}
    small, large = order[512, False], order[131_072, False]
    assert [round(found[noise], 2) for found in (small, large) for noise in (0.46, 0.48)] == [0.42, 0.35, 0.35, 0.04]
    steep = [order[birds, False][0.48] / order[birds, False][0.46] for birds in (512, 2_048, 8_192, 32_768, 131_072)]
    assert steep == sorted(steep, reverse=True)
    assert steep[2] == pytest.approx(1 / 2, abs=0.02)
    assert max(order[131_072, aligned][0.48] / order[131_072, aligned][0.46] for aligned in (False, True)) < 1 / 5
    assert (round(large[0.47], 2), round(large[0.475], 2)) == (0.30, 0.07)
    for birds in (512, 2_048, 8_192, 32_768, 131_072):  # the start matters only next to the jump
        for noise in order[birds, False]:
            if birds < 32_768 or not 0.46 < noise < 0.48:
                assert order[birds, True][noise] == pytest.approx(order[birds, False][noise], abs=0.02)
    _says(page, "grow from 0.46 to 0.48, the order of 512 birds falls from 0.42 to 0.35. The order of 131,072 birds falls "
          "from 0.35 to 0.04", "the order halves with 8,192 birds, and with 131,072 birds less than a fifth of it is left",
          "The curve of the largest flock drops from 0.30 at an error of 0.47 to 0.07 at 0.475")

    course = {}
    for aligned in (False, True):
        row = rows[131_072, aligned]
        values = row["course"][list(order[131_072, aligned]).index(0.47)]
        course[aligned] = np.array(values), np.linspace(20_000, 60_000, len(values))
        assert row["steps"] == 60_000
    assert course[False][0].min() > 0.22 and course[False][0].mean() == pytest.approx(0.3, abs=0.01)
    values, steps = course[True]
    assert values[steps < 39_000].max() < 0.17 and values[steps < 39_000].mean() < 0.08
    assert values[steps > 50_000].min() > 0.25 and values[steps > 50_000].mean() == pytest.approx(0.3, abs=0.01)
    _says(page, "that started in disorder had an order of about 0.3 from step 20,000 to the end at step 60,000. The "
          "one that started in order had lost it by then, stayed in disorder for another 20,000 steps and then gained "
          "an order of 0.3 as well")

    def humps(histogram):
        smooth = np.convolve(histogram, np.ones(3) / 3, "same")
        tops = [k for k in range(1, 49) if smooth[k - 1] < smooth[k] >= smooth[k + 1] and smooth[k] > smooth.max() / 10]
        return [k / 50 + 0.01 for k in tops]

    assert humps(flocks[512, False][0.48]["histogram"]) == pytest.approx([0.41])
    _says(page, "At an error of 0.48, its order varies around a single most common value of about 0.4")

    bands = record["bands"]
    assert (bands["birds"], bands["noise"], bands["steps"], bands["skip"]) == (32_768, 0.47, 200_000, 20_000)
    order_now, crowd = np.array(bands["order"]), np.array(bands["crowded"])
    assert order_now.shape == crowd.shape == (4, 360)
    assert (order_now.max(axis=1) > 0.3).all() and (order_now.min(axis=1) < 0.1).all()
    ordered, disordered = order_now > 0.3, order_now < 0.1
    assert (f"{crowd[ordered].mean():.0%}", f"{crowd[disordered].mean():.0%}") == ("55%", "45%")
    between = ~ordered & ~disordered
    assert (f"{between.mean():.0%}", f"{crowd[between].mean():.0%}") == ("61%", "47%")
    assert crowd[ordered].min() > crowd[disordered].max()
    assert all(np.corrcoef(*pair)[0, 1] > 0.7 for pair in zip(order_now, crowd))
    anywhere = np.random.default_rng(1).multinomial(32_768, [1 / 64**2] * 64**2, size=50).reshape(50, 64, 64)
    assert f"{flocking.crowded(anywhere).mean():.0%}" == "28%"
    low, high = bands["shots"]
    assert (round(low["order"], 2), round(high["order"], 2)) == (0.06, 0.37)
    assert high["step"] < low["step"] and abs(high["heading"] + math.pi / 2) < 0.1  # downwards
    birds = np.array(high["birds"]).reshape(64, 64).sum(axis=1)
    band = birds / (4 * 64) > 3  # the band is nearly level in the picture
    assert np.abs(np.diff(band.astype(int))).sum() == 2
    assert band.mean() == pytest.approx(1 / 5, abs=0.01) and birds[band].sum() / 32_768 == pytest.approx(1 / 2, abs=0.01)
    _says(page, "followed four of them for 200,000 steps, again with errors of 0.47. Each had an order above 0.3 at some "
          "times and below 0.1 at others", "held 55% of the birds on average while the order was above 0.3, and 45% while "
          "it was below 0.1. For the remaining 61% of the time the order was in between, and the share was 47%. With "
          "birds at random places it would hold 28%",
          "covers a fifth of the square and holds half of the birds", "at an order of 0.37", "at an order of 0.06")

    known = {row["error"]: row for row in record["known"]["rows"]}
    assert (known["perception"]["published"], known["steering"]["published"]) == (0.6144, 0.478)
    assert known["perception"]["measured"] == pytest.approx(0.6144)
    assert known["steering"]["measured"] == pytest.approx(0.458)
    jump = next(flock for flock in known["perception"]["flocks"] if flock["noise"] == pytest.approx(0.6144))
    share = np.array(jump["histogram"]) / sum(jump["histogram"])
    assert share[10:33].sum() < 0.01 and 0.3 < share[33:38].sum() < 0.7
    longer = {0.40: 0.55, 0.45: 0.365, 0.46: 0.28, 0.47: 0.20, 0.48: 0.155, 0.50: 0.098}  # read from their figure
    for aligned in (False, True):
        assert all(abs(order[8_192, aligned][noise] - value) < 0.03 for noise, value in longer.items())
    assert share[35:38].sum() > 0.3 and share[:10].sum() > 0.3  # near 0.7, and below 0.2
    spacing = {error: np.diff([flock["noise"] for flock in row["flocks"]]).min() for error, row in known.items()}
    assert spacing["perception"] == pytest.approx(0.0015) and spacing["steering"] == pytest.approx(0.01)
    _says(page, "they found 0.6144. In this study the order varies most at the same error, among errors 0.0015 apart",
          "about 0.7 for a part of the time and below 0.2 for the rest", "The order varies most at 0.46 here, among errors "
          "0.01 apart, while the publication gives 0.478 ± 0.005",
          "and the order varies most at 0.46 there as well", "less than 0.03 from the values found here at six errors")

    mixed = {(row["error"], row["aligned"]): row for row in record["mixed"]["rows"]}
    assert {row["birds"] for row in mixed.values()} == {32_768}
    assert round(mixed["steering", False]["begins"], 3) == 0.661
    assert mixed["perception", False]["begins"] == pytest.approx(0.5756, abs=0.0005)
    for aligned in (False, True):
        noise, height = (np.array([flock[name] for flock in mixed["steering", aligned]["flocks"]])
                         for name in ("noise", "order"))
        near = (noise > 0.60) & (noise < 0.66)
        slope, start = np.polyfit(noise[near], height[near] ** 2, 1)
        assert -start / slope == pytest.approx(0.663, abs=0.001)
        assert np.corrcoef(noise[near], height[near] ** 2)[0, 1] < -0.999
        found = {round(flock["noise"], 3): flock["order"] for flock in mixed["perception", aligned]["flocks"]}
        assert round(found[0.575], 2) == 0.86 and found[0.635] < 0.02
        assert (found[0.625] > 0.75 and found[0.585] > 0.8) if aligned else (found[0.585] < 0.03 and found[0.625] < 0.02)
    assert 0.585 < known["perception"]["measured"] < 0.625
    steps = {birds: row["steps"] for (birds, _), row in rows.items()}
    assert list(steps.values()) == [200_000, 200_000, 150_000, 100_000, 60_000]
    _says(page, "flew for 200,000 steps (512 and 2,048 birds), 150,000, 100,000 and 60,000 steps",
          "jumps at 0.614, within the range in which the start decides")
    _says(page, "The factor equals 1 at an error of 0.66. With perception errors the same argument gives 0.58",
          "which reaches zero at 0.66", "stay there at an error of 0.585 and reach an order of 0.86 "
          "at 0.575. Birds that start in order keep it up to 0.625", "in about twelve hours")
    assert round(record["seconds"] / 3600) == 12
