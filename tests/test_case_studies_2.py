"""Case studies: measles, lynx cycles, market moods and long ties.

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
import polars as pl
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


measles = _module("measles_schools")
lynx = _module("lynx_cycles")
market = _module("market_moods")
ties = _module("long_ties")


# -- Measles ---------------------------------------------------------------------


def test_the_school_table_is_the_one_the_page_describes():
    schools = measles.load_schools()
    assert schools.columns == ["county", "pupils", "exempt", "incomplete"]
    assert (schools.height, schools["county"].n_unique()) == (2_472, 39)
    assert (schools["pupils"].sum(), schools["exempt"].sum()) == (1_129_795, 34_582)
    assert (schools["exempt"] <= schools["pupils"]).all() and schools["pupils"].min() > 0
    # Pupils with neither a complete record of vaccinations nor an exemption.
    clark = schools.filter(pl.col("county") == "Clark")
    assert schools["incomplete"].sum() == 84_023
    page = _page("measles_schools")
    _says(page, f"A further 84,023 pupils ({84_023 / 1_129_795:.1%}), and "
                f"{clark['incomplete'].sum() / clark['pupils'].sum():.0%} of the pupils in Clark County")
    one_in_ten = schools["exempt"].sum() + 84_023 / 10
    assert 15 * measles.susceptible_share(schools["pupils"].sum(), one_in_ten) > 1


def test_the_first_case_meets_more_susceptible_pupils_than_the_average():
    pupils, share = np.array([100.0, 100.0]), np.array([0.5, 0.1])
    assert measles.first_case(pupils, share, r0=10, within=0) == pytest.approx(3)
    # Five of six susceptible pupils are in the first school.
    assert measles.first_case(pupils, share, r0=10, within=1) == pytest.approx(5 * 5 / 6 + 1 / 6)


def _two_counties():
    return pl.DataFrame({"county": ["A", "A", "B"], "pupils": [300, 500, 400],
                         "exempt": [0, 100, 0]})


@pytest.mark.parametrize("placement", ["schools", "even"])
def test_each_county_has_one_first_case_and_its_own_susceptible_pupils(placement):
    schools, copies = _two_counties(), 50
    model = measles.MeaslesSchools({"schools": schools, "copies": copies, "r0": 0.0, "steps": 2,
                                    "placement": placement, "seed": 1, **QUIET})
    agents = model.run().agents
    ill = agents.filter(pl.col("state").is_in([measles.I, measles.R]))
    assert ill["county"].sort().to_list() == list(range(2 * copies))
    first = agents.filter(pl.col("state") != measles.V).group_by("school").len().sort("school")
    per_school = first["len"].to_numpy()
    assert per_school.sum() == pytest.approx(50 * (100 + 0.03 * 1_100), rel=0.05)
    if placement == "schools":  # the exempt pupils stay in the second school
        inside = agents.filter((pl.col("school") % 3 == 1) & (pl.col("state") != measles.V))
        assert inside.height == pytest.approx(50 * (100 + 0.03 * 400), rel=0.05)
    else:
        inside = agents.filter((pl.col("school") % 3 == 1) & (pl.col("state") != measles.V))
        assert inside.height == pytest.approx(50 * (100 + 0.03 * 700) * 5 / 8, rel=0.05)


def test_small_measles_outbreaks_have_the_size_of_a_branching_process():
    schools = pl.DataFrame({"county": ["A"], "pupils": [20_000], "exempt": [0]})
    sizes = measles.simulate(schools, 400, "cpu", seed=2, batch=100, placement="even")[:, 0]
    r = 15 * 0.03
    assert sizes.mean() == pytest.approx(measles.mean_small_outbreak(r), abs=0.35)


def test_both_ways_of_vaccinating_use_the_same_number_of_doses():
    schools = _two_counties().filter(pl.col("county") == "A")
    for how in ("random", "lowest"):
        after = measles.vaccinate(schools, 60, how, np.random.default_rng(1))
        assert after["exempt"].to_list() == [0, 40]
    spread_out = pl.DataFrame({"county": ["A"] * 2, "pupils": [100, 100], "exempt": [10, 30]})
    assert measles.vaccinate(spread_out, 20, "lowest", None)["exempt"].to_list() == [10, 10]


# -- Lynx ------------------------------------------------------------------------


def test_one_step_has_the_mean_and_the_covariance_of_the_theory():
    n, patches = 1_000, 4_000
    model = lynx.PredatorPrey({"n": n, "patches": patches, "steps": 1, "every": 1,
                               "predators": 0.4, "prey": 0.1, "seed": 1, **QUIET})
    model.run()
    shares = lynx.series(model)[:, 1] / n
    start = np.array([0.4, 0.1])
    noise = lynx.step_noise(start)
    assert np.allclose(shares.mean(axis=1), lynx.average_step(start),
                       atol=4 * math.sqrt(noise.max() / n / patches) + 2e-5)
    assert np.allclose(np.cov(shares) * n, noise, atol=0.1 * noise.max())


def test_the_balance_is_a_fixed_point_and_the_cycles_shrink_with_the_root_of_n():
    balance = lynx.balance(**lynx.RATES)
    assert np.allclose(lynx.average_step(balance), balance, atol=1e-12)
    n = 2_000
    model = lynx.PredatorPrey({"n": n, "patches": 40, "steps": 4_000, "seed": 3, **QUIET})
    model.run()
    predators = lynx.series(model)[0, 100:]
    theory = math.sqrt(lynx.spread()[0, 0] / n) / balance[0]
    assert predators.std() / predators.mean() == pytest.approx(theory, rel=0.12)


def test_the_spectrum_adds_up_to_the_variance():
    frequency = (np.arange(20_000) + 0.5) / 20_000 * 5  # up to 1 / (2 dt)
    power = lynx.spectrum(frequency[::10])
    assert 2 * power.mean() * 5 == pytest.approx(lynx.spread()[0, 0], rel=0.01)


def test_what_is_left_of_a_rhythm():
    year = np.arange(114)[:, None]
    steady = 10 ** np.cos(2 * math.pi * year / 9.6)
    # The sum over fewer pairs of years lowers the correlation a little.
    assert np.allclose(lynx.rhythm(steady)[:, 0], [1 - round(9.6 * k) / 114 for k in range(1, 6)],
                       atol=0.05)
    noise = 10 ** np.random.default_rng(1).normal(size=(114, 200))
    assert lynx.autocorrelation(noise)[1:].mean() == pytest.approx(0, abs=0.02)
    assert (lynx.rhythm(noise) < 0.5).all()


def test_rates_drawn_at_random_have_a_balance_and_a_cycle():
    regularity, share, swing = lynx.other_rates(300)
    assert 50 < regularity.size < 300
    assert (regularity > 0).all() and (share > 0).all() and (share < 1).all() and (swing > 0).all()
    rates = {"birth": 0.3, "death": 0.05, "prey_death": 0.02, "breed": 0.4, "eat": 0.2}
    balance = lynx.balance(**rates)
    assert np.allclose(lynx.average_step(balance, **rates), balance, atol=1e-12)


# -- Market ----------------------------------------------------------------------


def test_the_nervous_share_follows_the_beta_law():
    returns, shares = market.simulate("cpu", 3_000, 40, 1, warmup=300,
                                      **market.rules(200, memory=20))
    assert shares.mean() == pytest.approx(
        market.TO_NERVOUS / (market.TO_NERVOUS + market.TO_CALM), abs=0.01)
    assert shares.std() == pytest.approx(market.beta_sd(market.TO_NERVOUS, market.TO_CALM), rel=0.06)
    # The share forgets its past over ``memory`` days.
    centred = shares - shares.mean()
    assert (centred[:-20] * centred[20:]).mean() / centred.var() == pytest.approx(
        math.exp(-1), abs=0.06)


def test_the_density_of_the_returns():
    at = np.linspace(-0.5, 0.5, 20_001)
    weight = market.density(at)
    step = at[1] - at[0]
    assert weight.sum() * step == pytest.approx(1, abs=1e-4)
    sd = math.sqrt((weight * at**2).sum() * step)
    assert weight[np.abs(at) > 3 * sd].sum() * step == pytest.approx(market.beyond(3), rel=0.01)


def test_the_fit_finds_the_parameters_of_simulated_returns():
    rng = np.random.default_rng(1)
    share = rng.beta(8.0, 4.0, 40_000)
    returns = np.round(0.004 * share / (1 - share) * rng.normal(size=share.size), 4)
    to_nervous, to_calm, spread = market.fit(returns)
    assert to_calm == pytest.approx(4.0, rel=0.12)
    assert to_nervous * spread / (to_calm - 1) == pytest.approx(8 * 0.004 / 3, rel=0.03)


def test_the_market_study_reports_a_market_without_a_standard_deviation(monkeypatch, capsys, tmp_path):
    """100 traders who copy as often as 1,000 have no theoretical share of wild days."""
    def simulate(device, days, markets, seed, warmup=1_000, **params):
        rng = np.random.default_rng(seed)
        return [rng.normal(0, 0.01, (days, markets)), rng.random((days, markets))]

    monkeypatch.setattr(market, "simulate", simulate)
    out = tmp_path / "record.json"
    record = market.main(["--small", "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")) == record
    text = capsys.readouterr().out
    assert text.count("(theory none)") == 1
    assert text.count("beyond 4 sd") == len(record["sizes"]["rows"]) == 4


# -- Long ties -------------------------------------------------------------------


def test_over_short_ties_the_habit_moves_on_by_one_person_a_step():
    times = ties.simulate("cpu", n=200, towns=3, q=0.0, network="short", seed=1)
    assert (times[:, -1] == ties.short_time(200, 0.0)).all()
    times = ties.simulate("cpu", n=1_000, towns=20, q=0.1, network="short", seed=2)
    assert times[:, -1].mean() == pytest.approx(ties.short_time(1_000, 0.1), rel=0.01)


def test_long_ties_win_only_above_the_crossing():
    n, towns = 1_000, 20
    crossing = math.log(n) / n
    for q, long_wins in ((3 * crossing, True), (crossing / 3, False)):
        times = ties.simulate("cpu", n=n, towns=towns, q=q, network="long", seed=3)
        assert (times[:, -1].mean() < ties.short_time(n, q)) == long_wins


def test_the_constants_of_the_growth():
    assert ties.EARLY == pytest.approx((1 + math.sqrt(17)) / 2)
    assert ties.SLOPE == pytest.approx(1 / ties.EARLY + 1 / ties.LATE)


# -- The records and the pages ---------------------------------------------------


def _full_run(record):
    assert record["small"] is False
    assert record["device"] == "gpu" and record["gpu"] == "NVIDIA GeForce RTX 3090"
    assert record["ambr"] == "0.9.2"


def test_the_lynx_page_quotes_its_record():
    page, record = _page("lynx_cycles"), _record("lynx_cycles")
    _full_run(record)
    example, cycles, found = record["example"], record["cycles"], record["lynx"]
    assert (example["patches"], example["n"]) == (500, 3_200)
    assert example["gap"] < 0.006
    balance = lynx.balance(**lynx.RATES)
    assert record["balance"] == pytest.approx(balance)
    rates = lynx.RATES
    assert 2 * 0.1 * rates["birth"] == pytest.approx(0.1)
    assert 2 * 0.1 * (rates["breed"] + rates["eat"]) == pytest.approx(0.12)
    turn = 2 * math.pi * 0.1 / abs(np.angle(np.linalg.eigvals(lynx.slope(balance)))[0])
    _says(page,
          "stays within 0.006 of the averaged equations",
          f"a period of about {turn:.0f} time units and settle at {balance[0]:.0%} predators "
          f"and {balance[1]:.0%} prey",
          f"the total power in the range shown is {cycles['total_ratio'] - 1:.1%} above the theory")
    assert all(20 < 1 / cycles[peak] < 23 for peak in ("peak", "peak_theory"))

    sizes = {row["n"]: row for row in record["sizes"]["rows"]}
    above = {n: row["relative_sd"] / row["theory"] - 1 for n, row in sizes.items() if row["relative_sd"]}
    assert max(abs(above[n]) for n in above if n >= 1_600) < 0.021
    lost = {n: row["extinct"] for n, row in sizes.items()}
    assert lost[100] == 1 and all(lost[n] == 0 for n in lost if n >= 1_600)
    assert round(700 / turn) == 33
    _says(page,
          f":math:`{record['sizes']['root']:.2f}/\\sqrt{{n}}`", "is within 2.1% of this",
          f"by {above[800]:.0%} at 800 places and {above[400]:.0%} at 400",
          f"this happened in {lost[800]:.1%} of the patches of 800 places, {lost[400]:.0%} of "
          f"those of 400, {lost[200]:.0%} of those of 200 and all of those of 100")

    record_of_lynx = lynx.LYNX[:, None]
    assert (lynx.LYNX.size, lynx.LYNX.max(), 1821 + lynx.LYNX.argmax()) == (114, 6_991, 1904)
    assert (44 + lynx.autocorrelation(record_of_lynx)[44:].argmax()) / 5 == lynx.PERIOD == 9.6
    size, left = np.log10(lynx.LYNX).std(), lynx.rhythm(record_of_lynx)[:, 0]
    assert found["size"] == pytest.approx(size) and found["rhythm"] == pytest.approx(left)
    main = [row for row in found["rows"] if row["rates"] == "main"]
    slower = [row for row in found["rows"] if row["rates"] == "slower"]
    assert [row["n"] for row in main] == [row["n"] for row in slower] == [400, 800, 1_600, 3_200, 12_800]
    assert all(row["year"] == pytest.approx(2.2) for row in main)
    medians = [row["size"][1] for row in main]
    assert medians == sorted(medians, reverse=True)
    shown = main[3]["rhythm"][1]
    below = {name: [f"{row['below'][4]:.0%}" for row in rows]
             for name, rows in (("main", main), ("slower", slower))}
    assert below["main"][3] == "98%"
    search = found["search"]
    regularity, share, swing = lynx.other_rates(20_000)
    sizes = swing / np.sqrt(6_991 / share) / math.log(10)
    assert (search["tried"], search["cycling"]) == (20_000, regularity.size)
    assert search["size"] == pytest.approx([np.median(sizes), sizes.max()])
    ours = record["sizes"]["root"] / math.sqrt(6_991 / balance[0]) / math.log(10)
    _says(page,
          f"The lynx catch varied {lynx.LYNX.max() / lynx.LYNX.min():.0f}-fold",
          f"varies {size / ours:.0f} times less than that of the lynx",
          f"With the best of {search['cycling']:,} other sets",
          f"it still varies {size / sizes.max():.1f} times less",
          "keeps its rhythm longer than 98% of the simulated ones",
          f"the lynx record is {size:.3f}", f"400 places the median is {medians[0]:.3f}",
          f"the correlation is {left[0]:.2f} after one cycle and still {left[4]:.2f} after five",
          f"the medians are {shown[0]:.2f} and {shown[4]:.2f}, and after five cycles the lynx lie "
          "above 98% of",
          f"above {min(below['main'])} to {max(below['main'])} of the simulated records for patches",
          f"above {min(below['slower'])} to {max(below['slower'])} if births",
          f"{search['cycling']:,} have a balance with a cycle, and in {search['as_regular']} of them",
          f"is at most {sizes.max():.3f} for all these sets of rates and {ours:.4f} for the rates of",
          f"in {record['seconds'] / 60:.0f} minutes")


def test_the_market_page_quotes_its_record():
    page, record = _page("market_moods"), _record("market_moods")
    _full_run(record)
    real, model, sizes = record["real"], record["model"], record["sizes"]
    found = real["fit"]
    assert (round(found["to_nervous"], 2), round(found["to_calm"], 2),
            round(found["spread"], 5), found["memory"]) == (
        market.TO_NERVOUS, market.TO_CALM, market.SPREAD, market.MEMORY)
    assert (real["first"], real["last"], real["days"]) == (19260701, 20261030, 26_360)
    assert (model["markets"], model["traders"], model["days"]) == (400, 1_000, 26_360)
    assert real["half"] // 100 == 197407
    low, middle, high = model["beyond"]
    early, late = real["halves"]
    tail = model["tail_exponent"]
    assert tail[0] < real["tail_exponent"] < tail[2]
    _says(page,
          f":math:`\\varepsilon_1 = {found['to_nervous']:.2f}`",
          f":math:`\\varepsilon_2 = {found['to_calm']:.2f}`",
          f":math:`\\sigma = {found['spread'] * 100:.3f}\\%`",
          f":math:`\\tau = {found['memory']:.0f}`",
          f"on {low[1]:.2%} to {high[1]:.2%} of the days in the middle 90% of the simulated "
          f"markets, and on {real['beyond'][1]:.2%} of the real days",
          f"a bell curve gives {sizes['bell'][1]:.3%}",
          f"simulated one, {real['beyond'][0]:.2%} of the days move by more than three",
          f"on {real['beyond'][2]:.2%} of the real days and on {middle[2]:.2%} of the simulated",
          f"{real['largest']:.1f} standard deviations in the real record and "
          f"{model['largest'][1]:.1f} in the median",
          f"is {real['tail_exponent']:.2f} for the real market and between {tail[0]:.2f} and "
          f"{tail[2]:.2f}",
          f"give :math:`\\varepsilon_2 = {early['fit'][1]:.1f}` and :math:`\\tau = {early['memory']:.0f}`, "
          f"and those after it {late['fit'][1]:.1f} and {late['memory']:.0f}",
          f"is {early['clustering'][-1]:.3f} in the first half and {late['clustering'][-1]:.3f} in "
          "the second")
    assert f"{real['beyond'][0]:.2%}" == f"{middle[0]:.2%}"

    at = dict(zip(market.LAGS, range(len(market.LAGS))))
    below = [lag for lag in market.LAGS if real["clustering"][at[lag]] < model["clustering"][0][at[lag]]]
    above = [lag for lag in market.LAGS if real["clustering"][at[lag]] > model["clustering"][2][at[lag]]]
    assert (below, above) == ([1, 10, 20, 50], [400])
    _says(page,
          f"a correlation of {real['clustering'][at[20]]:.2f} in the real record and "
          f"{model['clustering'][1][at[20]]:.2f} in the median simulated one, and 400 days apart "
          f"{real['clustering'][at[400]]:.3f} and {model['clustering'][1][at[400]]:.3f}",
          "at 1, 10, 20 and 50 days and above it at 400 days",
          f"correlation of {model['theory']['clustering'][at[20]]:.2f} for moves 20 days apart")

    rows = {(row["rule"], row["traders"]): row for row in sizes["rows"]}
    share = [rows["share", n] for n in (100, 1_000, 10_000, 100_000)]
    fixed = {n: rows["fixed", n] for n in (1_000, 10_000, 100_000, 1_000_000)}
    swings = [row["share_sd"] for row in share]
    wild = [row["beyond"][1] for row in share]
    assert max(abs(row["share_sd"] / row["share_sd_theory"] - 1) for row in fixed.values()) < 0.06
    assert fixed[1_000]["copied"] == share[1]["copied"] == fixed[1_000_000]["copied"]
    _says(page,
          f"{share[1]['copied']:.2f} a day among 1,000 traders, {share[2]['copied']:.1f} among "
          f"10,000 and {share[3]['copied']:.0f} among 100,000",
          f"lies between {min(swings):.3f} and {max(swings):.3f} for markets of 100 to 100,000",
          f"against {share[1]['share_sd_theory']:.3f} in theory",
          f"between {min(wild):.2%} and {max(wild):.2%} of the days",
          f"from {fixed[1_000]['share_sd']:.3f} for 1,000 traders to {fixed[10_000]['share_sd']:.3f} "
          f"for 10,000 and {fixed[1_000_000]['share_sd']:.4f} for 1,000,000",
          f"on {fixed[10_000]['beyond'][1]:.3%} of the days with 10,000 traders and on "
          f"{fixed[100_000]['beyond'][1]:.2%} with 100,000",
          f"falls from {fixed[1_000]['clustering']:.2f} to {fixed[10_000]['clustering']:.3f} and "
          f"{fixed[100_000]['clustering']:.3f}",
          f"in {record['seconds'] / 60:.0f} minutes")
    one_by_one = market.MEMORY * (market.TO_NERVOUS + market.TO_CALM)
    assert one_by_one == pytest.approx(3_000, rel=0.02)
    more = [one_by_one * row["copied"] / row["traders"] for row in share[1:]]
    assert 1.2 < min(more) and f"up to {max(more):.1f} times as many" in page


def _cases(number):
    return f"{number:,.0f}" if number >= 20 else f"{number:.1f}"


def test_the_measles_page_quotes_its_record():
    page, record = _page("measles_schools"), _record("measles_schools")
    _full_run(record)
    schools = measles.load_schools()
    assert (record["schools"], record["pupils"], record["exempt"]) == (2_472, 1_129_795, 34_582)
    counties = {row["county"]: row for row in record["counties"]["rows"]}
    assert len(counties) == 39 and record["counties"]["copies"] == 1_000
    table = measles.by_county(schools)
    for name, pupils, exempt in table.select("county", "pupils", "exempt").iter_rows():
        assert counties[name]["r"] == pytest.approx(15 * measles.susceptible_share(pupils, exempt))

    state = record["statewide"]
    mixed, half = state["rows"]
    assert (mixed["within"], mixed["copies"], half["within"], half["copies"]) == (0.0, 5_000, 0.5, 1_000)
    assert abs(mixed["mean"] - state["mean_theory"]) < 2.5 * mixed["mean_se"]
    below = [row for row in counties.values() if row["r"] < 1]
    king, clark, yakima = counties["King"], counties["Clark"], counties["Yakima"]
    snohomish, thurston = counties["Snohomish"], counties["Thurston"]
    assert king["pupils"] == max(row["pupils"] for row in counties.values())
    assert clark["real_mean"] == max(row["real_mean"] for row in counties.values())
    assert clark["r"] == max(row["r"] for row in counties.values() if row["pupils"] > 6_000)
    chance = max(counties.values(), key=lambda row: row["real_20"])
    assert chance["county"] == "Jefferson"
    _says(page,
          f"{record['exempt'] / record['pupils']:.2%}", f"For the whole state :math:`R = {state['r']:.2f}`",
          f":math:`1/(1 - R) = {state['mean_theory']:.1f}` cases",
          f"simulated outbreaks is {mixed['mean']:.1f} cases, with a standard error of {mixed['mean_se']:.1f}",
          f"inside the schools it is {half['mean']:.1f}",
          f":math:`R` would be {state['r'] * 18 / 15:.2f}",
          f"In {len(below)} of the 39, with {sum(r['pupils'] for r in below) / record['pupils']:.0%} "
          "of all pupils",
          f"is at most {max(row['even_mean'] for row in below):.1f} cases",
          f"{king['r']:.2f} others on average", f"the mean outbreak has {king['even_mean']:.1f} cases",
          f"the first case infects about {king['first']:.2f} others",
          f"the mean outbreak has {king['real_mean']:.0f} cases",
          f"{king['real_mean']:.0f} in King County (:math:`R = {king['r']:.2f}`), "
          f"{snohomish['real_mean']:.0f} in Snohomish County ({snohomish['r']:.2f}) and "
          f"{thurston['real_mean']:.0f} in Thurston County ({thurston['r']:.2f})",
          f"from {king['r']:.2f} to {king['first']:.2f} in King County, and from "
          f"{snohomish['r']:.2f} to {snohomish['first']:.2f} in Snohomish County",
          f"with {yakima['real_mean']:.1f} cases against {yakima['even_mean']:.1f}",
          f"at most {king['real_median']:.0f} cases and {1 - king['real_20']:.0%} with fewer than 20, "
          f"while the largest tenth have at least {king['real_q90']:,.0f}",
          f"has a standard error of {king['real_se']:.0f}",
          f"{chance['pupils']:,} pupils, where it is {chance['real_20']:.0%}",
          f"King County by a factor of {king['real_mean'] * (1 - king['r']):.0f}",
          f"{clark['exempt'] / clark['pupils']:.1%} of the {clark['pupils']:,} pupils were exempt, "
          f"and :math:`R = {clark['r']:.2f}`")

    varied = record["sensitivity"]
    names = varied["counties"]
    means = {(row["r0"], row["within"], row["placement"]): dict(zip(names, row["mean"]))
             for row in varied["rows"]}
    means |= {(15.0, 0.5, "schools"): {name: row["real_mean"] for name, row in counties.items()},
              (15.0, 0.5, "even"): {name: row["even_mean"] for name, row in counties.items()}}
    for r0, within in ((15.0, 0.5), (12.0, 0.5), (18.0, 0.5), (15.0, 0.0), (15.0, 0.25), (15.0, 0.75)):
        real, even = (means[r0, within, placement]["King"] for placement in ("schools", "even"))
        _says(page, f"* - :math:`R_0 = {r0:.0f}`, :math:`w = {within:g}` - {_cases(real)} - {_cases(even)}")
        if within > 0:
            for name in ("King", "Pierce", "Snohomish", "Thurston"):
                assert means[r0, within, "schools"][name] > 2 * means[r0, within, "even"][name]
    low = means[12.0, 0.5, "schools"]
    assert sum(low[name] > low["Clark"] for name in names) == 7 and max(low, key=low.get) == "Stevens"
    _says(page, f"has the largest mean outbreak, {clark['real_mean']:.0f} cases",
          "seven other counties have larger ones, the largest in Stevens County",
          "is more than twice that with even placement in every row with :math:`w` above 0")

    here = record["clark"]
    edges, sizes = np.array(here["edges"]), np.array(here["sizes"])
    assert sizes.sum() == here["copies"] == 5_000
    small = edges[1:] < 201
    large = edges[:-1] > 1_200
    assert sizes[~small & ~large].sum() == 0 and not sizes[edges[1:] > 3_200].any()
    assert 0.64 < sizes[small].sum() / 5_000 < 0.68
    assert f"{sizes[0] / 5_000:.0%} of all ended with the first case" in page
    rows = {(row["within"], row["r0"]): row for row in here["rows"]}
    gaps = [1 - rows[w, 15.0]["large_mean"] / rows[w, 15.0]["large_theory"] for w in (0.25, 0.5, 0.75)]
    _says(page,
          f"gives {rows[0.0, 15.0]['large_theory']:,.0f} cases, and the simulated large outbreaks "
          f"have {rows[0.0, 15.0]['large_mean']:,.0f} on average",
          "by {:.0%} for :math:`w = 0.25`, {:.0%} for 0.5 and {:.0%} for 0.75".format(*gaps),
          f"{rows[0.5, 12.0]['large']:.0%} of the outbreaks in Clark County become large and the mean "
          f"is {rows[0.5, 12.0]['mean']:.0f} cases; with 18 it is {rows[0.5, 18.0]['large']:.0%} and "
          f"{rows[0.5, 18.0]['mean']:,.0f} cases")

    doses = {(row["doses"], row["how"]): row["mean"] for row in record["doses"]["rows"]
             if row["within"] == 0.5}
    pairs = {row["within"]: [r["mean"] for r in record["doses"]["rows"]
                             if (r["within"], r["doses"]) == (row["within"], 500)]
             for row in record["doses"]["rows"]}
    _says(page,
          f"from {doses[0, 'random']:.0f} cases to {doses[500, 'random']:.0f} if they reach exempt "
          f"pupils anywhere, and to {doses[500, 'lowest']:.0f} if",
          f"some of the {clark['exempt']:,} exempt pupils",
          f"With 1,000 vaccinations it is {doses[1_000, 'random']:.0f} and "
          f"{doses[1_000, 'lowest']:.0f} cases",
          f"({doses[2_000, 'random']:.1f} and {doses[2_000, 'lowest']:.1f})",
          "the means are {:.0f} and {:.0f} cases with :math:`w = 0`, ".format(*pairs[0.0])
          + "{:.0f} and {:.0f} with 0.25 and ".format(*pairs[0.25])
          + "{:.0f} and {:.0f} with 0.75".format(*pairs[0.75]),
          "in about six hours")
    assert 5.5 < record["seconds"] / 3_600 < 6.5


def test_the_long_ties_page_quotes_its_record():
    page, record = _page("long_ties"), _record("long_ties")
    _full_run(record)
    exact, noisy, _ = record["short"]["rows"]
    assert exact["time"] == exact["theory"] == 499
    assert (noisy["n"], noisy["q"], noisy["towns"]) == (1_000, 0.1, 100)
    early = record["early"]
    assert (early["n"], early["towns"], early["q"], early["low"], early["high"]) == (
        1_000_000, 20, 0.01, 50, 500)
    assert (record["theory"]["early"], record["theory"]["slope"]) == pytest.approx(
        (ties.EARLY, ties.SLOPE))
    grown = {row["n"]: row for row in record["scaling"]["rows"] if row["single"] == "any"}
    scaled = {n: row["q"] * row["time"] for n, row in grown.items()}
    assert {row["q"] for row in grown.values()} == {0.001} and max(grown) == 10_000_000
    _says(page,
          f"it takes {noisy['time']:.1f} steps on average, against {noisy['theory']:.1f}",
          f":math:`e^{{{early['rate']:.4f}}}` per step", f":math:`{1 + early['q'] * ties.EARLY:.4f} = e^{{{early['rate_theory']:.4f}}}` in theory",
          f"{ties.EARLY:.2f}\\,q", f"{ties.LATE:.2f}}}", f"= {ties.SLOPE:.2f} \\log n",
          f"rises from {scaled[10_000]:.2f} for 10,000 people to {scaled[10_000_000]:.2f} for "
          f"10,000,000, by {scaled[10_000_000] - scaled[10_000]:.1f} where the formula gives "
          f"{ties.SLOPE * math.log(1_000):.1f}")
    assert 2 < scaled[10_000_000] / scaled[10_000] < 2.2
    assert all(row["towns"] >= 5 for row in grown.values())
    error = {n: row["q"] * row["time_se"] for n, row in grown.items()}
    sizes = np.array([n for n in grown if n >= 10_000])
    weight = np.array([1 / error[n] ** 2 for n in sizes])
    x, y = np.log(sizes), np.array([scaled[n] for n in sizes])
    x = x - np.average(x, weights=weight)
    _says(page,
          f"The standard error of this rise is {math.hypot(error[10_000], error[10_000_000]):.1f}",
          f"gives a slope of {(weight * x * y).sum() / (weight * x**2).sum():.2f} with a standard "
          f"error of {(weight * x**2).sum() ** -0.5:.2f}, against {ties.SLOPE:.2f}")

    short, fast, slow = record["example"]["curves"]
    assert (record["example"]["n"], short["network"], fast["q"], slow["q"], slow["towns"]) == (
        100_000, "short", 0.001, 0.0001, 20)
    ninety = [np.interp(0.9, curve["share"], curve["when"]) for curve in (short, slow)]
    assert 49_900 < short["time"] < 50_000
    _says(page, f"the mean of 20 towns is about {round(slow['time'], -2):,.0f} steps, against about 50,000",
          f"have adopted after about {round(ninety[1], -2):,.0f} steps over long ties on average, and "
          f"after {round(ninety[0], -3):,.0f} over short ones")

    large = [row for n, row in grown.items() if 10_000 <= n <= 1_000_000]
    gaps = [row["q"] * row["time"] - ties.SLOPE * math.log(row["n"]) for row in large]
    constant = np.average(gaps, weights=[1 / (row["q"] * row["time_se"]) ** 2 for row in large])
    assert f"The constant is {constant:.2f}" in page
    assert (round(2 * ties.SLOPE, 2), round(-2 * constant, 1)) == (1.94, 6.5)
    star = {(row["single"], row["n"]): row["q_star"] for row in record["crossing"]["rows"]}
    law = {n: 2 * (ties.SLOPE * math.log(n) + constant) / n for _, n in star}
    printed = {n: (1.94 * math.log(n) - 6.5) / n for n in law}
    for formula in (law, printed):
        assert max(abs(star["any", n] / formula[n] - 1) for n in law if n >= 3_000) < 0.04
    assert "is within 4% of the formula" in page
    assert 6_350 < 1 / star["any", 100_000] < 6_450 and "in one of about 6,400 steps" in page
    stricter = [star["ring", n] * math.sqrt(n) for n in law if n >= 1_000]
    _says(page,
          f"{star['any', 3_000]:.4f} for 3,000 people, {star['any', 10_000]:.4f} for 10,000 and "
          f"{star['any', 100_000]:.5f} for 100,000",
          f"from {star['any', 300] * math.sqrt(300):.2f} for 300 people to "
          f"{star['any', 10_000] * 100:.2f} for 10,000 and "
          f"{star['any', 100_000] * math.sqrt(100_000):.2g} for 100,000",
          f"between :math:`q^* \\sqrt{{n}} = {min(stricter):.2f}` and {max(stricter):.2f} from 1,000 to",
          "in about six hours")
    assert 5.5 < record["seconds"] / 3_600 < 6.5
    ring = [row["q"] * row["time"] / math.sqrt(row["n"]) for row in record["scaling"]["rows"]
            if row["single"] == "ring" and row["n"] >= 3_000]
    assert 0.6 < min(ring) and max(ring) < 0.63 and "is about :math:`0.62 \\sqrt{n}/q`" in page
