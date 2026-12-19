"""The draws of ``self.rng`` in a GPU run that CuPy's ``Generator`` lacks.

:class:`ambr.gpu.DeviceRNG` builds them from the methods CuPy has.
``OnlyCuPyMethods`` runs the same code on NumPy without the methods that CuPy
lacks.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import gpu as gpu_backend
from ambr.gpu import GPU_AVAILABLE, DeviceRNG, make_device_rng, make_keyed_device_rng, to_host

needs_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="requires CuPy and a CUDA device")


class OnlyCuPyMethods:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        for name in ("random", "integers", "standard_normal", "standard_gamma", "chisquare", "poisson"):
            setattr(self, name, getattr(rng, name))
        for name in ("standard_gamma", "chisquare", "poisson"):
            setattr(self, name, self._strict(getattr(rng, name)))

    @staticmethod
    def _strict(draw):
        def strict(parameter, size=None):  # CuPy takes no NumPy scalars
            if type(parameter) not in (int, float) and type(parameter) is not np.ndarray:
                raise TypeError(f"cupy.ndarray or a scalar is required, not {type(parameter).__name__}")
            return draw(parameter, size)
        return strict


@pytest.fixture(params=["emulated", pytest.param("cuda", marks=needs_gpu)])
def device_rng(request, monkeypatch):
    if request.param == "cuda":
        return make_device_rng
    monkeypatch.setattr(gpu_backend, "_cp", np)
    monkeypatch.setattr(gpu_backend, "GPU_AVAILABLE", False)
    return lambda seed: DeviceRNG(OnlyCuPyMethods(seed))


@pytest.fixture(params=["device", "keyed"])
def make_rng(request, device_rng):
    if request.param == "device":
        return device_rng
    return lambda seed: make_keyed_device_rng(seed, xp=np)


def test_choice_without_replacement_draws_distinct_items(make_rng):
    pool = np.arange(100, 150)
    rng = make_rng(1)
    some = to_host(rng.choice(pool, size=20, replace=False))
    assert len(set(some.tolist())) == 20 and set(some.tolist()) <= set(pool.tolist())
    assert sorted(to_host(rng.choice(pool, size=50, replace=False)).tolist()) == pool.tolist()
    assert to_host(rng.choice(pool, size=0, replace=False)).tolist() == []
    with pytest.raises(ValueError, match="51 unique items from 50"):
        rng.choice(pool, size=51, replace=False)


def test_choice_without_replacement_picks_every_item_equally_often(device_rng):
    rng = device_rng(2)
    counts = np.zeros(5)
    for _ in range(2_000):
        counts[to_host(rng.choice(5, size=2, replace=False))] += 1
    # Each item is in 2 of 5 draws; the standard deviation of a count is 22.
    assert np.abs(counts - 800).max() < 110


@pytest.mark.parametrize("a", [10, np.int64(10), np.array(10)])
def test_an_integer_stands_for_its_range(make_rng, a):
    drawn = to_host(make_rng(3).choice(a, size=1_000))
    assert sorted(set(drawn.tolist())) == list(range(10))
    same = to_host(make_rng(3).choice(np.arange(10), size=1_000))
    assert drawn.tolist() == same.tolist()
    assert sorted(to_host(make_rng(3).choice(a, size=10, replace=False)).tolist()) == list(range(10))
    assert int(make_rng(3).choice(a)) == int(make_rng(3).choice(np.arange(10)))


def test_an_integer_pool_is_not_allocated(make_rng):
    drawn = to_host(make_rng(4).choice(10**15, size=3))
    assert drawn.shape == (3,) and 0 <= drawn.min() and drawn.max() < 10**15


@pytest.mark.parametrize("a", [0, -1, [], 2.5])
def test_choice_rejects_an_empty_or_fractional_pool(make_rng, a):
    with pytest.raises(ValueError, match="choice requires"):
        make_rng(5).choice(a, size=1)


@pytest.mark.parametrize("a", [0, [], np.empty((0, 2))])
@pytest.mark.parametrize("replace", [True, False])
def test_no_items_can_be_drawn_from_an_empty_pool(make_rng, a, replace):
    none = to_host(make_rng(5).choice(a, size=0, replace=replace))
    assert none.shape == np.random.default_rng(5).choice(a, size=0, replace=replace).shape


def test_choice_takes_rows_of_a_matrix(make_rng):
    cells = np.arange(12).reshape(6, 2)
    rows = to_host(make_rng(6).choice(cells, size=6, replace=False))
    assert sorted(rows.tolist()) == cells.tolist()
    assert {tuple(row) for row in to_host(make_rng(6).choice(cells, size=50)).tolist()} <= {
        tuple(row) for row in cells.tolist()
    }


def test_permutation(device_rng):
    order = to_host(device_rng(7).permutation(1_000))
    assert sorted(order.tolist()) == list(range(1_000)) and order.tolist() != list(range(1_000))
    values = np.arange(1_000) * 2
    assert to_host(device_rng(7).permutation(values)).tolist() == values[order].tolist()
    assert values.tolist() == (np.arange(1_000) * 2).tolist()
    cells = np.arange(12).reshape(6, 2)
    assert sorted(to_host(device_rng(7).permutation(cells)).tolist()) == cells.tolist()
    assert to_host(device_rng(7).permutation(0)).tolist() == []


def test_the_seed_fixes_the_draws(device_rng):
    def draws(seed):
        rng = device_rng(seed)
        return [to_host(x).tolist() for x in (
            rng.permutation(50), rng.choice(50, size=9, replace=False), rng.choice(50, size=9))]

    assert draws(8) == draws(8) != draws(9)


@needs_gpu
def test_a_gpu_run_samples_without_replacement():
    class Outbreak(am.Model):
        def setup(self):
            self.add_agents(1_000, infected=0, place=self.rng.permutation(1_000))
            first = self.rng.choice(1_000, size=10, replace=False)
            self.agents.at[self.agents.ids.to_numpy()[to_host(first)]].infected = 1

        def step_vectorized(self):
            self.agents.place = self.rng.permutation(self.agents.array("place"))

    agents = Outbreak({"steps": 3, "seed": 1, "show_progress": False}).gpu().run().agents
    assert agents["infected"].sum() == 10
    assert sorted(agents["place"].to_list()) == list(range(1_000))


# --- draws that CuPy's generator lacks ----------------------------------------

DRAWS = [
    ("normal", (3.0, 2.0)),
    ("lognormal", (0.5, 0.75)),
    ("laplace", (1.0, 2.0)),
    ("logistic", (-1.0, 0.5)),
    ("gumbel", (2.0, 3.0)),
    ("rayleigh", (2.0,)),
    ("weibull", (1.7,)),
    ("pareto", (3.5,)),
    ("triangular", (-1.0, 0.0, 3.0)),
    ("standard_t", (6.0,)),
    ("standard_cauchy", ()),
    ("negative_binomial", (0.6, 0.2)),
]
POINTS = np.array([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])


@pytest.mark.parametrize("name, args", DRAWS, ids=[name for name, _ in DRAWS])
def test_draws_follow_numpys_distribution(device_rng, name, args):
    drawn = to_host(getattr(device_rng(11), name)(*args, size=400_000))
    assert drawn.shape == (400_000,) and np.isfinite(drawn).all()
    expected = getattr(np.random.default_rng(99), name)(*args, size=400_000)
    assert drawn.dtype == expected.dtype
    # The share of draws up to a point has a standard deviation of at most
    # 0.0008, so two samples differ by less than 0.0045 at each point.
    for point in np.quantile(expected, POINTS):
        assert abs((drawn <= point).mean() - (expected <= point).mean()) < 0.0045


@pytest.mark.parametrize("name, args", DRAWS, ids=[name for name, _ in DRAWS])
def test_draws_take_one_parameter_per_agent(device_rng, name, args):
    if not args:
        pytest.skip("takes no parameters")
    draw = getattr(device_rng(12), name)
    columns = [np.full(5, value) for value in args]
    assert draw(*columns).shape == (5,)
    assert np.shape(draw(*args)) == ()
    assert draw(*columns, size=(3, 5)).shape == (3, 5)
    for size in (1, 4):
        with pytest.raises(ValueError, match="does not fit|cannot be broadcast"):
            draw(*columns, size=size)


def test_parameters_shift_and_scale_each_draw(device_rng):
    loc, scale = np.array([0.0, 100.0, -50.0]), np.array([1.0, 0.0, 2.0])
    drawn = to_host(device_rng(13).normal(loc, scale, size=(20_000, 3)))
    assert np.allclose(drawn.mean(axis=0), loc, atol=0.08)
    assert np.allclose(drawn.std(axis=0), scale, atol=0.05)


@pytest.mark.parametrize("name, args, message", [
    ("normal", (0.0, -1.0), "scale must not be negative"),
    ("normal", (0.0, [1.0, -1.0]), "scale must not be negative"),
    ("lognormal", (0.0, -1.0), "sigma must not be negative"),
    ("pareto", (0.0,), "a must be positive"),
    ("standard_t", (0,), "df must be positive"),
    ("triangular", (0.0, 2.0, 1.0), "left <= mode <= right"),
    ("negative_binomial", (0, 0.5), "n must be positive"),
    ("negative_binomial", (1, 1.5), "p must be in"),
])
def test_impossible_parameters_raise(device_rng, name, args, message):
    with pytest.raises(ValueError, match=message):
        getattr(device_rng(14), name)(*args, size=2)


def test_small_integer_parameters_do_not_overflow(device_rng):
    """``right - left`` is 200 here, which Int8 cannot hold."""
    left, mode, right = (np.full(5_000, value, dtype=np.int8) for value in (-100, 0, 100))
    drawn = to_host(device_rng(14).triangular(left, mode, right))
    assert -100 <= drawn.min() < -80 and 80 < drawn.max() <= 100 and abs(drawn.mean()) < 3


def test_weighted_choice(device_rng):
    p = np.array([0.5, 0.0, 0.3, 0.2, 0.0])
    drawn = to_host(device_rng(15).choice(np.arange(10, 15), size=(400, 1_000), p=p))
    assert drawn.shape == (400, 1_000)
    assert np.allclose(np.bincount(drawn.ravel() - 10, minlength=5) / 400_000, p, atol=0.005)
    assert set(drawn.ravel().tolist()) == {10, 12, 13}
    assert int(device_rng(15).choice(5, p=[0, 0, 0, 1, 0])) == 3


def test_weighted_choice_without_replacement(device_rng):
    p = np.array([0.5, 0.3, 0.2, 0.0])
    rng = device_rng(16)
    pairs = [tuple(to_host(rng.choice(4, size=2, replace=False, p=p)).tolist()) for _ in range(4_000)]
    # P(i first, j second) = p_i * p_j / (1 - p_i)
    for i in range(3):
        for j in set(range(3)) - {i}:
            assert abs(pairs.count((i, j)) / 4_000 - p[i] * p[j] / (1 - p[i])) < 0.03
    assert all(3 not in pair for pair in pairs)
    with pytest.raises(ValueError, match="fewer than 4 items"):
        rng.choice(4, size=4, replace=False, p=p)


@pytest.mark.parametrize("p, message", [
    ([0.5, 0.5], "p has shape"), ([0.5, 0.6, -0.1], "non-negative"),
    ([0.5, 0.4, 0.2], "sum to 1.1"), ([0.5, np.nan, 0.5], "non-negative"),
])
def test_choice_rejects_wrong_probabilities(device_rng, p, message):
    with pytest.raises(ValueError, match=message):
        device_rng(17).choice(3, size=2, p=p)


def test_choice_accepts_single_precision_probabilities(device_rng):
    p = np.random.default_rng(0).random(10_000).astype(np.float32)
    assert device_rng(17).choice(10_000, size=3, p=p / p.sum()).shape == (3,)


def test_shuffle_works_in_place(device_rng):
    rng = device_rng(18)
    device = gpu_backend._cp.arange(1_000)
    host, items = np.arange(1_000), list(range(1_000))
    for x in (device, host, items):
        assert rng.shuffle(x) is None
        shuffled = to_host(x).tolist()
        assert sorted(shuffled) == list(range(1_000)) != shuffled
    cells = gpu_backend._cp.arange(12).reshape(3, 4)
    rng.shuffle(cells, axis=1)
    assert (np.diff(to_host(cells), axis=0) == 4).all()
    with pytest.raises(TypeError, match="not on tuple"):
        rng.shuffle((1, 2, 3))


def test_permuted_shuffles_each_row_on_its_own(device_rng):
    rows = np.tile(np.arange(50), (40, 1))
    shuffled = to_host(device_rng(19).permuted(rows, axis=1))
    assert (np.sort(shuffled, axis=1) == rows).all()
    assert len({tuple(row) for row in shuffled.tolist()}) == 40
    mixed = to_host(device_rng(19).permuted(rows))
    assert sorted(mixed.ravel().tolist()) == sorted(rows.ravel().tolist())
    out = gpu_backend._cp.empty((40, 50), dtype=rows.dtype)
    assert device_rng(19).permuted(rows, axis=1, out=out) is out
    assert to_host(out).tolist() == shuffled.tolist()
    host = np.empty((40, 50), dtype=rows.dtype)
    assert device_rng(19).permuted(rows, axis=1, out=host) is host
    assert host.tolist() == shuffled.tolist()


@pytest.mark.parametrize("number", [np.float64, np.float32, np.int64])
def test_the_parameters_may_be_numpy_scalars(device_rng, number):
    for name, *parameters in (("standard_t", 5), ("negative_binomial", 2, 1), ("normal", 1, 2), ("weibull", 3),
                              ("triangular", 0, 1, 2)):
        mine = getattr(device_rng(5), name)(*map(number, parameters), size=4)
        assert to_host(mine).tolist() == to_host(getattr(device_rng(5), name)(*parameters, size=4)).tolist()


def test_a_missing_draw_names_the_way_around(device_rng):
    with pytest.raises(AttributeError, match=r"no 'zipf' in a GPU run.*self\.host_rng\.zipf"):
        device_rng(20).zipf(2.0, size=3)
    assert not hasattr(device_rng(20), "zipf") and not hasattr(device_rng(20), "no_such_draw")


def test_the_keyed_generator_has_none_of_these_draws():
    rng = make_keyed_device_rng(1, xp=np)
    for name in ("shuffle", "permuted", *(name for name, _ in DRAWS)):
        with pytest.raises(AttributeError, match=f"KeyedDeviceRNG has no attribute '{name}'"):
            getattr(rng, name)


@needs_gpu
def test_a_gpu_run_uses_the_draws_and_boolean_arrays():
    class Incomes(am.Model):
        def setup(self):
            self.add_agents(1_000, income=1.0, rich=False)

        def step_vectorized(self):
            income = self.agents.array("income") * self.rng.lognormal(0.0, 0.1, size=1_000)
            rich = self.agents.array("rich") | (income > 1.1)
            self.rng.shuffle(income)
            if self.t == 0:
                self.agents.tax = income * 0.1
            paid = self.agents.array("tax") + income
            self.agents.set(income=income, rich=rich, paid=paid)

    model = Incomes({"steps": 5, "seed": 1, "show_progress": False}).gpu()
    agents = model.run().agents
    assert agents["rich"].dtype == pl.Boolean and 0 < agents["rich"].sum() < 1_000
    assert agents["income"].n_unique() == 1_000
    assert np.allclose(agents["paid"], agents["tax"] + agents["income"])
    again = Incomes({"steps": 5, "seed": 1, "show_progress": False}).gpu().run().agents
    assert again.equals(agents)


@needs_gpu
def test_only_the_arrays_of_all_agents_move_to_the_device():
    class Herd(am.Model):
        def setup(self):
            self.add_agents(4, energy=1.0)
            self.some = am.AgentList(self, 2, am.Agent)

        def step_vectorized(self):
            self.agents.tax = np.arange(len(self.agents)) * 1.0
            assert not isinstance(self.agents.array("tax"), np.ndarray)
            assert isinstance(self.some.array("tax"), np.ndarray)
            self.agents.waited = pl.Series([dt.timedelta(days=1)] * len(self.agents))
            assert self.agents.array("waited").dtype.kind == "m"

    Herd({"steps": 1, "seed": 1, "show_progress": False}).gpu().run()
