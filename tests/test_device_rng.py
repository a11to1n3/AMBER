"""``choice`` and ``permutation`` of ``self.rng`` in a GPU run.

CuPy's ``Generator`` has neither method, so :class:`ambr.gpu.DeviceRNG` builds
them from ``random`` and ``integers``. ``OnlyCuPyMethods`` runs the same code
on NumPy without the methods that CuPy lacks.
"""

from __future__ import annotations

import numpy as np
import pytest

import ambr as am
from ambr import gpu as gpu_backend
from ambr.gpu import GPU_AVAILABLE, DeviceRNG, make_device_rng, make_keyed_device_rng, to_host

needs_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="requires CuPy and a CUDA device")


class OnlyCuPyMethods:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.random, self.integers = rng.random, rng.integers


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
