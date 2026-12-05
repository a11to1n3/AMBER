"""Phase 3: unified collection (OOP + vectorized) and state read/write façades.

`model.agents` is one collection: `add_agents(n, agent_class=...)` tracks the
objects, you can iterate / `random.choice` / `by_id` them (no hand-rolled
`agent_objects_list`), and `numpy`/`set`/`borrow`/`commit`/`frame` cover bulk
state I/O without the repeated `.to_numpy()` + per-column-assign boilerplate.
"""

import random

import numpy as np
import polars as pl
import pytest

import ambr as am


class _Walker(am.Agent):
    def setup(self):
        self.x = 0


def test_add_agents_with_agent_class_tracks_objects():
    m = am.Model({"show_progress": False})
    m.add_agents(5, agent_class=_Walker)
    assert len(m.agents) == 5
    assert all(isinstance(a, am.Agent) for a in m.agents)
    a = random.Random(0).choice(m.agents)          # iterate/choose without a hand-rolled list
    assert a in m.agents
    assert m.agents.by_id(a.id) is a               # id -> object lookup


def test_numpy_and_set_roundtrip():
    m = am.Model({"show_progress": False})
    m.add_agents(4, x=np.arange(4, dtype=float), y=np.zeros(4))
    x, y = m.agents.numpy("x", "y")
    assert x.tolist() == [0, 1, 2, 3]
    m.agents.set(x=x + 1.0, y=y + 10.0)            # one call, two columns
    assert m.agents.frame["x"].to_list() == [1, 2, 3, 4]
    assert m.agents.frame["y"].to_list() == [10, 10, 10, 10]


def test_numpy_single_column_returns_array():
    m = am.Model({"show_progress": False})
    m.add_agents(3, w=np.array([5, 6, 7]))
    w = m.agents.numpy("w")
    assert isinstance(w, np.ndarray) and w.tolist() == [5, 6, 7]


def test_borrow_commit_facade_matches_tensor_lane():
    m = am.Model({"show_progress": False})
    m.add_agents(4, x=np.ones(4), y=np.zeros(4))
    x, is_view = m.agents.borrow("x")
    assert x.tolist() == [1, 1, 1, 1]
    m.agents.commit(x=x + 2.0)
    assert m.agents.frame["x"].to_list() == [3, 3, 3, 3]


def test_set_on_filtered_view():
    m = am.Model({"show_progress": False})
    m.add_agents(5, x=np.arange(5, dtype=float))
    m.agents.where(pl.col("x") >= 3).set(x=99.0)
    assert m.agents.frame["x"].to_list() == [0, 1, 2, 99, 99]


def _walkers(n):
    m = am.Model({"show_progress": False})
    m.add_agents(n, agent_class=_Walker)
    return m


def _roster_changes():
    def append(m):
        m.agents.append(_Walker(m, 100))

    def deprecated_list_append(m):
        with pytest.warns(DeprecationWarning):
            m.agents.agents.append(_Walker(m, 101))

    def deprecated_list_slice(m):
        with pytest.warns(DeprecationWarning):
            objects = m.agents.agents
        objects[:] = objects[::-1]

    def deprecated_list_del(m):
        with pytest.warns(DeprecationWarning):
            del m.agents.agents[1]

    def deprecated_list_iadd(m):
        with pytest.warns(DeprecationWarning):
            objects = m.agents.agents
        objects += [_Walker(m, 102)]

    def reassign_id(m):
        m.agents[2].id = 42

    return {
        "append": append,
        "insert": lambda m: m.agents.insert(0, _Walker(m, 103)),
        "remove": lambda m: m.agents.remove(m.agents[0]),
        "pop": lambda m: m.agents.pop(1),
        "setitem": lambda m: m.agents.__setitem__(0, _Walker(m, 104)),
        "reverse": lambda m: m.agents.reverse(),
        "sort": lambda m: m.agents.sort(key=lambda a: -a.id),
        "clear": lambda m: m.agents.clear(),
        "deprecated list append": deprecated_list_append,
        "deprecated list slice": deprecated_list_slice,
        "deprecated list del": deprecated_list_del,
        "deprecated list +=": deprecated_list_iadd,
        "reassigned id": reassign_id,
    }


@pytest.mark.parametrize("change", list(_roster_changes()))
def test_ids_follow_every_change_to_the_tracked_agents(change):
    m = _walkers(4)
    assert m.agents.ids.to_list() == [a.id for a in m.agents]
    _roster_changes()[change](m)
    expected = [a.id for a in m.agents] or m.agents_df["id"].to_list()
    assert m.agents.ids.to_list() == expected


def test_ids_are_kept_between_calls_until_the_agents_change():
    m = _walkers(3)
    m.agents.ids
    cached = m.agents.__dict__["_ids_cache"][2]
    m.agents.ids
    assert m.agents.__dict__["_ids_cache"][2] is cached
    m.agents.reverse()
    m.agents.ids
    assert m.agents.__dict__["_ids_cache"][2] is not cached


def test_changing_the_returned_ids_leaves_the_next_read_unchanged():
    m = _walkers(3)
    ids = m.agents.ids
    before = ids.to_list()
    ids[0] = 99
    assert m.agents.ids.to_list() == before


def test_a_column_write_after_reordering_the_agents_follows_the_new_order():
    m = _walkers(4)
    m.agents.x = np.zeros(4)
    m.agents.reverse()
    m.agents.x = np.arange(4.0)
    assert [a.x for a in m.agents] == [0.0, 1.0, 2.0, 3.0]
    assert m.agents_df.sort("id")["x"].to_list() == [3.0, 2.0, 1.0, 0.0]
