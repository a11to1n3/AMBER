"""Creating agents: ``Agent.__init__`` and ``Model.add_agents(..., agent_class=)``.

``Agent.__init__`` writes ``model``, ``id`` and ``p`` into the instance dict
when the class defines none of them, as ``BaseAgent.__init__`` does through
``Agent.__setattr__``. ``add_agents`` turns the attributes each agent has
after its ``setup()`` into columns, and pauses the cyclic garbage collector
while it creates the agents.
"""

import gc
from types import SimpleNamespace

import polars as pl
import pytest

import ambr as am
from ambr import agent as agent_module
from ambr import base
from ambr.agent import _Column, _held_columns, id_assignments, instance_changes
from ambr.base import AttrDict, BaseAgent, instance_dict

N = 12


def make_model(**params):
    class Model(am.Model):
        def setup(self):
            pass

    model = Model({"seed": 1, "show_progress": False, **params})
    model.setup()
    return model


def frame(model):
    """The agent table as it stands, without flushing queued writes."""
    return model.population.data


# --- Agent.__init__ ---


class Fast(am.Agent):
    pass


class Traced(am.Agent):
    """Writes go through a subclass __setattr__, so __init__ takes the exact path."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)


class PresetFast(am.Agent):
    def __init__(self, model, agent_id):
        self.p = "preset"
        super().__init__(model, agent_id)


class PresetTraced(Traced):
    def __init__(self, model, agent_id):
        self.p = "preset"
        super().__init__(model, agent_id)


def counts():
    return id_assignments(), instance_changes()


def made(cls, model, agent_id):
    """The new agent's instance dict and how far it moved the change counts."""
    before = counts()
    agent = cls(model, agent_id)
    after = counts()
    return dict(instance_dict(agent)), (after[0] - before[0], after[1] - before[1])


@pytest.mark.parametrize("fast, traced", [(Fast, Traced), (PresetFast, PresetTraced)])
def test_an_agent_gets_what_writes_through_setattr_give(fast, traced):
    model = make_model(n=3)
    assert made(fast, model, 7) == made(traced, model, 7)


def test_the_counts_move_as_three_new_attributes_do():
    model = make_model()
    attrs, moved = made(Fast, model, 3)
    assert attrs == {"model": model, "id": 3, "p": model.p}
    assert moved == (1, 3)
    # The subclass's own write of p counts once; replacing it counts nothing.
    attrs, moved = made(PresetFast, model, 3)
    assert attrs["p"] is model.p
    assert moved == (1, 3)


def test_an_agent_without_a_model_gets_empty_parameters():
    agent = Fast(None, 5)
    assert type(agent.p) is AttrDict and agent.p == {}
    assert agent.id == 5 and agent.model is None


class Seen(am.Agent):
    def __setattr__(self, name, value):
        instance_dict(self).setdefault("_seen", []).append(name)
        super().__setattr__(name, value)


def test_a_class_with_its_own_setattr_sees_the_three_writes():
    agent = Seen(make_model(), 1)
    assert agent._seen == ["model", "id", "p"]


class Recorded(am.Agent):
    """Defines ``p`` as a property, so its setter must see the write."""

    @property
    def p(self):
        return instance_dict(self)["_p"]

    @p.setter
    def p(self, value):
        instance_dict(self)["_p"] = ("set", value)


class IdProperty(am.Agent):
    @property
    def id(self):
        return instance_dict(self)["_id"]

    @id.setter
    def id(self, value):
        instance_dict(self)["_id"] = value * 10


class ModelProperty(am.Agent):
    @property
    def model(self):
        return instance_dict(self)["_model"]

    @model.setter
    def model(self, value):
        instance_dict(self)["_model"] = value


def test_a_class_that_defines_model_id_or_p_gets_its_setters_called():
    model = make_model(n=1)
    assert Recorded(model, 1).p == ("set", model.p)
    assert IdProperty(model, 2).id == 20
    assert ModelProperty(model, 3).model is model
    assert "model" not in instance_dict(ModelProperty(model, 3))


class ClassId(am.Agent):
    id = -1


def test_a_class_value_of_a_protected_name_is_hidden_by_the_instance_value():
    model = make_model()
    before = counts()
    agent = ClassId(model, 4)
    assert agent.id == 4 and instance_dict(agent)["id"] == 4
    assert counts()[0] == before[0] + 1


class Saver(am.Agent):
    def setup(self):
        self.wealth = 1.0

    def step(self):
        if self.id == 0:
            self.model.swept = base._active_sweep is not None
            Saver(self.model, 10_000)
            self.model.ended = base._active_sweep is None and not _held_columns
        self.wealth = self.wealth * 0.5


def test_making_an_agent_while_a_sweep_runs_ends_the_sweep(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    monkeypatch.setattr("ambr.sequences.try_batch", lambda agents, name: 0)

    class Model(am.Model):
        def setup(self):
            self.add_agents(80, agent_class=Saver)

        def step(self):
            self.agents.step()

    model = Model({"steps": 2, "seed": 1, "show_progress": False})
    results = model.run()
    assert model.swept and model.ended
    assert results["agents"]["wealth"].to_list() == [0.25] * 80
    assert type(Saver.__dict__["wealth"]) is _Column


# --- add_agents(..., agent_class=) ---


class Rich(am.Agent):
    def setup(self):
        self.wealth = self.id * 2.0
        self.tag = f"a{self.id}"


def test_setup_attributes_become_columns_in_agent_order():
    model = make_model()
    model.add_agents(N, agent_class=Rich)
    data = frame(model)
    assert data.columns == ["id", "step", "wealth", "tag"]
    assert data["wealth"].to_list() == [i * 2.0 for i in range(N)]
    assert data["tag"].to_list() == [f"a{i}" for i in range(N)]
    assert [a.id for a in model.agents] == list(range(N))
    assert model.agents.agent_type is Rich


def test_a_second_call_continues_the_ids_and_the_columns():
    model = make_model()
    model.add_agents(3, agent_class=Rich)
    model.add_agents(2, agent_class=Rich)
    assert frame(model)["id"].to_list() == [0, 1, 2, 3, 4]
    assert frame(model)["wealth"].to_list() == [0.0, 2.0, 4.0, 6.0, 8.0]


class Swapped(am.Agent):
    def setup(self):
        if self.id % 2:
            self.b = self.id + 0.5
            self.a = self.id
        else:
            self.a = self.id
            self.b = self.id + 0.5


def test_agents_that_set_attributes_in_another_order_fill_the_first_agents_columns():
    model = make_model()
    model.add_agents(N, agent_class=Swapped)
    assert frame(model).columns == ["id", "step", "a", "b"]
    assert frame(model)["a"].to_list() == list(range(N))
    assert frame(model)["b"].to_list() == [i + 0.5 for i in range(N)]


class Private(am.Agent):
    def setup(self):
        self.x = float(self.id)
        if self.id % 3 == 1:
            self._cache = [self.id]


class PrivateFirst(Private):
    def setup(self):
        if self.id == 0:
            self._cache = []
        self.x = float(self.id)


@pytest.mark.parametrize("cls", [Private, PrivateFirst])
def test_private_attributes_on_some_agents_leave_the_columns_alone(cls):
    model = make_model()
    model.add_agents(N, agent_class=cls)
    assert frame(model).columns == ["id", "step", "x"]
    assert frame(model)["x"].to_list() == [float(i) for i in range(N)]


class Partial(am.Agent):
    def setup(self):
        self.x = 1.0
        if self.id % 2:
            self.y = 2.0


class Late(am.Agent):
    """Agent 0 gets ``y`` only from the later agents' setup()."""

    def setup(self):
        self.x = 1.0
        made = self.model.made
        if made:
            self.y = 2.0
            made[0].y = 2.0
        made.append(self)


def test_an_attribute_that_only_some_agents_set_is_null_for_the_others():
    model = make_model()
    model.add_agents(N, agent_class=Partial)
    assert frame(model).columns == ["id", "step", "x", "y"]
    assert frame(model)["x"].to_list() == [1.0] * N
    assert frame(model)["y"].to_list() == [2.0 if i % 2 else None for i in range(N)]
    assert [agent.y for agent in model.agents] == [2.0 if i % 2 else None for i in range(N)]


def test_an_attribute_that_a_later_setup_gives_an_agent_is_queued_for_it():
    model = make_model()
    model.made = []
    model.add_agents(N, agent_class=Late)
    # Agent 0 had no ``y`` after its own setup(); the later write is queued.
    assert frame(model)["y"].to_list() == [None] + [2.0] * (N - 1)
    assert model._pending_writes["y"][0] == 2.0
    assert model.agents_df["y"].to_list() == [2.0] * N


class Neighbor(am.Agent):
    def setup(self):
        self.wealth = 1.0
        made = self.model.made
        if made:
            made[-1].wealth = 5.0
        made.append(self)


def test_the_columns_hold_each_agents_values_after_its_own_setup():
    model = make_model()
    model.made = []
    model.add_agents(N, agent_class=Neighbor)
    # The table keeps what each setup() left; the later write is queued.
    assert frame(model)["wealth"].to_list() == [1.0] * N
    assert model._pending_writes["wealth"] == {**{i: 5.0 for i in range(N - 1)}, N - 1: 1.0}
    assert model.agents_df["wealth"].to_list() == [5.0] * (N - 1) + [1.0]
    assert [a.wealth for a in model.agents] == [5.0] * (N - 1) + [1.0]


class Counting(am.Agent):
    def setup(self):
        self.before = len(self.model.agents)


def test_each_setup_sees_the_agents_made_before_it():
    model = make_model()
    model.add_agents(N, agent_class=Counting)
    assert frame(model)["before"].to_list() == list(range(N))


# --- a setup() that reads the table or makes agents ---


def _create(model, how, n, cls):
    if how == "list":
        return list(am.AgentList(model, n, cls))
    return list(model.add_agents(n, agent_class=cls))


class Reader(am.Agent):
    def setup(self):
        self.w = 10 + self.id
        assert self.model.agents_df is not None
        if getattr(self.model, "fails", False) and self.id == 2:
            raise RuntimeError("no setup for agent 2")


@pytest.mark.parametrize("how", ["list", "add_agents"])
def test_a_setup_that_reads_the_table_leaves_one_row_per_agent(how):
    model = make_model()
    agents = _create(model, how, 3, Reader)
    more = _create(model, how, 2, Reader)
    assert [agent.id for agent in agents + more] == [0, 1, 2, 3, 4]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3, 4]
    assert model.agents_df["step"].to_list() == [0] * 5
    assert model.agents_df["w"].to_list() == [10, 11, 12, 13, 14]
    agents[0].w = 99
    assert model.agents_df["w"].to_list() == [99, 11, 12, 13, 14]


@pytest.mark.parametrize("how", ["list", "add_agents"])
def test_a_setup_that_reads_the_table_and_raises_leaves_no_row(how):
    model = make_model()
    model.fails = True
    with pytest.raises(RuntimeError, match="no setup for agent 2"):
        _create(model, how, 3, Reader)
    assert model.agents_df.height == 0
    assert len(model.agents) == 0
    model.fails = False
    agents = _create(model, how, 2, Reader)
    assert [agent.id for agent in agents] == [0, 1]
    assert model.agents_df["id"].to_list() == [0, 1]


class Member(am.Agent):
    def setup(self):
        self.age = self.id


@pytest.mark.parametrize("how", ["list", "add_agents"])
@pytest.mark.parametrize("earlier", [0, 2])
def test_agents_that_a_setup_makes_have_ids_of_their_own(how, earlier):
    class House(am.Agent):
        def setup(self):
            self.rooms = 2
            self._members = _create(self.model, how, 3, Member)

    model = make_model()
    if earlier:
        _create(model, how, earlier, Member)
    houses = _create(model, how, 2, House)
    members = [member for house in houses for member in house._members]
    assert [house.id for house in houses] == [earlier, earlier + 1]
    assert [member.id for member in members] == list(range(earlier + 2, earlier + 8))
    assert sorted(model.agents_df["id"].to_list()) == list(range(earlier + 8))
    rows = {row["id"]: row for row in model.agents_df.iter_rows(named=True)}
    assert [rows[house.id]["rooms"] for house in houses] == [2, 2]
    assert [rows[member.id]["age"] for member in members] == [member.id for member in members]
    members[0].age = 50
    houses[0].rooms = 3
    rows = {row["id"]: row for row in model.agents_df.iter_rows(named=True)}
    assert rows[members[0].id]["age"] == 50 and rows[houses[0].id]["rooms"] == 3
    assert [agent.id for agent in _create(model, how, 1, Member)] == [earlier + 8]


def test_ids_after_a_new_table_follow_the_table():
    model = make_model()
    model.add_agents(5, agent_class=Member)
    model.agents = am.AgentList(model)
    model.agents_df = pl.DataFrame({"id": [0, 1], "age": [3, 4]})
    assert model.add_agents(1, agent_class=Member).ids.to_list() == [2]


def test_explicit_initial_values_win_over_setup_values():
    model = make_model()
    model.add_agents(N, agent_class=Rich, wealth=pl.Series([7.0] * N))
    assert frame(model)["wealth"].to_list() == [7.0] * N
    assert "wealth" not in model._pending_writes
    assert model.agents_df["wealth"].to_list() == [7.0] * N
    assert model.agents_df["tag"].to_list() == [f"a{i}" for i in range(N)]


class SyncedDict(am.Agent):
    """Overrides the ``__dict__`` property, so add_agents must call it."""

    def setup(self):
        self.x = 1.0

    @property
    def __dict__(self):
        attrs = instance_dict(self)
        attrs["via_vars"] = True
        return attrs


class Mixin:
    pass


class MixedFirst(Mixin, am.Agent):
    def setup(self):
        self.x = 2.0


class Bare(BaseAgent):
    def setup(self):
        self.x = 3.0


class Duck:
    def __init__(self, model, agent_id):
        self.model = model
        self.id = agent_id

    def setup(self):
        self.x = 4.0


@pytest.mark.parametrize("cls, columns", [
    (SyncedDict, {"x": 1.0, "via_vars": True}),
    (MixedFirst, {"x": 2.0}),
    (Bare, {"x": 3.0}),
    (Duck, {"x": 4.0}),
])
def test_attributes_are_read_as_vars_reads_them(cls, columns):
    model = make_model()
    model.add_agents(N, agent_class=cls)
    data = frame(model)
    assert data.columns == ["id", "step", *columns]
    for name, value in columns.items():
        assert data[name].to_list() == [value] * N


def test_a_gpu_run_reads_attributes_through_the_syncing_property(monkeypatch):
    model = make_model()
    execution = SimpleNamespace(
        config=SimpleNamespace(device="gpu"), tracked_agents=False,
        memory_columns={}, dirty_columns=set(), exposed_frame=None, agent_writes={},
    )
    monkeypatch.setitem(model.__dict__, "_execution", execution)
    monkeypatch.setattr("ambr.model.refresh_tracked_device_columns", lambda model: None)
    synced = []
    monkeypatch.setattr(agent_module, "sync_agent_writes", synced.append)
    model.add_agents(N, agent_class=Rich)
    assert len(synced) == N and all(m is model for m in synced)
    assert frame(model)["wealth"].to_list() == [i * 2.0 for i in range(N)]


def test_no_gpu_run_reads_attributes_without_syncing(monkeypatch):
    model = make_model()
    synced = []
    monkeypatch.setattr(agent_module, "sync_agent_writes", synced.append)
    model.add_agents(N, agent_class=Rich)
    assert synced == []


class Watching(am.Agent):
    def setup(self):
        self.collecting = gc.isenabled()
        if self.id == self.model.p.get("fail_at", -1):
            raise RuntimeError("setup failed")


def test_the_collector_is_paused_while_agents_are_made_and_back_on_after():
    model = make_model()
    assert gc.isenabled()
    model.add_agents(N, agent_class=Watching)
    assert gc.isenabled()
    assert frame(model)["collecting"].to_list() == [False] * N


def test_the_collector_is_back_on_after_a_setup_raises():
    model = make_model(fail_at=3)
    with pytest.raises(RuntimeError, match="setup failed"):
        model.add_agents(N, agent_class=Watching)
    assert gc.isenabled()


def test_a_collector_turned_off_before_stays_off():
    model = make_model()
    gc.disable()
    try:
        model.add_agents(N, agent_class=Watching)
        assert not gc.isenabled()
    finally:
        gc.enable()
