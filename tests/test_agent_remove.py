"""``agent.remove()`` takes an agent out of its model.

The agent leaves ``model.agents``, every other agent list of the model and
the agent table. A method call on the agents that is running passes over it,
and no other agent loses its turn. The object keeps its id and the values its
row had.
"""

from __future__ import annotations

import copy
import pickle

import polars as pl
import pytest

import ambr as am
from ambr import GPU_AVAILABLE
from ambr.base import Calls, SkippedAgent, running_calls

DEVICES = [
    "cpu",
    pytest.param("gpu", marks=pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")),
]


def _params(**extra):
    return {"steps": 3, "seed": 1, "show_progress": False, **extra}


def _run(model_class, device="cpu", **extra):
    model = model_class(_params(**extra))
    return model, getattr(model, device)().run()


class Sheep(am.Agent):
    def setup(self):
        self.energy = 5
        self.tags = [self.id]


class Flock(am.Model):
    def setup(self):
        self.add_agents(4, agent_class=Sheep)


def _flock(n=4):
    model = Flock(_params(n=n))
    model._ensure_setup()
    return model


# --- the list, the table and the results -------------------------------------


def test_a_removed_agent_leaves_the_list_and_the_table():
    model = _flock()
    agent = model.agents.by_id(1)
    agent.remove()
    assert [a.id for a in model.agents] == [0, 2, 3]
    assert len(model.agents) == 3
    with pytest.raises(KeyError):
        model.agents.by_id(1)
    assert model.agents_df["id"].to_list() == [0, 2, 3]
    assert model.agents.energy.to_list() == [5, 5, 5]
    assert model.agents.id.to_list() == [0, 2, 3]


def test_agents_remove_on_the_model_list_removes_the_agent():
    model = _flock()
    agent = model.agents.by_id(2)
    model.agents.remove(agent)
    assert [a.id for a in model.agents] == [0, 1, 3]
    assert model.agents_df["id"].to_list() == [0, 1, 3]
    assert agent.id == 2
    with pytest.raises(ValueError):
        model.agents.remove(agent)


def test_results_hold_the_agents_alive_at_the_end():
    class Dying(am.Agent):
        def setup(self):
            self.energy = 2 if self.id == 1 else 9

        def step(self):
            self.energy -= 1
            if self.energy <= 0:
                self.remove()

    class Model(am.Model):
        agent_reporters = ["energy"]

        def setup(self):
            self.add_agents(3, agent_class=Dying)

        def step(self):
            self.agents.step()
            self.record_model("alive", len(self.agents))

    _model, results = _run(Model)
    assert results.agents["id"].to_list() == [0, 2]
    assert results.agents["energy"].to_list() == [6, 6]
    assert results.model["alive"].to_list() == [3, 2, 2]
    # A row for each agent in each step at whose end it was alive.
    rows = results["agent_vars"].sort("t", "id")
    assert rows.select("t", "id").rows() == [(1, 0), (1, 1), (1, 2), (2, 0), (2, 2), (3, 0), (3, 2)]


def test_the_last_agent_can_be_removed():
    model = _flock()
    for agent in list(model.agents):
        agent.remove()
    assert len(model.agents) == 0
    assert list(model.agents) == []
    assert model.agents_df.height == 0
    assert model.agents.energy.to_list() == []
    assert model.agents_df.columns == ["id", "step", "energy", "tags"]


def test_ids_are_not_used_again():
    model = _flock()
    model.agents.by_id(3).remove()
    created = model.add_agents(2, agent_class=Sheep)
    assert created.id.to_list() == [4, 5]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 4, 5]
    for agent in list(model.agents):
        agent.remove()
    assert model.add_agents(1, agent_class=Sheep).id.to_list() == [6]
    assert model.add_agents(1, energy=1).id.to_list() == [7]


def test_agent_list_gives_new_agents_fresh_ids_after_a_removal():
    model = _flock()
    model.agents.by_id(3).remove()
    more = am.AgentList(model, 2, Sheep)
    assert [a.id for a in more] == [4, 5]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 4, 5]


# --- the removed object -------------------------------------------------------


def test_a_removed_agent_keeps_its_id_and_values():
    model = _flock()
    agent = model.agents.by_id(1)
    agent.energy = 7            # a queued write counts as the row's value
    model.agents.where(model.agents.id == 1).tags = [[8, 9]]
    agent.remove()
    assert agent.id == 1
    assert agent.model is model
    assert agent.energy == 7
    assert agent.tags == [8, 9]
    assert "id" not in vars(agent)


def test_an_agent_of_another_list_keeps_the_values_it_reads():
    model = am.Model(_params())
    people = am.AgentList(model, 2, Sheep)
    others = am.AgentList(model, 1, Spouse)
    people.energy = [8, 9]
    gone, other = people[0], others[0]
    gone.remove()
    other.remove()
    assert (gone.energy, gone.tags) == (8, [0])
    assert (other.energy, other.partner) == (5, 7)
    assert not hasattr(other, "tags")
    assert people.energy.to_list() == [9]


def test_a_write_on_a_removed_agent_stays_on_the_object():
    model = _flock()
    agent = model.agents.by_id(1)
    agent.remove()
    agent.energy = 99
    agent.mood = "calm"
    assert agent.energy == 99 and agent.mood == "calm"
    assert model.agents_df["energy"].to_list() == [5, 5, 5]
    assert "mood" not in model.agents_df.columns
    assert not model._pending_writes


def test_writes_made_before_the_removal_reach_the_other_agents():
    model = _flock()
    for agent in model.agents:
        agent.energy = 10 + agent.id
    model.agents.by_id(2).remove()
    assert model.agents_df["energy"].to_list() == [10, 11, 13]


class Spouse(am.Agent):
    def setup(self):
        self.partner = 7
        self.energy = 5


@pytest.mark.parametrize("between", ["removal", "table read", "both"])
def test_a_none_written_before_an_agent_is_added_stays_none(between):
    model = am.Model(_params())
    model.add_agents(4, agent_class=Spouse)
    widow = model.agents.by_id(0)
    widow.partner = None
    if between != "table read":
        model.agents.by_id(3).remove()
    child = Spouse(model, 10)
    child.setup()
    if between != "removal":
        model.agents_df
    model.add_agent(child)
    assert widow.partner is None
    ids = [0, 1, 2, 10] if between != "table read" else [0, 1, 2, 3, 10]
    assert model.agents_df["id"].to_list() == ids
    assert model.agents_df["partner"].to_list() == [None, *[7] * (len(ids) - 1)]


def test_a_second_remove_does_nothing():
    model = _flock()
    agent = model.agents.by_id(0)
    agent.remove()
    agent.remove()
    assert [a.id for a in model.agents] == [1, 2, 3]
    assert model._removed_ids == [0]


def test_remove_on_an_agent_the_model_does_not_hold_does_nothing():
    model = _flock()
    stray = Sheep(model, 2)      # shares an id with a listed agent
    stray.remove()
    assert [a.id for a in model.agents] == [0, 1, 2, 3]
    assert model.agents_df.height == 4
    assert stray.id == 2 and "id" in vars(stray)


def test_add_agent_takes_a_removed_agent_back():
    model = _flock()
    agent = model.agents.by_id(1)
    agent.remove()
    agent.energy = 3
    model.add_agent(agent)
    assert [a.id for a in model.agents] == [0, 2, 3, 1]
    assert model.agents_df["id"].to_list() == [0, 2, 3, 1]
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 3]
    agent.energy = 4
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 4]


class Walker(am.Agent):
    def setup(self):
        self.energy = self.id

    def step(self):
        self.energy += 10


def _set_place(agents, agent):
    agents.append(Walker(agents.model, 9))
    agents[len(agents) - 1] = agent


@pytest.mark.parametrize(
    "put_back, order",
    [
        (lambda agents, agent: agents.append(agent), [1, 2, 3, 0]),
        (lambda agents, agent: agents.extend([agent]), [1, 2, 3, 0]),
        (lambda agents, agent: agents.insert(0, agent), [0, 1, 2, 3]),
        (_set_place, [1, 2, 3, 0]),
        (lambda agents, agent: agents.model.add_agent(agent), [1, 2, 3, 0]),
    ],
    ids=["append", "extend", "insert", "setitem", "add_agent"],
)
@pytest.mark.parametrize("read_between", [False, True])
def test_a_removed_agent_put_back_into_the_model_list_has_a_row(put_back, order, read_between):
    model = am.Model(_params())
    model.add_agents(4, agent_class=Walker)
    agent = model.agents.by_id(0)
    agent.energy = 7
    model.agents.remove(agent)
    if read_between:
        assert model.agents_df["id"].to_list() == [1, 2, 3]
    put_back(model.agents, agent)
    model.agents.step()
    assert [a.id for a in model.agents] == order
    assert model.agents_df["id"].to_list() == [1, 2, 3, 0]
    assert model.agents_df["energy"].to_list() == [11, 12, 13, 17]
    assert model.agents.energy.to_list() == [a.energy for a in model.agents]
    agent.remove()
    assert [a.id for a in model.agents] == [1, 2, 3]
    assert model.agents_df["id"].to_list() == [1, 2, 3]


def test_a_removed_agent_put_into_another_list_stays_removed():
    model = _flock()
    agent = model.agents.by_id(0)
    graves = am.AgentList(model)
    agent.remove()
    graves.append(agent)
    assert [a.id for a in graves] == [0]
    assert model.agents_df["id"].to_list() == [1, 2, 3]
    other = _flock()
    other.agents.append(agent)
    assert other.agents_df["id"].to_list() == [0, 1, 2, 3]


def test_a_column_named_remove_keeps_working():
    class Flagged(am.Agent):
        def setup(self):
            self.remove = False

    class Model(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=Flagged)

    model = Model(_params())
    model._ensure_setup()
    agent = model.agents.by_id(1)
    agent.remove = True
    assert model.agents_df["remove"].to_list() == [False, True, False]
    model.agents.remove(agent)
    assert model.agents_df["id"].to_list() == [0, 2]
    assert agent.remove is True


def test_a_column_named_remove_that_the_agents_never_set_is_read_from_the_table():
    class Plain(am.Agent):
        pass

    class Model(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=Plain, remove=[False, True])

    model = Model(_params())
    model._ensure_setup()
    assert [agent.remove for agent in model.agents] == [False, True]


def test_a_class_can_define_its_own_remove():
    class Custom(am.Agent):
        def remove(self):
            self.model.agents.remove(self)

    class Model(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=Custom)

    model = Model(_params())
    model._ensure_setup()
    model.agents.by_id(0).remove()
    assert model.agents_df["id"].to_list() == [1, 2]


def test_a_removed_agent_keeps_its_memory_values():
    model = _flock()
    am.Memory(model, "seen", 2)
    agent = model.agents.by_id(1)
    agent.seen.push(1.5)
    agent.remove()
    agent.seen.push(2.5)
    assert agent.seen.to_list() == [1.5, 2.5]
    assert model.agents_df.height == 3


# --- other lists and views ----------------------------------------------------


def test_the_agent_leaves_every_list_of_the_model():
    model = _flock()
    some = am.AgentList(model, [model.agents.by_id(1), model.agents.by_id(2)])
    model.agents.by_id(2).remove()
    assert [a.id for a in some] == [1]
    with pytest.raises(KeyError):
        some.by_id(2)


def test_remove_on_another_list_only_shortens_that_list():
    model = _flock()
    agent = model.agents.by_id(1)
    some = am.AgentList(model, [agent, model.agents.by_id(2)])
    some.remove(agent)
    assert [a.id for a in some] == [2]
    assert [a.id for a in model.agents] == [0, 1, 2, 3]
    assert model.agents_df.height == 4
    assert "id" in vars(agent)


def test_pop_and_clear_only_shorten_the_list():
    model = _flock()
    last = model.agents.pop()
    assert last.id == 3 and "id" in vars(last)
    assert model.agents_df.height == 4
    model.agents.clear()
    assert model.agents_df.height == 4


class Wolf(am.Agent):
    def setup(self):
        self.energy = 1

    def hunt(self):
        self.energy += 1


def _pack(kind):
    """A model of three sheep and two wolves, and a list of the wolves."""
    model = am.Model(_params())
    if kind == "model.agents":
        model.flock = am.AgentList(model, 3, Sheep)
        model.add_agents(2, agent_class=Wolf)
        return model, model.agents
    model.add_agents(3, agent_class=Sheep)
    if kind == "AgentList":
        return model, am.AgentList(model, 2, Wolf)
    wolves = model.add_agents(2, agent_class=Wolf)
    if kind == "add_agents":
        return model, wolves
    if kind == "of_type":
        return model, model.agents.of_type(Wolf)
    if kind == "where":
        return model, model.agents.where(model.agents.energy == 1)
    if kind == "copy":
        return model, am.AgentList(model, list(wolves)).copy()
    pack = am.AgentList(model)
    for wolf in wolves:
        pack.append(wolf)
    return model, pack


def _remove_all(wolves):
    for wolf in list(wolves):
        wolf.remove()


def _one_by_one(wolves):
    while len(wolves):
        wolves.remove(wolves[0])


@pytest.mark.parametrize(
    "kind, leave",
    [
        *((kind, _remove_all) for kind in (
            "model.agents", "AgentList", "add_agents", "of_type", "where", "copy", "appended")),
        ("AgentList", _one_by_one),
        ("AgentList", lambda wolves: wolves.clear()),
        ("AgentList", lambda wolves: [wolves.pop(), wolves.pop()]),
        ("appended", lambda wolves: wolves.clear()),
        ("model.agents", _one_by_one),
    ],
)
def test_a_list_whose_agents_have_all_left_is_empty(kind, leave):
    model, wolves = _pack(kind)
    leave(wolves)
    before = model.agents_df
    assert len(wolves) == 0 and list(wolves) == []
    assert wolves.ids.to_list() == [] and wolves.id.to_list() == []
    assert wolves.energy.to_list() == []
    assert wolves.numpy("energy").tolist() == []
    assert len(wolves.where(pl.col("energy") > 0)) == 0
    assert len(wolves.of_type(Sheep)) == 0
    wolves.energy = 9
    wolves.energy = 9.5
    wolves.energy = []
    wolves.energy = pl.col("energy") * 2
    wolves.set(energy="none")
    wolves.where(pl.col("energy") > 0).set(energy=9)
    if kind != "where":
        assert len(wolves.hunt()) == 0
    assert len(wolves.call("hunt")) == 0
    with pytest.raises(ValueError, match="empty"):
        wolves.random()
    assert model.agents_df.equals(before)


def test_copies_and_sums_of_an_empty_list_are_empty():
    _model, wolves = _pack("AgentList")
    _remove_all(wolves)
    assert len(wolves.copy()) == 0
    assert len(wolves + wolves.copy()) == 0
    assert len(wolves + []) == 0


def test_a_list_takes_agents_again_after_its_agents_have_left():
    model, wolves = _pack("AgentList")
    _remove_all(wolves)
    wolves.append(am.AgentList(model, 1, Wolf)[0])
    wolves.hunt()
    assert wolves.energy.to_list() == [2]
    assert len(wolves) == 1


def test_rows_without_agent_objects_are_listed_after_all_agents_were_removed():
    model = _flock()
    _remove_all(model.agents)
    assert len(model.agents) == 0
    model.add_agents(2, energy=3)
    assert len(model.agents) == 2
    model.agents.energy = 4
    assert model.agents_df["energy"].to_list() == [4, 4]
    model = _flock()
    _remove_all(model.agents)
    model.agents_df = pl.DataFrame({"id": [7, 8], "energy": [1, 2]})
    assert model.agents.energy.to_list() == [1, 2]


def test_views_made_earlier_stop_listing_the_agent():
    model = _flock()
    selected = model.agents.where(model.agents.energy > 0)
    typed = model.agents.of_type(Sheep)
    narrowed = selected.where(selected.id > 0)
    model.agents.by_id(2).remove()
    assert selected.id.to_list() == [0, 1, 3]
    assert len(typed) == 3 and [a.id for a in typed] == [0, 1, 3]
    assert narrowed.energy.to_list() == [5, 5]
    model.agents.by_id(0).remove()
    assert selected.id.to_list() == [1, 3]
    selected.energy = 1
    assert model.agents_df["energy"].to_list() == [1, 1]


def test_at_treats_a_removed_id_as_an_id_without_a_row():
    model = _flock()
    model.agents.by_id(1).remove()
    assert model.agents.at[[0, 1]].energy.to_list() == [5, None]
    with pytest.raises(KeyError, match="agent id 1 has no row"):
        model.agents.at[[0, 1]].energy = 3


def test_a_grid_cell_is_empty_after_the_removal():
    class Model(am.Model):
        def setup(self):
            self.grid = am.GridEnvironment(self, (3, 3))
            self.add_agents(3, agent_class=Sheep)
            for agent in self.agents:
                self.grid.add_agent(agent, (agent.id, 0))

    model = Model(_params())
    model._ensure_setup()
    assert model.grid.get_agent_at_pos((1, 0)) == 1
    model.agents.by_id(1).remove()
    assert model.grid.get_agent_at_pos((1, 0)) is None
    assert len(model.grid.empty_positions()) == 7


# --- the grid's index and the rows that add_agent holds back ------------------


class Grazer(am.Agent):
    """An agent whose row fits the table as it is: ``add_agent`` holds it back."""

    def setup(self):
        self.energy = 5


class Ram(Grazer):
    pass


class Pasture(am.Model):
    def setup(self):
        self.grid = am.GridEnvironment(self, (4, 4))
        self.add_agents(4, agent_class=Grazer)
        for agent in self.agents:
            self.grid.add_agent(agent, (agent.id, 0))


def _pasture():
    model = Pasture(_params())
    model._ensure_setup()
    # The grid's helpers answer from their index of the cells from here on.
    assert model.grid.get_agent_at_pos((1, 0)) == 1
    return model


def test_the_grid_helpers_leave_out_an_agent_removed_since_the_table_was_read():
    model = _pasture()
    grid = model.grid
    model.agents.by_id(1).remove()
    assert grid.get_agent_at_pos((1, 0)) is None
    assert (1, 0) in grid.empty_positions() and len(grid.empty_positions()) == 13
    assert grid.get_empty_cells_in_radius((0, 0), 1) == [(0, 1), (1, 0), (1, 1)]
    with pytest.raises(KeyError, match="not in model population"):
        grid.add_agent_from_id(1, (3, 3))
    assert model.agents_df["id"].to_list() == [0, 2, 3]


def test_a_placement_queued_before_the_removal_stays_out_of_the_grid():
    model = _pasture()
    grid = model.grid
    agent = model.agents.by_id(2)
    grid.add_agent_from_id(2, (2, 3))
    assert grid.get_agent_at_pos((2, 3)) == 2
    agent.remove()
    assert agent.grid_position == (2, 3)
    assert grid.get_agent_at_pos((2, 3)) is None and grid.get_agent_at_pos((2, 0)) is None
    assert model.agents_df["id"].to_list() == [0, 1, 3]
    assert len(grid.empty_positions()) == 13
    # Later placements and reads of the table do not bring the agent back.
    grid.add_agent_from_id(3, (3, 3))
    assert model.population.data["grid_position"].to_list() == [(0, 0), (1, 0), (3, 3)]
    assert grid.get_agent_at_pos((2, 3)) is None


def test_a_removed_agent_whose_row_was_held_back_leaves_the_table_and_the_grid():
    model = _pasture()
    newcomer = Grazer(model, 4)
    newcomer.energy = 7
    model.add_agent(newcomer)
    assert [row["id"] for row in model.population._added] == [4]
    model.grid.add_agent_from_id(4, (3, 3))
    assert model.grid.get_agent_at_pos((3, 3)) == 4
    newcomer.remove()
    assert (newcomer.id, newcomer.energy, newcomer.grid_position) == (4, 7, (3, 3))
    assert model.grid.get_agent_at_pos((3, 3)) is None
    assert [agent.id for agent in model.agents] == [0, 1, 2, 3]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    assert model.population.size == 4 and not model.population._added
    assert [agent.id for agent in model.add_agents(1, agent_class=Grazer)] == [5]


@pytest.mark.parametrize("order", ["remove, then add_agent", "add_agent, then remove"])
def test_no_id_names_two_agents_after_add_agent_and_remove(order):
    model = _pasture()

    def add():
        newcomer = Grazer(model, 4)
        newcomer.energy = 6
        model.add_agent(newcomer)
        assert model.population._added

    def remove():
        model.agents.by_id(3).remove()

    for call in (remove, add) if order.startswith("remove") else (add, remove):
        call()
    made = model.add_agents(2, agent_class=Grazer)
    assert [agent.id for agent in made] == [5, 6]
    ids = model.agents_df["id"].to_list()
    assert ids == [0, 1, 2, 4, 5, 6]
    assert [agent.id for agent in model.agents] == ids
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 6, 5, 5]


def test_of_type_reads_and_writes_a_row_that_add_agent_holds_back():
    model = _pasture()
    ram = Ram(model, 4)
    ram.energy = 9
    model.add_agent(ram)
    assert model.population._added
    rams = model.agents.of_type(Ram)
    assert rams.energy.to_list() == [9]
    rams.energy = 1
    assert ram.energy == 1
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 5, 1]
    assert len(model.add_agents(0, agent_class=Ram)) == 0
    assert model.agents.of_type(Ram).energy.to_list() == [1]
    ram.remove()
    assert len(model.agents.of_type(Ram)) == 0 and ram.energy == 1


# --- calls that are running ---------------------------------------------------


CALLED = []


class Hunter(am.Agent):
    """Agent 1 removes a later agent, an earlier agent and, a step later, itself.

    ``model.t`` is 0 in the first step.
    """

    def setup(self):
        self.x = 0

    def step(self):
        CALLED.append((self.model.t, self.id))
        self.x += 1
        if self.model.t == 0 and self.id == 1:
            self.model.agents.by_id(3).remove()
            self.model.agents.by_id(0).remove()
        if self.model.t == 1 and self.id == 1:
            self.remove()

    def advance(self):
        CALLED.append(("advance", self.id))


def _hunt(step, device="cpu", contract=None, n=5):
    class Model(am.Model):
        def setup(self):
            self.add_agents(n, agent_class=Hunter)

    Model.step = step
    CALLED.clear()
    model = Model(_params())
    model = getattr(model, device)()
    results = model.run() if contract is None else model.run(contract=contract)
    return model, results


def _steps(t):
    return [agent_id for step, agent_id in CALLED if step == t]


@pytest.mark.parametrize("device", DEVICES)
def test_a_running_method_call_passes_over_a_removed_agent(device):
    model, results = _hunt(lambda self: self.agents.step(), device)
    # Agent 3 is not called, and agent 2 keeps its turn.
    assert _steps(0) == [0, 1, 2, 4]
    assert _steps(1) == [1, 2, 4]
    assert _steps(2) == [2, 4]
    assert results.agents["id"].to_list() == [2, 4]
    assert results.agents["x"].to_list() == [3, 3]
    assert [a.id for a in model.agents] == [2, 4]


def test_the_results_of_a_method_call_leave_out_the_agent_passed_over():
    class Counting(am.Agent):
        def tally(self):
            if self.id == 0:
                self.model.agents.by_id(2).remove()
            return self.id

    class Model(am.Model):
        def setup(self):
            self.add_agents(4, agent_class=Counting)

    model = Model(_params())
    model._ensure_setup()
    assert model.agents.tally().tolist() == [0, 1, 3]
    model = Model(_params())
    model._ensure_setup()
    assert list(model.agents.call("tally")) == [0, 1, 3]


def test_a_method_call_under_the_contract_monitor_passes_over_a_removed_agent():
    _model, results = _hunt(lambda self: self.agents.step(), contract="check")
    assert _steps(0) == [0, 1, 2, 4]
    assert results.agents["id"].to_list() == [2, 4]
    warnings = [v for v in results["contract"][0].violations if v.kind == "population_mutation"]
    assert len(warnings) == 1 and warnings[0].severity == "warning"


@pytest.mark.parametrize("mode", ["sequential", "random", "simultaneous"])
def test_activate_agents_passes_over_a_removed_agent(mode):
    _model, results = _hunt(lambda self: self.activate_agents(mode))
    first = _steps(0)
    assert sorted(set(first) | {3}) == [0, 1, 2, 3, 4] and len(first) == len(set(first))
    # Agent 3 is called only when its turn came before agent 1's.
    assert (3 in first) == (3 in first[: first.index(1)])
    assert sorted(_steps(2)) == [2, 4]
    assert results.agents["id"].to_list() == [2, 4]
    if mode == "simultaneous":
        advanced = [agent_id for step, agent_id in CALLED if step == "advance"]
        assert advanced.count(3) == 0 and advanced.count(0) == 0
        assert advanced.count(2) == 3


def test_activate_agents_under_the_contract_monitor_passes_over_a_removed_agent():
    _model, results = _hunt(lambda self: self.activate_agents(), contract="check")
    assert _steps(0) == [0, 1, 2, 4]
    assert results.agents["id"].to_list() == [2, 4]


def test_stage_agents_passes_over_a_removed_agent():
    def step(self):
        for agent in self.stage_agents():
            agent.step()

    _model, results = _hunt(step)
    assert _steps(0) == [0, 1, 2, 4]
    assert _steps(1) == [1, 2, 4]
    assert results.agents["id"].to_list() == [2, 4]
    assert running_calls == []


def test_a_method_call_on_a_view_passes_over_a_removed_agent():
    def step(self):
        self.agents.where(self.agents.id >= 0).step()

    _model, results = _hunt(step)
    assert _steps(0) == [0, 1, 2, 4]
    assert results.agents["id"].to_list() == [2, 4]


def test_agents_born_during_a_method_call_are_called_from_the_next_one():
    class Parent(am.Agent):
        def step(self):
            CALLED.append((self.model.t, self.id))
            if self.model.t == 0 and self.id == 0:
                self.model.add_agents(2, agent_class=Parent)
            if self.model.t == 0 and self.id == 1:
                self.model.agents.by_id(3).remove()

    class Model(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=Parent)

        def step(self):
            self.agents.step()

    CALLED.clear()
    model, _results = _run(Model, steps=2)
    # Agents 2 and 3 were born in the first call; agent 3 left in it.
    assert _steps(0) == [0, 1]
    assert _steps(1) == [0, 1, 2]
    assert [a.id for a in model.agents] == [0, 1, 2]


def test_a_list_only_removal_during_a_method_call_on_that_list():
    class Poker(am.Agent):
        def poke(self):
            CALLED.append((0, self.id))
            if self.id == 0:
                HELD[0].remove(self.model.agents.by_id(1))
                HELD[0].pop()

    class Model(am.Model):
        def setup(self):
            self.add_agents(4, agent_class=Poker)

    HELD = []
    CALLED.clear()
    model = Model(_params())
    model._ensure_setup()
    HELD.append(am.AgentList(model, list(model.agents)))
    HELD[0].poke()
    assert _steps(0) == [0, 2]
    assert [a.id for a in HELD[0]] == [0, 2]
    assert len(model.agents) == 4


def test_other_list_changes_during_a_method_call_on_that_list():
    class Poker(am.Agent):
        def poke(self):
            CALLED.append((0, self.id))
            if self.id == 0:
                roster = HELD[0].agents
                # Agent 4 is new to the list: the next call reaches it.
                roster.insert(0, self.model.agents.by_id(4))
                # Agent 2 leaves before its turn.
                roster[:] = [agent for agent in roster if agent.id != 2]
                # The order of the next call.
                roster.reverse()

    class Model(am.Model):
        def setup(self):
            self.add_agents(5, agent_class=Poker)

    HELD = []
    CALLED.clear()
    model = Model(_params())
    model._ensure_setup()
    HELD.append(am.AgentList(model, list(model.agents)[:4]))
    HELD[0].poke()
    assert _steps(0) == [0, 1, 3]
    assert [a.id for a in HELD[0]] == [3, 1, 0, 4]
    CALLED.clear()
    HELD[0].call("poke")
    assert _steps(0)[:1] == [3]


def test_agents_put_into_a_list_after_a_removal_wait_for_the_next_call():
    class Poker(am.Agent):
        def poke(self):
            CALLED.append((0, self.id))
            if self.id == 0:
                agents = self.model.agents
                HELD[0].agents.remove(agents.by_id(1))
                HELD[0].agents.extend([agents.by_id(3)])
                HELD[0].agents += [agents.by_id(4)]
                agents.by_id(5).remove()
                self.model.add_agents(1, agent_class=Poker)

    class Model(am.Model):
        def setup(self):
            self.add_agents(6, agent_class=Poker)

    HELD = []
    CALLED.clear()
    model = Model(_params())
    model._ensure_setup()
    HELD.append(am.AgentList(model, list(model.agents)[:3]))
    HELD[0].poke()
    assert _steps(0) == [0, 2]
    assert [a.id for a in HELD[0]] == [0, 2, 3, 4]
    assert [a.id for a in model.agents] == [0, 1, 2, 3, 4, 6]


def test_an_agent_born_after_a_removal_waits_for_the_next_call():
    class Parent(am.Agent):
        def step(self):
            CALLED.append((self.model.t, self.id))
            if self.id == 0:
                self.model.agents.by_id(1).remove()
                self.model.add_agents(1, agent_class=Parent)
            if self.id == 3:
                # The agent born in this call leaves it again before its turn.
                self.model.agents.by_id(4).remove()
                self.model.add_agents(1, agent_class=Parent)

    class Model(am.Model):
        def setup(self):
            self.add_agents(4, agent_class=Parent)

        def step(self):
            self.agents.step()

    CALLED.clear()
    model, _results = _run(Model, steps=1)
    assert _steps(0) == [0, 2, 3]
    assert [a.id for a in model.agents] == [0, 2, 3, 5]


def _to_back(agent):
    agent.model.queue.remove(agent)
    agent.model.queue.append(agent)


def _to_front(agent):
    agent.model.queue.remove(agent)
    agent.model.queue.insert(0, agent)


def _out_and_back(agent):
    agent.remove()
    agent.model.add_agent(agent)


def _last_to_back_then_self(agent):
    if agent.id == 0:
        _to_back(agent.model.queue.by_id(2))
    _to_back(agent)


@pytest.mark.parametrize(
    "move, calls, order",
    [
        (_to_back, [0, 1, 2, 3], [0, 1, 2, 3]),
        (_to_front, [0, 1, 2, 3], [3, 2, 1, 0]),
        (_out_and_back, [0, 1, 2, 3], [0, 1, 2, 3]),
        # Agent 2 is moved behind agent 3 before its turn and keeps the
        # turn: the new order is that of the next call.
        (_last_to_back_then_self, [0, 1, 2, 3], [0, 1, 2, 3]),
    ],
    ids=["back", "front", "removed and added", "another agent first"],
)
def test_an_agent_put_back_during_a_method_call_is_called_once(move, calls, order):
    class Customer(am.Agent):
        def setup(self):
            self.served = 0

        def serve(self):
            self.served += 1
            assert self.served < 3, "the call reaches the agent again and again"
            CALLED.append((0, self.id))
            move(self)

    CALLED.clear()
    model = am.Model(_params())
    model.add_agents(4, agent_class=Customer)
    model.queue = model.agents if move is _out_and_back else am.AgentList(model, list(model.agents))
    model.queue.serve()
    assert _steps(0) == calls
    assert [a.id for a in model.queue] == order
    CALLED.clear()
    model.queue.call("serve")
    assert len(_steps(0)) == 4


@pytest.mark.parametrize("name", ["calls", "index", "turns", "skip"])
def test_a_removed_agent_is_passed_over_for_a_method_of_any_name(name):
    def method(self):
        CALLED.append((0, self.id))
        if self.id == 0:
            self.model.agents.by_id(2).remove()

    caller = type("Caller", (am.Agent,), {"setup": lambda self: None, name: method})
    CALLED.clear()
    model = am.Model(_params())
    model.add_agents(4, agent_class=caller)
    getattr(model.agents.where(model.agents.id >= 0), name)()
    assert _steps(0) == [0, 1, 3]


def test_an_agent_is_found_among_agents_that_compare_equal():
    class Twin(am.Agent):
        def setup(self):
            self.kind = "twin"

        def __eq__(self, other):
            return type(other) is type(self)

        __hash__ = am.Agent.__hash__

    class Model(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=Twin)

    model = Model(_params())
    model._ensure_setup()
    second = model.agents.by_id(1)
    second.remove()
    assert [a.id for a in model.agents] == [0, 2]
    assert model.agents_df["id"].to_list() == [0, 2]


def test_an_agent_without_a_row_leaves_the_list():
    model = _flock()
    stray = Sheep(model, 9)
    model.agents.append(stray)
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    stray.remove()
    assert [a.id for a in model.agents] == [0, 1, 2, 3]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    assert stray.id == 9
    # No later agent gets its id.
    assert model.add_agents(1, agent_class=Sheep).id.to_list() == [10]


def test_a_removed_agent_keeps_a_callable_it_holds():
    class Tool(am.Agent):
        def setup(self):
            self.rule = 1

    class Model(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=Tool)

    model = Model(_params())
    model._ensure_setup()
    agent = model.agents.by_id(0)
    agent.rule = len
    agent.remove()
    assert agent.rule is len
    assert model.agents_df["id"].to_list() == [1]


def test_a_for_loop_over_a_copy_of_the_list_reaches_every_agent():
    model = _flock()
    seen = []
    for agent in list(model.agents):
        seen.append(agent.id)
        if agent.id == 1:
            agent.remove()
    assert seen == [0, 1, 2, 3]
    assert [a.id for a in model.agents] == [0, 2, 3]


def test_a_list_that_holds_an_agent_twice():
    model = _flock()
    first = model.agents.by_id(0)
    twice = am.AgentList(model, [first, model.agents.by_id(1), first])
    calls = Calls(list(twice))
    running_calls.append(calls)
    try:
        first.remove()
    finally:
        running_calls.remove(calls)
    assert [type(item) is SkippedAgent for item in calls.agents] == [True, False, True]
    assert [a.id for a in twice] == [1]
    calls.agents[0].step()
    assert calls.skipped == [0] and calls.agents[0].id is None
    assert calls.results(["a", "b", "c"]) == ["b", "c"]


# --- automatic batching -------------------------------------------------------


class Saver(am.Agent):
    def setup(self):
        self.wealth = 1

    def step(self):
        self.wealth += 1


def test_method_calls_stay_batched_after_a_removal(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Model(am.Model):
        def setup(self):
            self.add_agents(200, agent_class=Saver)

        def step(self):
            self.agents.step()
            if self.t == 2:
                self.agents.by_id(7).remove()

    model = Model(_params(steps=5))
    results = model.run()
    info = results.info["auto_batch"]
    assert info["batches"] == 5
    assert info["agent_calls"] == 3 * 200 + 2 * 199
    assert info["fallbacks"] == []
    assert results.agents.height == 199
    assert results.agents["wealth"].unique().to_list() == [6]


# --- the contract check's replay ----------------------------------------------


def test_the_activation_replay_puts_a_removed_agent_back():
    class Racer(am.Agent):
        def step(self):
            if self.id == 0:
                self.x = 1
            else:
                first = self.model.agents.by_id(0)
                if first.x == 0:
                    first.remove()

    class Model(am.Model):
        def setup(self):
            self.first = self.add_agents(2, agent_class=Racer, x=0)
            OTHER.append(am.AgentList(self, list(self.agents)))

        def step(self):
            self.activate_agents()

    OTHER = []
    baseline = Model(_params(steps=1)).run()
    del OTHER[:]
    model = Model(_params(steps=1))
    results = model.run(contract="check")
    race, = [v for v in results["contract"][0].violations if v.kind == "activation_race"]
    # In the swapped order agent 1 removes agent 0, which the forward run kept.
    assert race.divergence_witness is None
    assert "roster" in race.divergence_reason
    assert results.agents.equals(baseline.agents)
    first = model.agents.by_id(0)
    assert [a.id for a in model.agents] == [0, 1]
    assert first.id == 0 and "id" in vars(first) and first.x == 1
    assert [a.id for a in OTHER[0]] == [0, 1]
    assert model.first.id.to_list() == [0, 1]
    assert model._removed_ids == [] and model._pending_removals == {}
    assert model.add_agents(1, agent_class=Racer, x=5).id.to_list() == [2]


# --- a table assigned after a removal ------------------------------------------


@pytest.mark.parametrize("read_between", [False, True], ids=["no-read", "table-read"])
def test_an_assigned_table_holds_the_rows_it_is_given(read_between):
    # Whether or not the table was read between the removal and the assignment.
    model = _flock()
    saved = model.agents_df
    model.agents.by_id(1).remove()
    if read_between:
        assert model.agents_df["id"].to_list() == [0, 2, 3]
    model.agents_df = saved.with_columns(energy=pl.col("energy") + 1)
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    # The row has no agent: the list and its columns hold the agents.
    assert [a.id for a in model.agents] == [0, 2, 3]
    assert model.agents.energy.to_list() == [6, 6, 6]


# --- copies of a model --------------------------------------------------------


def test_a_pickled_or_copied_model_removes_agents_from_its_own_lists():
    model = Flock(_params())
    model.nprandom = None
    model._ensure_setup()
    model.some = am.AgentList(model, [model.agents.by_id(1), model.agents.by_id(2)])
    for restored in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        restored.agents.by_id(2).remove()
        assert [a.id for a in restored.agents] == [0, 1, 3]
        assert [a.id for a in restored.some] == [1]
        assert restored.agents_df["id"].to_list() == [0, 1, 3]
    assert [a.id for a in model.agents] == [0, 1, 2, 3]
    assert [a.id for a in model.some] == [1, 2]


# --- devices -------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_columns_follow_a_removal_during_a_run(device):
    class Model(am.Model):
        def setup(self):
            self.tracked = self.add_agents(6, agent_class=Saver)

        def step(self):
            self.agents.wealth = self.agents.array("wealth") + 1
            if self.t == 1:
                self.agents.remove(self.agents.by_id(3))
            self.record_model("total", int(self.agents.wealth.sum()))

    model = Model(_params())
    results = getattr(model, device)().run()
    assert results.agents["id"].to_list() == [0, 1, 2, 4, 5]
    assert results.agents["wealth"].to_list() == [4, 4, 4, 4, 4]
    assert results.model["total"].to_list() == [12, 15, 20]
    assert model.tracked.id.to_list() == [0, 1, 2, 4, 5]


@pytest.mark.parametrize("device", DEVICES)
def test_agent_methods_follow_a_removal_during_a_run(device, monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Earner(am.Agent):
        def setup(self):
            self.wealth = self.id

        def step(self):
            self.wealth += 2

    class Model(am.Model):
        def setup(self):
            self.add_agents(6, agent_class=Earner)

        def step(self):
            self.agents.step()
            if self.t == 1:
                leaving = self.agents.by_id(2)
                leaving.remove()
                self.kept = leaving.wealth
            self.record_model("total", int(self.agents.wealth.sum()))

    model = Model(_params())
    results = getattr(model, device)().run()
    assert model.kept == 6
    assert results.agents["id"].to_list() == [0, 1, 3, 4, 5]
    assert results.agents["wealth"].to_list() == [6, 7, 9, 10, 11]
    assert results.model["total"].to_list() == [27, 33, 43]
    assert model.add_agents(1, agent_class=Earner).id.to_list() == [6]
