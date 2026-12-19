"""``Model.stop`` ends a run before its step limit."""

from __future__ import annotations

import pytest

import ambr as am
import ambr.mesa as mesa
from ambr import GPU_AVAILABLE, compare_modes


class Countdown(am.Model):
    """Loses one unit per step and stops when nothing is left."""

    record_initial = False

    def setup(self):
        self.ended = 0
        self.add_agents(2, left=int(self.p.units))
        if self.p.units == 0:
            self.stop()

    def step(self):
        self.agents.left = self.agents.array("left") - 1

    def update(self):
        left = int(self.agents.numpy("left").max())
        self.record_model("left", left)
        if left == 0:
            self.stop()

    def end(self):
        self.ended += 1


def run(steps=10, **parameters):
    model = Countdown({"units": 3, "seed": 1, "show_progress": False, **parameters})
    return model, model.run(steps=steps)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CUDA"))])
def test_the_run_ends_after_the_step_that_stops_it(device):
    model, results = run(device=device)
    assert results.model["left"].to_list() == [2, 1, 0]
    assert results.agents["left"].to_list() == [0, 0]
    assert (results.info["steps"], results.info["steps_requested"]) == (3, 10)
    assert results.info["status"] == "completed"
    assert model.t == 3 and model.ended == 1


def test_a_stop_in_setup_takes_no_step():
    model, results = run(units=0)
    assert results.info["steps"] == 0 and model.ended == 1
    assert results.agents["left"].to_list() == [0, 0]


def test_the_rest_of_the_step_still_runs():
    class Early(Countdown):
        def step(self):
            self.stop()
            super().step()

    model = Early({"units": 3, "show_progress": False})
    assert model.run(steps=10).model["left"].to_list() == [2]


def test_a_second_run_continues():
    model, _ = run()
    model.agents.left = 2
    results = model.run(steps=10)
    assert results.info["steps"] == 5
    assert results.model["left"].to_list() == [2, 1, 0, 1, 0]


def test_progress_reports_the_steps_taken(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(Countdown, "_print_progress", lambda self, step, total, force=False: shown.append(step))
    run(show_progress=True)
    assert shown == [0, 1, 2, 3, 3]
    assert "Done" in capsys.readouterr().out


class Worker(am.Agent):
    def step(self):
        self.done = self.done + 1
        if self.done >= self.model.p.goal:
            self.model.stop()


class Shift(am.Model):
    def setup(self):
        self.add_agents(5, agent_class=Worker, done=0)

    def step(self):
        self.agents.step()


@pytest.mark.parametrize("options", [{}, {"auto_batch": False}, {"mode": "oop"}, {"contract": "check"}])
def test_an_agent_can_stop_the_run(options):
    results = Shift({"goal": 4, "seed": 1}).run(steps=9, **options)
    assert results.info["steps"] == 4
    assert results.agents["done"].to_list() == [4] * 5


class Racer(am.Agent):
    """Takes the shared token; the run stops when agent 1 holds it last."""

    def step(self):
        self.model.agents.at[[0]].token = self.id
        self.model.holder = self.id


class Race(am.Model):
    def setup(self):
        self.holder = None
        self.add_agents(2, agent_class=Racer, token=-1)

    def step_oop(self):
        self.activate_agents("sequential")
        if self.holder == self.p.last:
            self.stop()


@pytest.mark.parametrize("last, steps", [(1, 1), (0, 5)])
def test_an_activation_replay_does_not_decide_the_end_of_the_run(last, steps):
    # The monitor reruns a step with the two agents swapped, so the replay
    # ends with the other holder. The run follows the recorded order.
    checked = Race({"last": last, "seed": 1}).run(steps=5, mode="oop", contract="check")
    plain = Race({"last": last, "seed": 1}).run(steps=5, mode="oop")
    assert checked.info["steps"] == plain.info["steps"] == steps


class Lamp(am.Agent):
    """Agent 0 switches its lamp on; agent 1 stops the run if it sees the light."""

    def step(self):
        if self.id == 0:
            self.on = 1
        elif self.model.agents[0].on:
            self.model.stop()


def test_the_monitor_finds_a_stop_that_depends_on_the_order():
    class Lamps(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=Lamp, on=0)

        def step_oop(self):
            self.activate_agents("sequential")

    model = Lamps({"seed": 1})
    assert model.run(steps=5, mode="oop", contract="check").info["steps"] == 1
    races = [v for v in model.contract_certificates[0].violations if v.divergence_witness is not None]
    assert races and races[0].divergence_witness is True


def test_experiments_keep_the_steps_of_each_run():
    sample = am.Sample({"units": am.IntRange(1, 3), "steps": 8, "show_progress": False}, n=3)
    rows = am.Experiment(Countdown, sample, iterations=1).run()["model"]
    counts = rows.group_by("sample").len().sort("sample")["len"].to_list() if "sample" in rows.columns else None
    assert rows["left"].to_list().count(0) == 3
    assert counts is None or sorted(counts) == [1, 2, 3]


def test_a_recording_keeps_the_last_step():
    class Dots(Countdown):
        def setup(self):
            super().setup()
            self.agents.set(x=[0.0, 1.0], y=[0.0, 1.0])

    recording = am.animate(Dots({"units": 5, "seed": 1}), steps=20, every=4)
    assert [frame["t"] for frame in recording.document["frames"]] == [0, 4, 5]


class Either(am.Model):
    """Stops after a number of steps that may differ between the modes."""

    def setup(self):
        self.add_agents(3, agent_class=am.Agent, x=0)

    def step(self):
        self.agents.x = self.agents.array("x") + 1
        if self.t + 1 == (self.p.oop if self.mode == "oop" else self.p.vectorized):
            self.stop()


def test_compare_modes_compares_the_steps_up_to_a_shared_stop():
    report = compare_modes(Either, {"oop": 3, "vectorized": 3, "seed": 1}, steps=8)
    assert report.agree and report.steps == 3
    assert "The reference stopped after step 3 of 8." in report.notes
    assert "identical after setup and all 3 steps" in report.describe()


@pytest.mark.parametrize("oop, vectorized, step, text", [
    (3, 5, 4, "the reference stopped after step 3 and the candidate did not"),
    (3, 0, 4, "the reference stopped after step 3 and the candidate did not"),
    (5, 2, 3, "the candidate stopped after step 2 and the reference did not"),
    (0, 2, 3, "the candidate stopped after step 2 and the reference did not"),
])
def test_compare_modes_reports_a_different_stop(oop, vectorized, step, text):
    report = compare_modes(Either, {"oop": oop, "vectorized": vectorized, "seed": 1}, steps=8)
    found = report["vectorized"]
    assert not report.agree
    assert found.differing_steps == [step] and found.first_difference.step == step
    assert f"first difference after step {step}: {text}" in found.describe()


def test_stop_ends_run_model_of_the_mesa_adapter():
    class Clock(mesa.Model):
        def step(self):
            if self.steps == 4:
                self.stop()

    clock = Clock(seed=1)
    clock.run_model()
    assert clock.steps == 4 and clock.running is False


@pytest.mark.parametrize("name", ["copy", "items"])
def test_a_parameter_named_like_a_dictionary_method_warns(name):
    with pytest.warns(UserWarning, match=rf"self\.p\[{name!r}\]"):
        model = am.Model({name: 0.5, "seed": 1})
    assert model.p[name] == 0.5

    class Declared(am.Model):
        params = {name: (float, 0.5)}

    with pytest.warns(UserWarning, match=rf"self\.p\[{name!r}\]"):
        assert Declared({"seed": 1}).p[name] == 0.5
