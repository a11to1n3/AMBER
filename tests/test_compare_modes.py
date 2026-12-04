"""Step-by-step comparison of execution modes (ambr.compare_modes)."""

import numpy as np
import pytest

import ambr as am
from ambr import GPU_AVAILABLE, compare_modes, to_host
from ambr._keyed_rng import keyed_uniform


class Donor(am.Agent):
    """Gives one unit to a keyed recipient drawn from all agents."""

    def step(self):
        ok = self.eligible if self.model.p.staged else self.wealth > 0
        if ok:
            k = int(self.draw("recipient") * self.model.p.n)
            self.scatter_add(wealth=-1)
            self.model.agents.at[[k]].scatter_add(wealth=1)


class SharedStreamDonor(am.Agent):
    """The same transfer with a recipient drawn from the shared random stream."""

    def step(self):
        if self.wealth <= 0:
            return
        other = self.random.choice(self.model.agents)
        other.wealth += 1
        self.wealth -= 1


class Boltzmann(am.Model):
    """Boltzmann wealth exchange with live or staged eligibility.

    The object-oriented step follows the readable rule; the vectorised step
    is the staged rule as one columnar update with the same keyed draws.
    """

    def setup(self):
        n = int(self.p.n)
        if self.mode != "oop" and self.p.get("drop_one"):
            n -= 1
        cols = dict(wealth=np.ones(n, dtype=np.int64), eligible=np.zeros(n, dtype=bool))
        if self.mode != "oop" and self.p.get("spare"):
            cols["spare"] = np.zeros(n, dtype=np.int64)
        if self.mode == "oop":
            cls = SharedStreamDonor if self.p.get("rule") == "shared" else Donor
            self.add_agents(n, agent_class=cls, **cols)
        else:
            self.add_agents(n, **cols)

    def step_oop(self):
        if self.p.staged:
            for a in self.stage_agents("eligibility"):
                a.eligible = a.wealth > 0
        self.activate_agents(self.p.get("activation", "random"))

    def step_vectorized(self):
        xp = self.xp
        wealth = self.agents.array("wealth")
        ids = self.agents.array("id")
        eligible = wealth > 0
        donors = np.asarray(to_host(ids[eligible])).astype(np.int64)
        if self.p.staged:
            # Assign booleans from host memory: on GPU, assigning a CuPy boolean
            # array to a column currently stores the whole array in every row.
            self.agents.eligible = np.asarray(to_host(eligible))
        if donors.size == 0:
            return
        n = int(ids.shape[0])
        u = np.array([keyed_uniform(self._keyed_seed, self.t, int(a), "recipient", 0) for a in donors])
        targets = np.concatenate((donors, (u * n).astype(np.int64)))
        deltas = np.concatenate((-np.ones(donors.size, np.int64), np.ones(donors.size, np.int64)))
        if xp is not np:
            targets, deltas = xp.asarray(targets), xp.asarray(deltas)
        self.agents.at[targets].scatter_add(wealth=deltas)


class Walker(am.Agent):
    def step(self):
        self.x = self.x + 0.1 * self.draw("move")


class Walk(am.Model):
    """Float positions; the vectorised step can add a small offset."""

    def setup(self):
        n = int(self.p.n)
        x = np.zeros(n, dtype=np.float64)
        if self.mode == "oop":
            self.add_agents(n, agent_class=Walker, x=x)
        else:
            self.add_agents(n, x=x)

    def step_oop(self):
        self.activate_agents("sequential")

    def step_vectorized(self):
        ids = np.asarray(to_host(self.agents.array("id"))).astype(np.int64)
        u = np.array([keyed_uniform(self._keyed_seed, self.t, int(a), "move", 0) for a in ids])
        x = np.asarray(to_host(self.agents.array("x")))
        self.agents.x = self.xp.asarray(x + 0.1 * u + float(self.p.get("offset", 0.0)))


class Person(am.Agent):
    def setup(self):
        self.age = 0
        self.active = self.id % 2 == 0

    def step(self):
        if self.active:
            self.age += 1


class Aging(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Person)

    def step(self):
        self.agents.step()


class Earner(am.Agent):
    def step(self):
        if self.draw("earn") < 0.25:
            self.wealth += 1


class Earnings(am.Model):
    """A sweep the contract monitor can certify under ``contract='check'``."""

    def setup(self):
        self.add_agents(int(self.p.n), agent_class=Earner, wealth=1)

    def step(self):
        self.agents.step()


def _state_with_module():
    import math  # a closure cell holding a module, which a replay snapshot cannot represent

    def state(model):
        return {"t": np.array([math.floor(model.t)])}

    return state


def _verdicts(certificates):
    return [(c.conditional_guarantee, c.certification_reason, [v.kind for v in c.violations])
            for c in certificates]


STAGED = {"n": 120, "seed": 3, "staged": True}
LIVE = {"n": 120, "seed": 3, "staged": False}


def test_staged_rule_agrees_after_every_step():
    report = compare_modes(Boltzmann, STAGED, "vectorized", steps=12)
    comp = report["vectorized"]
    assert report.agree and comp.agree
    assert comp.agreeing_steps == 12 and comp.differing_steps == []
    assert comp.first_difference is None
    assert report.reference == "oop" and report.seed == 3
    assert set(report.results) == {"oop", "vectorized"}
    assert "identical after all 12 steps" in str(report)


def test_live_rule_differs_from_the_staged_port_from_step_two():
    report = compare_modes(Boltzmann, LIVE, "vectorized", steps=8)
    comp = report["vectorized"]
    assert not report.agree
    first = comp.first_difference
    assert first.step == 2 and comp.agreeing_steps >= 1
    wealth = {c.column: c for c in first.columns}["wealth"]
    assert wealth.agents > 0 and wealth.max_abs_error >= 1
    agent_id, ref_value, cand_value = wealth.examples[0]
    assert ref_value != cand_value
    assert first.cells >= wealth.agents
    assert "first difference after step 2" in comp.describe()


def test_check_attaches_the_reference_monitor_report():
    report = compare_modes(Boltzmann, LIVE, ["vectorized"], steps=4, check=True)
    first = report["vectorized"].first_difference
    assert len(report.certificates) == 4
    assert any(v.kind == "activation_race" for v in first.reference_violations)
    assert report.notes == []


def test_shared_random_stream_is_noted():
    params = dict(LIVE, rule="shared")
    report = compare_modes(Boltzmann, params, "vectorized", steps=3, check=True)
    assert any("shared random stream" in n for n in report.notes)
    assert "note:" in report.describe()


def test_columns_restrict_the_comparison():
    report = compare_modes(Boltzmann, STAGED, "vectorized", steps=3, columns=["id", "wealth"])
    assert report.agree
    with pytest.raises(ValueError, match="not in the agent table"):
        compare_modes(Boltzmann, STAGED, "vectorized", steps=1, columns=["missing"])


def test_float_columns_use_the_tolerance():
    exact = compare_modes(Walk, {"n": 50, "seed": 11}, "vectorized", steps=5)
    assert exact.agree
    off = {"n": 50, "seed": 11, "offset": 1e-12}
    strict = compare_modes(Walk, off, "vectorized", steps=5)
    x = strict["vectorized"].first_difference.columns[0]
    assert x.column == "x" and x.agents == 50 and 0 < x.max_abs_error < 1e-11
    assert compare_modes(Walk, off, "vectorized", steps=5, atol=1e-9).agree


def test_automatic_batching_is_compared_with_the_python_loop(monkeypatch):
    # Coverage installs a tracer, which switches automatic batching off; test the
    # path a model takes outside a debugger, as tests/test_auto_batch.py does.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    report = compare_modes(Aging, {"n": 200, "seed": 1}, "vectorized", steps=3)
    assert report.agree
    assert report.results["vectorized"].info["auto_batch"]["batches"] > 0
    assert report.results["oop"].info["auto_batch"]["batches"] == 0
    # Reading the table after every step leaves the batched run as it was.
    plain = Aging({"n": 200, "seed": 1}).cpu(mode="vectorized").run(steps=3)
    assert report.results["vectorized"].info["auto_batch"] == plain.info["auto_batch"]
    assert report.results["vectorized"].agents.equals(plain.agents)


def test_agent_sets_and_extra_state_are_compared():
    report = compare_modes(Boltzmann, dict(STAGED, drop_one=True), "vectorized", steps=2)
    first = report["vectorized"].first_difference
    assert first.step == 1 and first.missing_ids == (119,) and first.extra_ids == ()

    def marker(model):
        return {"marker": np.array([1 if model.mode == "oop" else 2])}

    report = compare_modes(Boltzmann, STAGED, "vectorized", steps=2, state=marker)
    first = report["vectorized"].first_difference
    assert first.state == ("marker",) and first.columns == ()
    assert "state 'marker'" in first.describe()


def test_named_and_custom_modes():
    custom = {"device": "cpu", "mode": "vectorized", "auto_batch": False, "name": "vec-loop"}
    report = compare_modes(Aging, {"n": 100, "seed": 2}, ["vectorized", custom], steps=2)
    assert set(report) == {"vectorized", "vec-loop"} and report.agree
    unnamed = {"device": "cpu", "mode": "vectorized", "auto_batch": False}
    report = compare_modes(Aging, {"n": 100, "seed": 2}, [unnamed], steps=1)
    assert "cpu/vectorized/no-batch" in report


def test_seed_is_added_when_missing_and_factories_need_a_fixed_seed():
    report = compare_modes(Aging, {"n": 64}, "vectorized", steps=1)
    assert isinstance(report.seed, int) and report.agree
    with pytest.raises(ValueError, match="different keyed seeds"):
        compare_modes(lambda: Aging({"n": 64}), None, "vectorized", steps=1)
    report = compare_modes(lambda: Aging({"n": 64, "seed": 5}), None, "vectorized", steps=1)
    assert report.seed == 5 and report.agree


def test_model_method_builds_fresh_models():
    model = Boltzmann(dict(STAGED))
    report = model.compare_modes(against=["vectorized"], steps=3)
    assert report.agree and model.t == 0
    model.run(steps=1)
    with pytest.raises(RuntimeError, match="has not been set up or run"):
        model.compare_modes()


def test_argument_errors():
    with pytest.raises(ValueError, match="unknown mode"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "turbo", steps=1)
    with pytest.raises(ValueError, match="must differ"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "oop", steps=1)
    with pytest.raises(ValueError, match="must differ"):
        compare_modes(Aging, {"n": 10, "seed": 1}, ["vectorized", "vectorized"], steps=1)
    with pytest.raises(ValueError, match="at least one"):
        compare_modes(Aging, {"n": 10, "seed": 1}, [], steps=1)
    with pytest.raises(ValueError, match="unknown mode keys"):
        compare_modes(Aging, {"n": 10, "seed": 1}, {"device": "cpu", "speed": 2}, steps=1)
    with pytest.raises(TypeError, match="a name or a dict"):
        compare_modes(Aging, {"n": 10, "seed": 1}, [3], steps=1)
    with pytest.raises(TypeError, match="parameters"):
        compare_modes(Aging, None, "vectorized", steps=1)


def test_steps_default_to_the_parameter():
    report = compare_modes(Aging, {"n": 64, "seed": 4, "steps": 2}, "vectorized")
    assert report.steps == 2 and report["vectorized"].agreeing_steps == 2
    assert "agree=True" in repr(report)


@pytest.mark.skipif(GPU_AVAILABLE, reason="checks the error raised without a GPU")
def test_gpu_mode_requires_a_gpu():
    with pytest.raises(RuntimeError, match="GPU mode was requested"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "gpu", steps=1)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_gpu_port_agrees_with_the_reference():
    report = compare_modes(Boltzmann, STAGED, ["vectorized", "gpu"], steps=12)
    assert report.agree, report.describe()
    live = compare_modes(Boltzmann, LIVE, "gpu", steps=4)
    assert live["gpu"].first_difference.step == 2
    walk = compare_modes(Walk, {"n": 50, "seed": 11}, "gpu", steps=5, atol=1e-12)
    assert walk.agree, walk.describe()


def test_columns_present_in_one_mode_are_listed():
    report = compare_modes(Boltzmann, dict(STAGED, spare=True), "vectorized", steps=2)
    comp = report["vectorized"]
    assert comp.agree and comp.columns_only_in_candidate == ("spare",)
    assert comp.columns_only_in_reference == ()
    assert "only in the candidate: spare" in comp.describe()


def test_comparison_helpers_cover_other_dtypes():
    import polars as pl
    from ambr.compare import _compare_columns, _compare_state, _run, _sorted

    ref = pl.DataFrame({"id": [0, 1, 2], "name": ["a", "b", "c"],
                        "big": pl.Series([1, 2, 3], dtype=pl.UInt64),
                        "small": pl.Series([1, 2, 3], dtype=pl.Int8),
                        "mixed": [1.0, 2.0, float("nan")]})
    cand = pl.DataFrame({"id": [0, 1, 2], "name": ["a", "x", "c"],
                         "big": pl.Series([1, 2, 4], dtype=pl.UInt64),
                         "small": pl.Series([1, 2, 3], dtype=pl.Int64),
                         "mixed": [1, 2, None]})
    diffs = {d.column: d for d in _compare_columns(ref, cand, ["name", "big", "small", "mixed"], 0.0, 0.0, 2)}
    assert set(diffs) == {"name", "big", "mixed"}
    assert diffs["name"].examples == ((1, "b", "x"),) and diffs["name"].max_abs_error is None
    assert diffs["big"].max_abs_error == 1.0

    # Object columns (for example a column whose cells hold arrays) are compared cell by cell.
    flags = pl.DataFrame({"id": [0, 1], "flag": [True, False]})
    objects = pl.DataFrame({"id": [0, 1], "flag": pl.Series([np.array([True, False])] * 2, dtype=pl.Object)})
    (flag,) = _compare_columns(flags, objects, ["flag"], 0.0, 0.0, 1)
    assert flag.agents == 2 and flag.max_abs_error is None
    same = pl.DataFrame({"id": [0], "o": pl.Series([np.array([1, 2])], dtype=pl.Object)})
    assert _compare_columns(same, same.clone(), ["o"], 0.0, 0.0, 1) == ()

    assert _compare_state({"a": [1, 2]}, {"a": [1, 2]}, 0.0, 0.0) == ()
    assert _compare_state({"a": [1, 2]}, {"b": [1, 2]}, 0.0, 0.0) == ("a", "b")
    assert _compare_state({"a": [1, 2]}, {"a": [1, 2, 3]}, 0.0, 0.0) == ("a",)
    assert _compare_state({"a": ["x"]}, {"a": ["y"]}, 0.0, 0.0) == ("a",)
    assert _sorted([2, "a", 1]) == (1, 2, "a")

    def approved():
        model = Aging({"n": 8, "seed": 1})
        model._fast_path_approval = "evidence"
        return model

    gpu = {"device": "gpu", "mode": "vectorized", "auto_batch": True}
    with pytest.raises(RuntimeError, match="optimised GPU loop"):
        _run(approved, gpu, 1, "off", lambda m: None)


@pytest.fixture
def untraced(monkeypatch):
    # CI runs the suite under coverage, whose tracer withholds certificates and
    # switches automatic batching off; test the path a model takes without one.
    monkeypatch.setattr("ambr._certify._interpreter_instrumented", lambda: False)
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


def test_step_observers_leave_contract_certificates_unchanged(untraced):
    def run(observe):
        model = Earnings({"n": 80, "seed": 7})
        calls = []
        if observe:
            state = _state_with_module()
            model._step_observers.append(lambda m: calls.append(state(m)))
        results = model.cpu(mode="oop").run(steps=3, contract="check", auto_batch=False)
        return _verdicts(results["contract"]), len(calls)

    plain, _ = run(False)
    observed, calls = run(True)
    assert plain[0][0] == "established"
    assert observed == plain and calls == 3


def test_check_reports_the_certificates_of_a_plain_reference_run(untraced):
    params = {"n": 80, "seed": 7}  # automatic batching needs at least 64 agents
    report = compare_modes(Earnings, params, "vectorized", steps=3, check=True,
                           state=_state_with_module())
    plain = Earnings(dict(params)).cpu(mode="oop").run(steps=3, contract="check", auto_batch=False)
    assert _verdicts(report.certificates) == _verdicts(plain["contract"])
    assert report.certificates[0].conditional_guarantee == "established"
    assert report.agree and report.results["vectorized"].info["auto_batch"]["batches"] == 3


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_reading_a_gpu_run_after_each_step_leaves_it_unchanged(untraced):
    params = {"n": 200, "seed": 1}
    report = compare_modes(Aging, params, "gpu", steps=3)
    assert report.agree, report.describe()
    plain = Aging(dict(params)).gpu().run(steps=3)
    observed = report.results["gpu"]
    assert observed.info["auto_batch"] == plain.info["auto_batch"]
    assert observed.info["auto_batch"]["batches"] == 3
    assert observed.agents.equals(plain.agents)
