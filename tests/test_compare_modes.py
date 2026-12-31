"""Step-by-step comparison of execution modes (ambr.compare_modes)."""

import numpy as np
import polars as pl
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
            self.agents.eligible = eligible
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
    assert "identical after setup and all 12 steps" in str(report)


def test_live_rule_differs_from_the_staged_port_from_step_two():
    report = compare_modes(Boltzmann, LIVE, "vectorized", steps=8)
    comp = report["vectorized"]
    assert not report.agree
    first = comp.first_difference
    assert first.step == 2 and comp.agreeing_steps >= 1
    wealth = {c.column: c for c in first.columns}["wealth"]
    assert wealth.agents > 0 and wealth.max_abs_error is None
    agent_id, ref_value, cand_value = wealth.examples[0]
    assert ref_value != cand_value
    assert first.cells >= wealth.agents
    assert "first difference after step 2" in comp.describe()


def test_check_attaches_the_reference_monitor_report():
    report = compare_modes(Boltzmann, LIVE, ["vectorized"], steps=4, check=True)
    first = report["vectorized"].first_difference
    assert len(report.certificates) == 4
    assert any(v.kind == "activation_race" for v in first.reference_violations)
    assert not any("shared random stream" in n for n in report.notes)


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
    assert first.step == 0 and first.missing_ids == (119,) and first.extra_ids == ()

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
    with pytest.raises(ValueError, match="steps must be"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=-1)
    with pytest.raises(ValueError, match="atol and rtol"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=1, rtol=-1e-9)
    with pytest.raises(ValueError, match="max_examples"):
        compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=1, max_examples=-1)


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
    walk = compare_modes(Walk, {"n": 50, "seed": 11}, "gpu", steps=5)
    assert walk.agree, walk.describe()


class Table(am.Model):
    """Replaces the agent table with ``p.table(mode, ids)`` in every step.

    ``table`` builds the whole table, so a test can choose every value,
    dtype, column and row the reference (mode ``'oop'``) and the candidate
    (mode ``'vectorized'``) leave after a step.
    """

    def setup(self):
        n = int(self.p.n)
        if self.mode == "oop":
            self.add_agents(n, agent_class=am.Agent)
        else:
            self.add_agents(n)

    def step(self):
        self.agents_df = self.p.table(self.mode, np.arange(int(self.p.n), dtype=np.int64))


def compare_tables(table, n=6, steps=1, **options):
    return compare_modes(Table, {"n": n, "seed": 1, "table": table}, "vectorized", steps=steps, **options)


def first_difference(report):
    first = report["vectorized"].first_difference
    assert not report.agree and first is not None
    return first, {c.column: c for c in first.columns}


BIG = 2 ** 53


def test_large_integers_that_differ_by_one_are_reported():
    def table(mode, ids):
        bump = (ids == 3).astype(np.int64) if mode != "oop" else 0
        return pl.DataFrame({
            "id": ids,
            "i64": pl.Series(BIG + ids + bump, dtype=pl.Int64),
            "u64": pl.Series(np.uint64(2 ** 63) + (ids + bump).astype(np.uint64), dtype=pl.UInt64),
        })

    first, cols = first_difference(compare_tables(table))
    assert set(cols) == {"i64", "u64"} and first.dtypes == ()
    for name, base in (("i64", BIG), ("u64", 2 ** 63)):
        assert cols[name].agents == 1 and cols[name].max_abs_error is None
        assert cols[name].examples == ((3, base + 3, base + 4),)
    assert "max error" not in first.describe()


def test_integer_columns_of_another_type_are_compared_exactly():
    def table(mode, ids):
        values = BIG + ids
        if mode == "oop":
            return pl.DataFrame({"id": ids, "a": pl.Series(values, dtype=pl.Int64),
                                 "b": pl.Series(values, dtype=pl.Int64)})
        return pl.DataFrame({"id": ids, "a": pl.Series(values + (ids == 2), dtype=pl.UInt64),
                             "b": pl.Series(values.astype(np.float64))})

    first, cols = first_difference(compare_tables(table))
    assert first.dtypes == (("a", "Int64", "UInt64"), ("b", "Int64", "Float64"))
    assert cols["a"].agents == 1 and cols["a"].examples[0] == (2, BIG + 2, BIG + 3)
    assert cols["a"].max_abs_error is None
    rounded = [i for i in range(6) if int(float(BIG + i)) != BIG + i]
    assert rounded and cols["b"].agents == len(rounded)
    assert [e[0] for e in cols["b"].examples] == rounded
    assert cols["b"].max_abs_error == 1.0
    assert "is Int64 in the reference and Float64 in the candidate" in first.describe()


def test_boolean_string_and_null_values_are_compared_exactly():
    def table(mode, ids):
        flag = [bool(i % 2) for i in ids]
        name = [f"a{i}" for i in ids]
        count = [None if i == 0 else int(i) for i in ids]
        x = [None if i == 0 else float(i) for i in ids]
        if mode != "oop":
            flag[1] = False
            name[2] = "a2 "
            count[0], count[4] = 0, None
            x[0] = float("nan")
        return pl.DataFrame({"id": ids, "flag": pl.Series(flag, dtype=pl.Boolean),
                             "name": pl.Series(name, dtype=pl.String),
                             "count": pl.Series(count, dtype=pl.Int64),
                             "x": pl.Series(x, dtype=pl.Float64)})

    first, cols = first_difference(compare_tables(table))
    assert first.dtypes == ()
    assert cols["flag"].examples == ((1, True, False),)
    assert cols["name"].examples == ((2, "a2", "a2 "),)
    assert cols["count"].examples == ((0, None, 0), (4, 4, None))
    (x,) = cols["x"].examples
    assert x[:2] == (0, None) and np.isnan(x[2])
    assert all(c.max_abs_error is None for c in cols.values())


def test_nan_matches_nan_and_differs_from_numbers():
    nan, inf = float("nan"), float("inf")

    def table(mode, ids):
        x = [nan, 1.0, nan, 2.0, inf, -inf] if mode == "oop" else [nan, nan, 0.5, 2.0, inf, inf]
        return pl.DataFrame({"id": ids, "x": x})

    first, cols = first_difference(compare_tables(table))
    assert [e[0] for e in cols["x"].examples] == [1, 2, 5]
    assert cols["x"].max_abs_error == inf
    first, cols = first_difference(compare_tables(table, atol=10.0))
    assert cols["x"].agents == 3


def test_dtype_differences_are_reported_even_when_values_match():
    def table(mode, ids):
        if mode == "oop":
            return pl.DataFrame({"id": ids, "n": pl.Series(ids, dtype=pl.Int64),
                                 "f": pl.Series(ids / 2, dtype=pl.Float64)})
        return pl.DataFrame({"id": ids, "n": pl.Series(ids, dtype=pl.Float64),
                             "f": pl.Series(ids / 2, dtype=pl.Float32)})

    first, cols = first_difference(compare_tables(table))
    assert cols == {}
    assert first.dtypes == (("n", "Int64", "Float64"), ("f", "Float64", "Float32"))


def test_columns_present_in_one_mode_are_a_difference():
    report = compare_modes(Boltzmann, dict(STAGED, spare=True), "vectorized", steps=2)
    comp = report["vectorized"]
    assert not comp.agree and comp.differing_steps == [0, 1, 2]
    assert comp.first_difference.columns_only_in_candidate == ("spare",)
    assert comp.first_difference.columns == ()
    assert comp.columns_only_in_candidate == ("spare",) and comp.columns_only_in_reference == ()
    assert "columns only in the candidate: spare" in comp.describe()

    # A listed column missing from a candidate is a difference too, not an error.
    def no_spare(mode, ids):
        return pl.DataFrame({"id": ids} if mode != "oop" else {"id": ids, "spare": ids})
    first, _ = first_difference(compare_tables(no_spare, columns=["spare"]))
    assert first.columns_only_in_reference == ("spare",)


def test_rows_are_paired_by_agent_id():
    def table(mode, ids):
        x = ids * 1.5
        if mode == "oop":
            return pl.DataFrame({"id": ids, "x": x})
        x = np.where(ids == 4, 9.0, x)
        return pl.DataFrame({"id": ids, "x": x}).reverse()

    first, cols = first_difference(compare_tables(table))
    assert cols["x"].examples == ((4, 6.0, 9.0),) and cols["x"].max_abs_error == 3.0

    def reordered(mode, ids):
        frame = pl.DataFrame({"id": ids, "x": ids * 1.5})
        return frame if mode == "oop" else frame.sample(fraction=1.0, shuffle=True, seed=0)

    assert compare_tables(reordered).agree

    def dropped(mode, ids):
        frame = pl.DataFrame({"id": ids, "x": ids * 1.5}).reverse()
        return frame if mode == "oop" else frame.filter(pl.col("id") != 2)

    first, cols = first_difference(compare_tables(dropped))
    assert first.missing_ids == (2,) and first.extra_ids == () and cols == {}


def test_extra_state_compares_integers_exactly_and_needs_equal_dtypes():
    def state(model):
        candidate = model.mode != "oop"
        return {"big": np.array([BIG + int(candidate)], dtype=np.int64),
                "same": np.array([2 ** 62], dtype=np.int64),
                "kind": np.array([1.0]) if candidate else np.array([1]),
                "x": np.array([0.5 + 1e-12 * candidate])}

    def table(mode, ids):
        return pl.DataFrame({"id": ids})

    first, _ = first_difference(compare_tables(table, state=state))
    assert first.state == ("big", "kind", "x")
    first, _ = first_difference(compare_tables(table, state=state, atol=1e-9))
    assert first.state == ("big", "kind")


def test_object_cells_and_unrelated_types_are_compared_by_value():
    from ambr.compare import _column_difference, _compare_state

    flags = pl.Series([True, False])
    objects = pl.Series([np.array([True, False])] * 2, dtype=pl.Object)
    differ, error = _column_difference(flags, objects, 0.0, 0.0)
    assert differ.tolist() == [True, True] and error is None
    same = pl.Series([np.array([1, 2]), None, np.array([np.nan])], dtype=pl.Object)
    assert not _column_difference(same, same.clone(), 0.0, 0.0)[0].any()
    text, numbers = pl.Series(["1", None]), pl.Series([1, None])
    assert _column_difference(text, numbers, 0.0, 0.0)[0].tolist() == [True, False]
    signed = pl.Series([-1, 2 ** 63 - 1, None], dtype=pl.Int64)
    unsigned = pl.Series([2 ** 64 - 1, 2 ** 63 - 1, None], dtype=pl.UInt64)
    assert _column_difference(signed, unsigned, 0.0, 0.0)[0].tolist() == [True, False, False]
    assert _column_difference(pl.Series([True, None]), pl.Series([1, 0]), 0.0, 0.0)[0].tolist() == [False, True]
    assert _compare_state({"a": [1, 2]}, {"b": [1, 2]}, 0.0, 0.0) == ("a", "b")
    assert _compare_state({"a": [1, 2]}, {"a": [1, 2, 3]}, 0.0, 0.0) == ("a",)
    assert _compare_state({"a": ["x"]}, {"a": ["y"]}, 0.0, 0.0) == ("a",)
    assert _compare_state({"a": np.array([{"k": 1}])}, {"a": np.array([{"k": 1}])}, 0.0, 0.0) == ()


def test_an_approved_gpu_loop_cannot_be_compared():
    from ambr.compare import _run

    class Fast(Aging):
        def _setup_gpu_fast(self):
            raise AssertionError("not reached")

        def _run_gpu_fast(self, steps):
            raise AssertionError("not reached")

    def approved():
        return Fast({"n": 8, "seed": 1}).approve_fast_path("evidence")

    gpu = {"device": "gpu", "mode": "vectorized", "auto_batch": True}
    with pytest.raises(RuntimeError, match="optimised GPU loop"):
        _run(approved, "gpu", gpu, 1, "off", lambda m: None)
    # Without the private hooks the approval selects nothing, so the general path runs.
    report = compare_modes(lambda: Aging({"n": 8, "seed": 1}).approve_fast_path("evidence"), None,
                           "vectorized", steps=1)
    assert report.agree


def test_an_error_names_the_mode_that_raised():
    def table(mode, ids):
        if mode != "oop":
            raise ZeroDivisionError("candidate failed")
        return pl.DataFrame({"id": ids})

    with pytest.raises(ZeroDivisionError) as info:
        compare_tables(table)
    notes = getattr(info.value, "__notes__", ["raised while compare_modes ran mode 'vectorized'"])
    assert notes == ["raised while compare_modes ran mode 'vectorized'"]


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
    assert observed == plain and calls == 4  # after setup and after each step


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


class Bag:
    def __init__(self, n=0):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Bag) and self.n == other.n

    def __repr__(self):
        return f"Bag({self.n})"


class PlainBag:
    """No __eq__: two runs never share an instance, so compare attributes."""

    def __init__(self, n=0):
        self.items = [n]


class Holder(am.Agent):
    def setup(self):
        self.bag = Bag(0)
        self.plain = PlainBag(0)

    def step(self):
        bag = self.bag
        bag.n += 1  # mutated in place, then published as the Agent docs ask
        self.bag = bag
        plain = self.plain
        plain.items.append(self.model.t)
        self.plain = plain
        self.partner = self.model.agents.by_id((self.id + 1) % 3)


class Holders(am.Model):
    def setup(self):
        self.add_agents(3, agent_class=Holder, w=0)
        self.counts = {"a": 0}
        self.grid = [[0], [0, 0]]  # ragged: not an array

    def step(self):
        self.agents.step()
        self.counts["a"] += 1
        self.grid[0][0] += 1


def test_mutable_cells_and_state_are_copied_when_read():
    def state(model):
        return {"counts": model.counts, "grid": model.grid, "n": model.counts["a"]}

    report = compare_modes(Holders, {"seed": 1}, "vectorized", steps=3, state=state)
    assert report.agree, report.describe()
    assert not any("cannot be copied" in n for n in report.notes)

    def differs(model):
        return {"counts": {"a": model.counts["a"] + (model.mode != "oop" and model.t == 2)}}

    report = compare_modes(Holders, {"seed": 1}, "vectorized", steps=3, state=differs)
    first = report["vectorized"].first_difference
    assert first.step == 2 and first.state == ("counts",)


def test_object_cells_keep_the_value_of_their_step():
    class Drift(Holder):
        def step(self):
            super().step()
            if self.model.mode != "oop" and self.model.t == 1 and self.id == 0:
                self.bag.n += 10

    class Drifts(Holders):
        def setup(self):
            self.add_agents(3, agent_class=Drift, w=0)
            self.counts, self.grid = {"a": 0}, [[0]]

    report = compare_modes(Drifts, {"seed": 1}, "vectorized", steps=3, columns=["bag"])
    first = report["vectorized"].first_difference
    assert first.step == 2
    (bag,) = first.columns
    # The examples keep each run's value after step 2, not after the last step.
    assert bag.examples == ((0, Bag(2), Bag(12)),)


def test_a_value_that_cannot_be_copied_is_compared_as_it_is_and_noted():
    import threading

    class Locked(am.Agent):
        def setup(self):
            self.lock = threading.Lock()

    class Locks(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=Locked, w=0)

        def step(self):
            self.agents.call("setup")

    report = compare_modes(Locks, {"seed": 1}, "vectorized", steps=1)
    assert any("column 'lock'" in n and "cannot be copied" in n for n in report.notes)


def test_tables_without_object_columns_are_not_copied(monkeypatch):
    import ambr.compare as compare

    def fail(*args, **kwargs):
        raise AssertionError("deepcopy called")

    monkeypatch.setattr(compare.copy, "deepcopy", fail)
    report = compare_modes(Boltzmann, STAGED, "vectorized", steps=2,
                           state=lambda m: {"w": m.agents.array("wealth"), "t": m.t})
    assert report.agree


def test_values_from_two_runs_compare_by_value():
    from ambr.compare import _values_equal

    a, b = PlainBag(1), PlainBag(1)
    a.self, b.self = a, b  # a cycle through the object itself
    assert _values_equal(a, b)
    b.items.append(2)
    assert not _values_equal(a, b)
    assert _values_equal({"f": pl.DataFrame({"x": [1.0]})}, {"f": pl.DataFrame({"x": [1.0]})})
    assert not _values_equal(pl.Series([1]), pl.DataFrame({"x": [1]}))
    assert _values_equal([np.float32("nan"), (1, [2])], [float("nan"), (1, [2])])
    assert not _values_equal([1], (1,)) and not _values_equal(np.array([1]), [1])
    assert _values_equal(np.array([{"k": [1]}], dtype=object), np.array([{"k": [1]}], dtype=object))
    m1, m2 = Aging({"n": 1, "seed": 1}), Aging({"n": 1, "seed": 2})
    assert _values_equal(m1, m2) and not _values_equal(m1, Boltzmann(dict(STAGED)))
    m1.setup(), m2.setup()
    first, other = m1.agents.by_id(0), m2.agents.by_id(0)
    assert _values_equal(first, other) and not _values_equal(first, Person(m2, 7))


def test_the_state_after_setup_is_compared_as_step_zero():
    report = compare_modes(Boltzmann, dict(STAGED, drop_one=True), "vectorized", steps=0)
    comp = report["vectorized"]
    assert not report.agree and comp.differing_steps == [0] and comp.agreeing_steps == 0
    assert comp.first_difference.step == 0 and comp.first_difference.missing_ids == (119,)
    assert "setup differs; agree in 0 of 0 steps; first difference after setup" in comp.describe()
    report = compare_modes(Boltzmann, dict(STAGED, drop_one=True), "vectorized", steps=2)
    assert report["vectorized"].differing_steps == [0, 1, 2]
    same = compare_modes(Boltzmann, STAGED, "vectorized", steps=0)
    assert same.agree and "identical after setup" in str(same)


def test_run_calls_step_observers_after_setup_and_after_each_step():
    model = Aging({"n": 4, "seed": 1})
    seen = []
    model._step_observers.append(lambda m: seen.append((m.t, m._agents_frame().height)))
    model.run(steps=2)
    assert seen == [(0, 4), (1, 4), (2, 4)]


def test_steps_must_be_an_integer():
    for options in ({"steps": 2.5}, {"steps": True}, {"steps": "2"}):
        with pytest.raises(TypeError, match="steps must be an integer"):
            compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", **options)
    with pytest.raises(TypeError, match="steps must be an integer"):
        compare_modes(Aging, {"n": 10, "seed": 1, "steps": 2.5}, "vectorized")
    report = compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=np.int64(2))
    assert report.steps == 2 and type(report.steps) is int and report.agree


def test_float_lists_use_the_tolerance_element_by_element():
    nan = float("nan")

    def table(mode, ids):
        xs = [[0.5 * i, 1.0] for i in ids]
        xs[4], xs[5] = [2.0, nan], [2.5, None]  # NaN and null elements match themselves
        pair = [[0.5, 0.25] for _ in ids]
        if mode != "oop":
            xs[1] = [0.5 + 1e-12, 1.0]
            xs[2] = [1.0]
            xs[3] = None
            pair[0] = [0.5, 0.25 + 2 ** -20]
        return pl.DataFrame({"id": ids, "xs": pl.Series(xs, dtype=pl.List(pl.Float64)),
                             "pair": pl.Series(pair, dtype=pl.Array(pl.Float32, 2)),
                             "ints": pl.Series([[int(i)] for i in ids], dtype=pl.List(pl.Int64))})

    first, cols = first_difference(compare_tables(table))
    assert set(cols) == {"xs", "pair"} and first.dtypes == ()
    assert [e[0] for e in cols["xs"].examples] == [1, 2, 3]
    assert cols["xs"].max_abs_error == pytest.approx(1e-12, rel=1e-3)
    assert cols["pair"].max_abs_error == 2 ** -20
    first, cols = first_difference(compare_tables(table, atol=1e-5))
    assert set(cols) == {"xs"} and [e[0] for e in cols["xs"].examples] == [2, 3]
    assert cols["xs"].max_abs_error is None


def test_zero_batch_fallback_on_single_step_model_is_noted(untraced):
    class RandomAging(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Person)

        def step(self):
            self.activate_agents(mode="random")

    # Single-step random activation falls back to the Python loop on every sweep.
    random_report = compare_modes(RandomAging, {"n": 100, "seed": 1}, "vectorized", steps=3)
    assert random_report.agree
    assert any(
        "0 automatic batches" in n and "activation_order" in n for n in random_report.notes
    )
    assert "note:" in random_report.describe()

    # Small populations also fall back with too_few_agents.
    small_report = compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=2)
    assert small_report.agree
    assert any(
        "0 automatic batches" in n and "too_few_agents" in n for n in small_report.notes
    )

    # When batches actually run, no 0-batch note is emitted.
    batched_report = compare_modes(Aging, {"n": 200, "seed": 1}, "vectorized", steps=3)
    assert batched_report.results["vectorized"].info["auto_batch"]["batches"] > 0
    assert not any("0 automatic batches" in n for n in batched_report.notes)

    # Dual-lane models run distinct step methods, so 0 batches is not flagged.
    dual_report = compare_modes(Boltzmann, STAGED, "vectorized", steps=3)
    assert dual_report.results["vectorized"].info["auto_batch"]["batches"] == 0
    assert not any("0 automatic batches" in n for n in dual_report.notes)

    # Zero-step comparisons do not run step(), so no 0-batch note is emitted.
    zero_step_report = compare_modes(Aging, {"n": 10, "seed": 1}, "vectorized", steps=0)
    assert not any("0 automatic batches" in n for n in zero_step_report.notes)
