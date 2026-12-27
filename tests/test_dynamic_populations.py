"""Dynamic populations: staged births/deaths across OOP, vectorized, and GPU lanes."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import GPU_AVAILABLE, compare_modes, execution, to_host
from ambr._keyed_rng import keyed_uniform
from ambr.population import Population

needs_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="requires CuPy and a CUDA device")


def _emulate_gpu(monkeypatch):
    monkeypatch.setattr(execution, "require_gpu", lambda: None)
    monkeypatch.setattr(execution, "get_array_module", lambda _: np)
    monkeypatch.setattr(execution, "to_device", np.copy)
    monkeypatch.setattr(execution, "to_host", np.copy)
    monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
    monkeypatch.setattr(execution, "synchronize", lambda: None)


@pytest.fixture(params=["cpu", "emulated", pytest.param("gpu", marks=needs_gpu)])
def device(request, monkeypatch):
    if request.param != "emulated":
        return request.param
    _emulate_gpu(monkeypatch)
    return "gpu"


# ---------------------------------------------------------------------------
# Basic births-only, deaths-only, simultaneous birth+death, extinction/respawn
# ---------------------------------------------------------------------------


def test_births_only_monotonic_ids_and_step_snapshot(device):
    seen_sizes: list[int] = []

    class BirthOnly(am.Model):
        def setup(self):
            self.add_agents(3, energy=np.array([1, 2, 3], dtype=np.int64))

        def step_vectorized(self):
            # Newborns staged during step() must not appear until step boundary.
            self.spawn_agents(2, energy=np.array([10, 20], dtype=np.int64))
            seen_sizes.append(len(self.agents))

    m = BirthOnly({"seed": 7, "show_progress": False})
    res = m.run(steps=3, device=device)

    assert seen_sizes == [3, 5, 7]
    df = res.agents
    assert df.height == 9
    assert df["id"].to_list() == list(range(9))
    assert df["step"].to_list() == [0, 0, 0, 0, 0, 1, 1, 2, 2]
    assert df["energy"].to_list() == [1, 2, 3, 10, 20, 10, 20, 10, 20]


def test_deaths_only_all_input_forms_and_idempotency():
    class Person(am.Agent):
        def setup(self):
            self.energy = 1

    class RemovalHarness(am.Model):
        def setup(self):
            self.add_agents(10, agent_class=Person)

    m = RemovalHarness({"seed": 1, "show_progress": False})
    m._ensure_setup()
    # Single int ID + duplicate ID
    m.remove_agents(0)
    m.remove_agents(0)
    assert m.agents_df["id"].to_list() == list(range(1, 10))
    # Single Agent + already-removed Agent
    a1 = m.agents.by_id(1)
    m.remove_agents(a1)
    m.remove_agents(a1)
    assert m.agents_df["id"].to_list() == list(range(2, 10))
    # List of Agents + IDs mixed with already-dead ID
    m.remove_agents([m.agents.by_id(2), m.agents.by_id(3)])
    m.remove_agents([0, 2, 4, 4, 999])
    assert m.agents_df["id"].to_list() == [5, 6, 7, 8, 9]
    # FilteredAgentList view
    m.remove_agents(m.agents.where(pl.col("id") == 5))
    assert m.agents_df["id"].to_list() == [6, 7, 8, 9]
    # Series of IDs
    m.remove_agents(pl.Series([6]))
    assert m.agents_df["id"].to_list() == [7, 8, 9]
    # Boolean mask (positional and keyword)
    m.remove_agents([True, False, False])
    assert m.agents_df["id"].to_list() == [8, 9]
    m.remove_agents(mask=pl.Series([False, True]))
    assert m.agents_df["id"].to_list() == [8]
    # No-op forms
    m.remove_agents()
    m.remove_agents([])
    assert m.agents_df["id"].to_list() == [8]


def test_simultaneous_birth_and_death_ordering_and_flush(device):
    flushed_reports: list[dict[str, int]] = []

    class SimBirthDeath(am.Model):
        def setup(self):
            self.add_agents(4, energy=np.array([0, 1, 2, 0], dtype=np.int64))

        def step_vectorized(self):
            # Spawn before remove: removals must run first so newborns survive.
            self.spawn_agents(2, energy=np.array([5, 6], dtype=np.int64))
            energy = self.agents.array("energy")
            self.remove_agents(mask=energy <= 0)
            self.remove_agents(ids=[2])
            if self.t == 0:
                flushed_reports.append(self.flush_population_changes())
                assert len(self.agents) == 3

    m = SimBirthDeath({"seed": 3, "show_progress": False})
    res = m.run(steps=2, device=device)

    assert flushed_reports == [{"removed": 3, "spawned": 2}]
    df = res.agents
    assert df["id"].to_list() == [1, 4, 5, 6, 7]
    assert df["energy"].to_list() == [1, 5, 6, 5, 6]
    # Step 0 had IDs 0,2,3 removed and 4,5 born; step 1 removed 5? Wait:
    # energy at start of step 1 is [1, 5, 6] (ids [1, 4, 5]), none <= 0,
    # remove_agents(ids=[2]) is a no-op since 2 is already dead.
    assert df["step"].to_list() == [0, 0, 0, 1, 1]


def test_extinction_to_zero_and_respawn_preserves_schema_and_ids(device):
    sizes: list[int] = []

    class BoomBust(am.Model):
        def setup(self):
            self.add_agents(
                3,
                energy=np.array([1.0, 2.0, 3.0], dtype=np.float32),
                age=np.array([10, 20, 30], dtype=np.int32),
            )

        def step_vectorized(self):
            sizes.append(len(self.agents))
            if self.t == 0:
                # Extinction to zero.
                self.remove_agents(mask=self.agents.energy > 0)
            elif self.t == 1:
                # Step while extinct (N == 0) must be safe.
                assert len(self.agents) == 0
                self.remove_agents(ids=[0, 1, 2])
                self.remove_agents(mask=self.agents.energy > 0)
                self.agents.energy = 99.0
            elif self.t == 2:
                # Respawn from N == 0 with IDs strictly above dead IDs (0,1,2).
                self.spawn_agents(
                    2,
                    energy=np.array([4.5, 5.5], dtype=np.float32),
                    age=np.array([0, 1], dtype=np.int32),
                )

    m = BoomBust({"seed": 5, "show_progress": False})
    res = m.run(steps=4, device=device)

    assert sizes == [3, 0, 0, 2]
    df = res.agents
    assert df.columns == ["id", "step", "energy", "age"]
    assert df.schema["id"] == pl.Int64
    assert df.schema["step"] == pl.Int64
    assert df.schema["energy"] == pl.Float32
    assert df.schema["age"] == pl.Int32
    assert df["id"].to_list() == [3, 4]
    assert df["step"].to_list() == [2, 2]
    assert df["energy"].to_list() == [4.5, 5.5]
    assert df["age"].to_list() == [0, 1]


def test_extinction_to_zero_and_respawn_oop():
    class Critter(am.Agent):
        def setup(self):
            self.energy = 1.0

    class OOPBoomBust(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=Critter)

        def step_oop(self):
            if self.t == 0:
                self.remove_agents(list(self.agents))
            elif self.t == 1:
                assert len(self.agents) == 0
            elif self.t == 2:
                self.spawn_agents(2, energy=7.5)

    m = OOPBoomBust({"seed": 2, "show_progress": False})
    res = m.run(steps=4, mode="oop")
    assert len(m.agents) == 2
    assert all(isinstance(a, Critter) for a in m.agents)
    assert res.agents["id"].to_list() == [3, 4]
    assert res.agents["energy"].to_list() == [7.5, 7.5]


def test_validation_and_failed_step_clears_staged_queues():
    class M(am.Model):
        def setup(self):
            self.add_agents(3, energy=np.array([1, 2, 3], dtype=np.int64))
            self.should_fail = False

        def step_vectorized(self):
            self.spawn_agents(2, energy=9)
            self.remove_agents(ids=[0])
            if self.should_fail:
                raise RuntimeError("boom")

    m = M({"seed": 1, "show_progress": False})
    m._ensure_setup()
    with pytest.raises(TypeError):
        m.spawn_agents(True, energy=1)
    with pytest.raises(ValueError):
        m.spawn_agents(-1, energy=1)
    with pytest.raises(ValueError):
        m.spawn_agents(2, id=[10, 11], energy=1)
    with pytest.raises(ValueError):
        m.spawn_agents(2, step=0, energy=1)
    with pytest.raises(ValueError):
        m.spawn_agents(2, energy=[1, 2, 3])
    with pytest.raises(ValueError):
        m.remove_agents(0, mask=[True, False, False])
    with pytest.raises(TypeError):
        m.remove_agents(True)
    with pytest.raises(TypeError):
        m.remove_agents(mask=[1, 0, 0])
    with pytest.raises(ValueError):
        m.remove_agents(mask=[True, False])

    m.should_fail = True
    with pytest.raises(RuntimeError, match="boom"):
        m.run_step()
    assert m._staged_spawns == []
    assert m._staged_removals == []
    assert m.agents_df["id"].to_list() == [0, 1, 2]

    m.should_fail = False
    m.run_step()
    assert m.agents_df["id"].to_list() == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# GPU device-residency regression test (zero per-step host Polars rebuilds)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_real_gpu", [False, pytest.param(True, marks=needs_gpu)])
def test_gpu_dynamic_population_stays_device_resident(monkeypatch, use_real_gpu):
    if not use_real_gpu:
        _emulate_gpu(monkeypatch)

    orig_replace = Population.replace_frame
    orig_sync = execution.sync_all_device_columns
    state = {"after_setup": False, "in_run_step": False}
    host_rebuilds_in_run_step = 0
    total_rebuilds_after_setup = 0
    syncs_in_run_step = 0

    def spy_replace(self, df, columns=None, *, changed=None):
        nonlocal host_rebuilds_in_run_step, total_rebuilds_after_setup
        if state["after_setup"]:
            total_rebuilds_after_setup += 1
        if state["in_run_step"]:
            host_rebuilds_in_run_step += 1
        return orig_replace(self, df, columns, changed=changed)

    def spy_sync(model, *, dirty_only=False):
        nonlocal syncs_in_run_step
        if state["in_run_step"]:
            syncs_in_run_step += 1
        return orig_sync(model, dirty_only=dirty_only)

    class ResidentDynamic(am.Model):
        model_reporters = {
            "n": lambda m: len(m.agents),
            "total_energy": lambda m: float(m.agents.energy.sum()),
        }

        def setup(self):
            self.add_agents(
                8,
                energy=np.arange(1, 9, dtype=np.float64),
                wealth=np.arange(10, 18, dtype=np.int64),
            )
            state["after_setup"] = True

        def run_step(self):
            state["in_run_step"] = True
            try:
                return super().run_step()
            finally:
                state["in_run_step"] = False

        def step_vectorized(self):
            if self.t == 5:
                # Extinction to zero.
                self.remove_agents(mask=self.agents.energy > -1e9)
                return
            if self.t == 6:
                # Respawn from zero.
                self.spawn_agents(3, energy=np.array([2.0, 4.0, 6.0]), wealth=5)
                return
            if len(self.agents) == 0:
                return
            # Device-resident column reads, whole-column write, set, scatter_add.
            e = self.agents.array("energy")
            self.agents.set(energy=e - 1.5)
            ids = self.agents.id
            self.agents.at[ids].scatter_add(wealth=1)
            self.remove_agents(mask=self.agents.energy <= 0)
            if self.t % 2 == 0:
                self.spawn_agents(2, energy=5.0, wealth=10)

    cpu_res = ResidentDynamic({"seed": 11, "show_progress": False}).run(steps=10, device="cpu")

    state["after_setup"] = False
    state["in_run_step"] = False
    monkeypatch.setattr(Population, "replace_frame", spy_replace)
    monkeypatch.setattr(execution, "sync_all_device_columns", spy_sync)
    monkeypatch.setattr("ambr.model.sync_all_device_columns", spy_sync)
    gpu_model = ResidentDynamic({"seed": 11, "show_progress": False})
    gpu_res = gpu_model.run(steps=10, device="gpu")

    assert host_rebuilds_in_run_step == 0
    assert syncs_in_run_step == 0
    assert total_rebuilds_after_setup == 1
    assert gpu_res.model.equals(cpu_res.model)
    assert gpu_res.agents.equals(cpu_res.agents)
    assert gpu_res.agents.schema == cpu_res.agents.schema


def test_gpu_fallback_for_non_resident_column_and_widening(monkeypatch):
    _emulate_gpu(monkeypatch)

    class FallbackModel(am.Model):
        def setup(self):
            self.add_agents(
                4,
                energy=np.array([1, 2, 3, 4], dtype=np.int64),
                tag=["a", "b", "c", "d"],
            )

        def step_vectorized(self):
            self.remove_agents(mask=self.agents.energy <= 1)
            if self.t == 0:
                # Omits ``tag`` and widens ``energy`` to Float64 -> fallback cleanly.
                self.spawn_agents(2, energy=2.5)
            else:
                self.spawn_agents(1, energy=3.0, tag="new")

    cpu_res = FallbackModel({"seed": 9, "show_progress": False}).run(steps=2, device="cpu")
    gpu_res = FallbackModel({"seed": 9, "show_progress": False}).run(steps=2, device="gpu")
    assert gpu_res.agents.equals(cpu_res.agents)
    assert gpu_res.agents.schema == cpu_res.agents.schema


# ---------------------------------------------------------------------------
# Step-by-step parity via am.compare_modes
# ---------------------------------------------------------------------------


class BirthDeathAgent(am.Agent):
    def setup(self):
        self.energy = 2

    def step(self):
        if self.model.t == 4:
            self.model.remove_agents(self)
            return
        if self.energy <= 1 and self.draw("die") < 0.5:
            self.model.remove_agents(self)
            return
        self.energy = self.energy - 1
        if self.draw("birth") < 0.45:
            self.model.spawn_agents(1, energy=3)


class KeyedBirthDeath(am.Model):
    def setup(self):
        n = int(self.p.n)
        energy = np.full(n, 2, dtype=np.int64)
        if self.mode == "oop":
            self.add_agents(n, agent_class=BirthDeathAgent, energy=energy)
        else:
            self.add_agents(n, energy=energy)

    def step_oop(self):
        # Random activation proves staged spawns/deaths are order-independent.
        self.activate_agents("random")

    def step_vectorized(self):
        if len(self.agents) == 0:
            if self.t == 5:
                self.spawn_agents(2, energy=np.array([4, 4], dtype=np.int64))
            return
        if self.t == 4:
            # Simultaneous extinction to zero.
            self.remove_agents(mask=self.agents.energy > -1000)
            return
        ids_host = np.asarray(to_host(self.agents.array("id")), dtype=np.int64)
        energy_host = np.asarray(to_host(self.agents.array("energy")), dtype=np.int64)
        die_u = np.array([
            keyed_uniform(self._keyed_seed, self.t, int(aid), "die", 0)
            for aid in ids_host
        ])
        dying = (energy_host <= 1) & (die_u < 0.5)
        self.remove_agents(mask=dying)
        survivors = ~dying
        self.agents.energy = self.xp.asarray(energy_host - 1, dtype=self.xp.int64)
        birth_u = np.array([
            keyed_uniform(self._keyed_seed, self.t, int(aid), "birth", 0)
            for aid in ids_host[survivors]
        ])
        n_births = int(np.sum(birth_u < 0.45))
        if n_births > 0:
            self.spawn_agents(n_births, energy=3)


class KeyedBirthDeathWithRespawn(KeyedBirthDeath):
    def step_oop(self):
        if self.t == 5 and len(self.agents) == 0:
            self.spawn_agents(2, energy=np.array([4, 4], dtype=np.int64))
            return
        super().step_oop()


def test_compare_modes_dynamic_population_cpu_and_emulated_gpu(monkeypatch):
    _emulate_gpu(monkeypatch)
    monkeypatch.setattr("ambr.compare.GPU_AVAILABLE", True)
    report = compare_modes(
        KeyedBirthDeathWithRespawn,
        {"n": 12, "steps": 7},
        against=[
            {"name": "vectorized", "device": "cpu", "mode": "vectorized"},
            {"name": "emulated_gpu", "device": "gpu", "mode": "vectorized"},
        ],
        reference="oop",
    )
    assert report.agree, report.describe()
    # Confirm extinction occurred at step 5 and respawn resumed with monotonic IDs.
    assert report.results["oop"].agents["id"].min() > 11


@needs_gpu
def test_compare_modes_dynamic_population_real_gpu():
    report = compare_modes(
        KeyedBirthDeathWithRespawn,
        {"n": 12, "steps": 7},
        against=["vectorized", "gpu"],
        reference="oop",
    )
    assert report.agree, report.describe()


# ---------------------------------------------------------------------------
# Contract monitor integration
# ---------------------------------------------------------------------------


def test_contract_distinguishes_staged_vs_unguarded_population_changes(device, tmp_path):
    class StagedModel(am.Model):
        def setup(self):
            self.add_agents(4, energy=np.array([1, 2, 3, 4], dtype=np.int64))

        def step_vectorized(self):
            e = self.agents.energy
            dying = e <= 1
            self.agents.energy = e - 1
            self.remove_agents(mask=dying)
            self.spawn_agents(2, energy=5)

    res = StagedModel({"seed": 1, "show_progress": False}).run(
        steps=2, device=device, contract="check"
    )
    cert = res["contract"][0]
    assert cert.ok
    assert cert.clean
    assert cert.staged_births == 2
    assert cert.staged_deaths == 1
    assert cert.conditional_guarantee == "not_established"
    assert "staged population changes" in (cert.certification_reason or "")
    assert any("spawn_agents" in item for item in cert.observed_scope)

    # Verify RunResults.save() serializes staged_births / staged_deaths.
    out_dir = tmp_path / "run_out"
    res.save(out_dir)
    loaded = am.RunResults.load(out_dir)
    assert loaded["contract"][0]["staged_births"] == 2
    assert loaded["contract"][0]["staged_deaths"] == 1


def test_contract_still_warns_unguarded_and_mixed_mutations():
    class MixedModel(am.Model):
        def setup(self):
            self.add_agents(4, agent_class=am.Agent, energy=2)

        def step_oop(self):
            self.spawn_agents(1, energy=2)
            # Unguarded direct removal must still trigger population_mutation.
            self.agents.by_id(0).remove()

    res = MixedModel({"seed": 1, "show_progress": False}).run(
        steps=1, mode="oop", contract="check"
    )
    cert = res["contract"][0]
    assert cert.ok
    assert not cert.clean
    assert cert.staged_births == 1
    assert cert.staged_deaths == 0
    pop_warnings = [v for v in cert.violations if v.kind == "population_mutation"]
    assert len(pop_warnings) == 1
    assert pop_warnings[0].ids == [0]


def test_contract_raise_still_catches_errors_during_staged_birth_death():
    class BadStagedModel(am.Model):
        def setup(self):
            self.add_agents(4, energy=np.array([1, 2, 3, 4], dtype=np.int64))

        def step_vectorized(self):
            # Duplicate write error on energy must still fail contract="raise".
            self.agents.energy = self.agents.energy + 1
            self.agents.energy = self.agents.energy + 1
            self.spawn_agents(1, energy=5)
            self.remove_agents(ids=[0])

    with pytest.raises(am.ContractViolationError):
        BadStagedModel({"seed": 1, "show_progress": False}).run(
            steps=1, contract="raise"
        )
