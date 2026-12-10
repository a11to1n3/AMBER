"""Agent attribute reads and writes in the Python loop, and ``agents.random()``."""

import copy
import random

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.agent import _FrameReadCache


N = 200


class Holder(am.Agent):
    def setup(self):
        self.x = float(self.id)
        self.tags = [self.id, 0]


class Holders(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Holder)


def make_model(n=N, seed=3):
    model = Holders({"n": n, "steps": 1, "seed": seed, "show_progress": False})
    model.run()
    return model


def read_all(model, name):
    return [getattr(model.agents.by_id(i), name) for i in range(len(model.agents))]


def read_cache(model):
    return model.__dict__["_ambr_read_cache"]


# --- agents.random() -------------------------------------------------------


def test_random_draws_what_rng_choice_draws_and_leaves_the_same_stream():
    model = make_model()
    reference = copy.deepcopy(model.rng)
    ids = model.agents.ids.to_list()
    for _ in range(50):
        assert model.agents.random() == int(reference.choice(ids))
    assert model.rng.random() == reference.random()


def test_random_on_a_selection_draws_what_rng_choice_draws():
    model = make_model()
    view = model.agents.where(model.agents.x >= 150.0)
    ids = view.ids.to_list()
    assert ids == list(range(150, N))
    reference = copy.deepcopy(model.rng)
    for _ in range(30):
        assert view.random() == int(reference.choice(ids))
    assert model.rng.random() == reference.random()


def test_random_with_another_generator_uses_its_choice():
    model = make_model()
    model.rng = random.Random(1)
    reference = random.Random(1)
    ids = model.agents.ids.to_list()
    for _ in range(20):
        assert model.agents.random() == reference.choice(ids)


def test_random_on_an_empty_view_raises():
    model = make_model()
    with pytest.raises(ValueError, match="empty agent view"):
        model.agents.where(model.agents.x < 0).random()


# --- the per-frame read cache ----------------------------------------------


def test_reads_after_a_column_write_see_the_new_frame():
    model = make_model()
    # run() hands its final frame to the results; a column write replaces it.
    model.agents.x = np.arange(N, dtype=float) + 1.0
    assert read_all(model, "x") == [i + 1.0 for i in range(N)]
    assert "x" in read_cache(model).lists
    model.agents.x = np.arange(N, dtype=float) * 2.0
    assert read_all(model, "x") == [2.0 * i for i in range(N)]
    model.agents.at[[0, 1]].scatter_add(x=10.0)
    assert read_all(model, "x")[:3] == [10.0, 12.0, 4.0]


def test_the_final_frame_of_a_run_is_read_live():
    model = make_model()
    result_frame = model.population.data
    read_all(model, "x")
    assert read_cache(model).live
    result_frame.replace_column(result_frame.get_column_index("x"), pl.Series("x", [-1.0] * N))
    assert model.agents.by_id(9).x == -1.0


@pytest.mark.parametrize("hand_out", ["agents_df", "agents.frame"])
def test_reads_see_in_place_edits_of_a_handed_out_frame(hand_out):
    model = make_model()
    model.agents.x = np.arange(N, dtype=float)  # a frame no code outside AMBER holds
    read_all(model, "x")
    assert "x" in read_cache(model).lists
    frame = model.agents_df if hand_out == "agents_df" else model.agents.frame
    assert frame is model.population.data
    assert read_all(model, "x") == [float(i) for i in range(N)]
    frame.replace_column(frame.get_column_index("x"), pl.Series("x", [7.0] * N))
    assert read_all(model, "x") == [7.0] * N
    frame.insert_column(frame.width, pl.Series("y", [3.0] * N))
    assert model.agents.by_id(4).y == 3.0
    assert read_cache(model).lists == {}


def test_caching_resumes_once_the_model_replaces_a_handed_out_frame():
    model = make_model()
    model.agents_df
    model.agents.by_id(0).x = 1.5
    model._flush_pending_writes()
    assert read_all(model, "x")[:2] == [1.5, 1.0]
    assert "x" in read_cache(model).lists


def test_reads_see_pending_python_writes_before_the_cached_column():
    model = make_model()
    read_all(model, "x")
    model.agents.by_id(5).x = -1.0
    assert model.agents.by_id(5).x == -1.0
    assert model.agents.by_id(6).x == 6.0


def test_a_frame_replaced_after_a_few_reads_is_never_converted():
    model = make_model()
    for i in range(_FrameReadCache.LIST_AFTER - 1):
        assert model.agents.by_id(i).x == float(i)
    assert read_cache(model).lists == {}


def test_frames_above_the_row_limit_are_read_cell_by_cell(monkeypatch):
    monkeypatch.setattr(_FrameReadCache, "LIST_MAX_ROWS", N - 1)
    model = make_model()
    assert read_all(model, "x") == [float(i) for i in range(N)]
    assert read_cache(model).lists == {}


def test_nested_columns_are_not_converted_to_lists():
    model = make_model()
    tags = read_all(model, "tags")
    assert tags[7] == [7, 0]
    assert "tags" not in read_cache(model).lists


def test_python_loop_matches_column_updates_in_a_run():
    class Decay(am.Agent):
        def setup(self):
            self.w = 1.0 + self.id

        def step(self):
            if self.w > 50.5:
                self.w = self.w * 0.5
            else:
                self.w = self.w + 0.25

    class DecayModel(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Decay)

        def step(self):
            self.agents.step()

    model = DecayModel({"n": N, "steps": 4, "seed": 1, "show_progress": False})
    model.run()
    w = 1.0 + np.arange(N, dtype=float)
    for _ in range(4):
        w = np.where(w > 50.5, w * 0.5, w + 0.25)
    assert model.agents_df.sort("id")["w"].to_list() == w.tolist()


# --- shared random streams on the model ------------------------------------


def test_model_random_streams_keep_their_instance_keys():
    model = make_model()
    assert model.random is model.__dict__["random"]
    assert model.nprandom is model.__dict__["nprandom"]
    stream = random.Random(9)
    model.random = stream
    assert model.__dict__["random"] is stream
    assert model.random is stream


@pytest.mark.parametrize("stream", ["random", "rng", "nprandom"])
@pytest.mark.parametrize("draw", [False, True])
def test_the_contract_names_each_activation_that_reads_a_shared_stream(stream, draw):
    class Reader(am.Agent):
        def setup(self):
            self.v = 0.0

        def step(self):
            source = getattr(self.model, stream)
            if draw:
                self.v = source.random()

    class Readers(am.Model):
        def setup(self):
            self.add_agents(4, agent_class=Reader)

        def step(self):
            self.agents.step()

    result = Readers({"steps": 1, "seed": 2, "show_progress": False}).run(contract="check")
    cert = result["contract"][0]
    shared = [v for v in cert.violations if v.kind == "premise_p3_violation"]
    assert len(shared) == 1
    assert shared[0].ids == [0, 1, 2, 3]


def test_reading_a_shared_stream_in_an_agent_method_is_reported(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Picker(am.Agent):
        def setup(self):
            self.v = 0

        def step(self):
            self.v = self.model.random.randint(0, 3)

    class Pickers(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Picker)

        def step(self):
            self.agents.step()

    result = Pickers({"n": N, "steps": 1, "seed": 1, "show_progress": False}).run()
    kinds = {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]}
    assert "shared_random" in kinds
