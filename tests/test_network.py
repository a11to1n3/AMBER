"""ambr.Network: CSR agent networks whose aggregations match the Python loop."""

import math

import networkx as nx
import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.gpu import GPU_AVAILABLE, to_host

PARAMS = {"steps": 1, "seed": 3, "show_progress": False}


class _Plain(am.Model):
    def setup(self):
        n = self.p.get("n", 6)
        self.add_agents(n, **self.p.get("columns", {}))


def _model(n=6, **columns):
    model = _Plain({**PARAMS, "n": n, "columns": columns})
    model.setup()
    return model


def _python_sum(graph, ids, values, weight=None, predecessors=False):
    """The reference loop: neighbours in networkx order, one addition at a time."""
    position = {agent: row for row, agent in enumerate(ids)}
    result = []
    for agent in ids:
        neighbours = graph.predecessors(agent) if predecessors else graph.neighbors(agent)
        total = 0
        for other in neighbours:
            if other not in position:
                continue
            value = values[position[other]]
            if weight is not None:
                value = value * graph.edges[(other, agent) if predecessors else (agent, other)].get(weight, 1.0)
            total += value
        result.append(total)
    return result


def _python_extreme(graph, ids, values, pick):
    position = {agent: row for row, agent in enumerate(ids)}
    out = []
    for agent in ids:
        found = [values[position[o]] for o in graph.neighbors(agent) if o in position]
        out.append(pick(found) if found else None)
    return out


def _same_floats(left, right):
    """Equal bit for bit, NaN included."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return left.shape == right.shape and left.view(np.int64).tolist() == right.view(np.int64).tolist()


def _random_graph(n, edges, seed, directed=False):
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(n))
    for a, b in rng.integers(0, n, size=(edges, 2)).tolist():
        graph.add_edge(a, b, w=float(rng.uniform(-2, 2)))
    return graph


SPECIAL = [0.1, -0.0, 0.0, float("nan"), 1e308, -1e308, float("inf"), 3.0, -2.5, 7e-300]


@pytest.mark.parametrize("directed", [False, True])
def test_sums_and_means_equal_the_python_loop(directed):
    n = 60
    graph = _random_graph(n, 400, seed=1, directed=directed)
    rng = np.random.default_rng(2)
    x = rng.normal(size=n) * 10.0 ** rng.integers(-20, 20, size=n)
    k = rng.integers(-(10 ** 12), 10 ** 12, size=n)
    model = _model(n, x=x, k=k)
    network = am.Network.from_networkx(model, graph, weight="w")
    ids = model.agents_df["id"].to_list()
    xs, ks = x.tolist(), k.tolist()

    assert _same_floats(network.sum("x"), _python_sum(graph, ids, xs))
    assert network.sum("k").tolist() == _python_sum(graph, ids, ks)
    assert _same_floats(network.sum("x", weighted=True), _python_sum(graph, ids, xs, "w"))
    counts = [len(list(graph.neighbors(a))) for a in ids]
    assert network.count().tolist() == counts
    expected = [t / c if c else math.nan for t, c in zip(_python_sum(graph, ids, xs), counts)]
    assert _same_floats(network.mean("x"), expected)
    expected = [t / c if c else math.nan for t, c in zip(_python_sum(graph, ids, ks), counts)]
    assert _same_floats(network.mean("k"), expected)
    if directed:
        assert _same_floats(
            network.sum("x", direction="in"), _python_sum(graph, ids, xs, predecessors=True)
        )
        assert network.count(direction="in").tolist() == [len(list(graph.predecessors(a))) for a in ids]


def test_neighbours_follow_networkx_order():
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    graph.add_edges_from([(1, 2), (0, 2), (3, 2), (2, 2), (0, 1)])
    model = _model(4)
    network = am.Network.from_networkx(model, graph)
    for agent in range(4):
        assert network.neighbors(agent) == list(graph.neighbors(agent))

    built = am.Network(model, [1, 0, 3, 2, 0], [2, 2, 2, 2, 1])
    for agent in range(4):
        assert built.neighbors(agent) == list(graph.neighbors(agent))
    assert built.num_edges == graph.number_of_edges() == 5


def test_edits_follow_networkx_semantics():
    model = _model(5, x=[1.0, 2.0, 4.0, 8.0, 16.0])
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    network = am.Network(model)

    steps = [
        ("add", [(0, 1, 1.0), (0, 2, 2.0), (1, 0, 5.0)]),
        ("add", [(3, 0, 1.5), (4, 4, 2.0)]),
        ("remove", [(2, 0)]),
        ("add", [(0, 2, 0.5)]),
    ]
    for action, edges in steps:
        if action == "add":
            for a, b, w in edges:
                graph.add_edge(a, b, weight=w)
            network.add_edges([e[0] for e in edges], [e[1] for e in edges], [e[2] for e in edges])
        else:
            graph.remove_edges_from([(a, b) for a, b in edges])
            network.remove_edges([e[0] for e in edges], [e[1] for e in edges])
        for agent in range(5):
            assert network.neighbors(agent) == list(graph.neighbors(agent))
        ids = list(range(5))
        xs = [1.0, 2.0, 4.0, 8.0, 16.0]
        assert _same_floats(network.sum("x", weighted=True), _python_sum(graph, ids, xs, "weight"))
    assert network.weighted and not network.directed
    back = network.to_networkx()
    assert sorted(back.edges(data="weight")) == sorted(graph.edges(data="weight"))


@pytest.mark.parametrize("directed", [False, True])
def test_repeated_edges_keep_the_first_position_and_the_last_weight(directed):
    n = 50
    rng = np.random.default_rng(5)
    sources, targets = rng.integers(0, n, 2000), rng.integers(0, n, 2000)
    weights = rng.normal(size=2000)
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(n))
    for a, b, w in zip(sources.tolist(), targets.tolist(), weights.tolist()):
        graph.add_edge(a, b, weight=w)
    model = _model(n, x=rng.normal(size=n))
    network = am.Network(model, sources[:700], targets[:700], weights[:700], directed=directed)
    network.add_edges(sources[700:], targets[700:], weights[700:])
    for agent in range(n):
        assert network.neighbors(agent) == list(graph.neighbors(agent))
    assert sorted(network.to_networkx().edges(data="weight")) == sorted(graph.edges(data="weight"))
    xs = model.agents_df["x"].to_list()
    assert _same_floats(network.sum("x", weighted=True), _python_sum(graph, list(range(n)), xs, "weight"))


def test_weights_added_later_make_the_network_weighted():
    model = _model(3, x=[1.0, 2.0, 3.0])
    network = am.Network(model, [0, 1], [1, 2])
    with pytest.raises(ValueError, match="no edge weights"):
        network.sum("x", weighted=True)
    network.add_edges([0], [2], [0.5])
    assert network.sum("x", weighted=True).tolist() == [2.0 + 1.5, 1.0 + 3.0, 2.0 + 0.5]


@pytest.mark.parametrize("directed", [False, True])
def test_adding_an_existing_edge_without_a_weight_keeps_its_weight(directed):
    model = _model(3, x=[1.0, 2.0, 3.0])
    network = am.Network(model, [0, 0], [1, 2], [5.0, 7.0], directed=directed)
    network.add_edges([0, 1], [1, 2])  # (0, 1) exists; (1, 2) is new
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_edge(0, 1, weight=5.0)
    graph.add_edge(0, 2, weight=7.0)
    graph.add_edge(0, 1)
    graph.add_edge(1, 2, weight=1.0)
    assert sorted(network.to_networkx().edges(data="weight")) == sorted(graph.edges(data="weight"))
    assert network.sum("x", weighted=True)[0] == 2.0 * 5.0 + 3.0 * 7.0


def test_an_empty_weight_list_makes_the_network_weighted():
    model = _model(3, x=[1.0, 2.0, 3.0])
    network = am.Network(model, [], [], [])
    assert network.weighted
    assert network.sum("x", weighted=True).tolist() == [0.0, 0.0, 0.0]
    network.add_edges([0], [1])
    assert network.sum("x", weighted=True).tolist() == [2.0, 1.0, 0.0]


def test_min_and_max_follow_python_min_and_max():
    n = 40
    graph = _random_graph(n, 160, seed=5)
    rng = np.random.default_rng(6)
    x = rng.choice(np.array(SPECIAL), size=n)
    k = rng.integers(-5, 5, size=n)
    model = _model(n, x=x, k=k, b=k > 0)
    network = am.Network.from_networkx(model, graph)
    ids = model.agents_df["id"].to_list()
    for pick, method in ((min, network.min), (max, network.max)):
        expected = _python_extreme(graph, ids, x.tolist(), pick)
        assert _same_floats(method("x"), [math.nan if v is None else v for v in expected])
        expected = _python_extreme(graph, ids, k.tolist(), pick)
        assert method("k", empty=-99).tolist() == [-99 if v is None else v for v in expected]
        expected = _python_extreme(graph, ids, (k > 0).tolist(), pick)
        assert method("b", empty=False).tolist() == [False if v is None else v for v in expected]


def test_signed_zero_and_nan_order():
    model = _model(5, x=[5.0, 0.0, -0.0, float("nan"), 1.0])
    network = am.Network(model, [0, 0, 0, 4, 4, 2, 2], [1, 2, 3, 3, 1, 3, 0])
    # Agent 0: neighbours 1, 2, 3 -> min() keeps 0.0 (first of equal values) and ignores a later NaN.
    # Agent 4: neighbours 3, 1 -> NaN first, so min() returns NaN.
    result = network.min("x")
    values = [5.0, 0.0, -0.0, float("nan"), 1.0]
    for agent in range(5):
        found = [values[j] for j in network.neighbors(agent)]
        assert _same_floats([result[agent]], [min(found) if found else math.nan])


def test_integer_columns_need_an_integer_empty_for_isolated_agents():
    model = _model(3, k=[1, 2, 3])
    network = am.Network(model, [0], [1])
    with pytest.raises(ValueError, match="no neighbours"):
        network.min("k")
    assert network.max("k", empty=0).tolist() == [2, 1, 0]
    assert _same_floats(network.mean("k"), [2.0, 1.0, math.nan])
    assert network.mean("k", empty=0.0).tolist() == [2.0, 1.0, 0.0]


def test_integer_sums_are_exact_or_raise():
    big = 2 ** 62
    # Agent 3's partial sum passes 2**63 before the last neighbour brings it back.
    model = _model(4, k=np.array([big, big, -big, 0], dtype=np.int64))
    network = am.Network(model, [3, 3, 3], [0, 1, 2])
    assert network.sum("k").tolist() == [0, 0, 0, big + big - big]
    model = _model(3, k=np.array([big, big, big], dtype=np.int64))
    with pytest.raises(OverflowError, match="does not fit"):
        am.Network(model, [0, 0], [1, 2]).sum("k")
    # Means of totals beyond 2**53 divide exactly, as Python divides ints.
    odd = 2 ** 60 + 1
    model = _model(4, k=np.array([0, odd, odd + 2, odd + 4], dtype=np.int64))
    mean = am.Network(model, [0, 0, 0], [1, 2, 3]).mean("k")
    assert mean[0] == (3 * odd + 6) / 3
    assert mean[0] != float(3 * odd + 6) / 3 or (3 * odd + 6) / 3 == float(3 * odd + 6) / 3


def test_population_changes_drop_and_add_rows():
    model = _model(4, x=[1.0, 2.0, 4.0, 8.0])
    network = am.Network(model, [0, 0, 1], [1, 3, 2])
    assert network.sum("x").tolist() == [10.0, 5.0, 2.0, 1.0]
    model.agents_df = model.agents_df.filter(pl.col("id") != 3)
    assert network.sum("x").tolist() == [2.0, 5.0, 2.0]
    with pytest.raises(KeyError):
        network.neighbors(3)
    # Edges refer to ids: a new agent that takes id 3 has agent 3's edges.
    model.add_agents(1, x=100.0)
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    assert network.sum("x").tolist() == [102.0, 5.0, 2.0, 1.0]
    model.add_agents(1, x=1000.0)
    assert network.sum("x").tolist() == [102.0, 5.0, 2.0, 1.0, 0.0]


def test_values_can_be_an_array_and_rows_follow_the_frame_order():
    model = _model(3, x=[1.0, 2.0, 3.0])
    network = am.Network(model, [0, 1], [1, 2])
    model.agents_df = model.agents_df.sort("id", descending=True)
    assert model.agents_df["id"].to_list() == [2, 1, 0]
    assert network.sum("x").tolist() == [2.0, 4.0, 2.0]
    assert network.sum(np.array([10.0, 20.0, 30.0])).tolist() == [20.0, 40.0, 20.0]
    with pytest.raises(ValueError, match="one entry per agent"):
        network.sum(np.ones(2))


def test_inputs_are_validated_and_copied():
    model = _model(3, x=[1.0, 2.0, 3.0], s=["a", "b", "c"], m=[1.0, None, 2.0])
    sources = np.array([0, 1])
    network = am.Network(model, sources, np.array([1, 2]))
    sources[0] = 2
    assert network.neighbors(0) == [1]
    with pytest.raises(TypeError):
        am.Network(model, [0.5], [1])
    with pytest.raises(ValueError, match="same length"):
        am.Network(model, [0, 1], [1])
    with pytest.raises(TypeError, match="cannot aggregate"):
        network.sum("s")
    with pytest.raises(ValueError, match="missing values"):
        network.sum("m")
    with pytest.raises(KeyError):
        network.sum("nope")
    with pytest.raises(ValueError, match="direction"):
        network.sum("x", direction="up")
    with pytest.raises(TypeError, match="multigraph"):
        am.Network.from_networkx(model, nx.MultiGraph())
    with pytest.raises(TypeError, match="integer agent ids"):
        am.Network.from_networkx(model, nx.Graph([("a", "b")]))


class _Opinion(am.Model):
    def setup(self):
        n = 200
        self.add_agents(n, opinion=np.linspace(-1.0, 1.0, n))
        graph = nx.watts_strogatz_graph(n, 6, 0.2, seed=4)
        self.network = am.Network.from_networkx(self, graph)

    def step(self):
        self.agents.opinion = 0.5 * self.agents.array("opinion") + 0.5 * self.network.mean(
            "opinion", empty=0.0
        )


def _opinion_reference(steps):
    n = 200
    graph = nx.watts_strogatz_graph(n, 6, 0.2, seed=4)
    x = np.linspace(-1.0, 1.0, n).tolist()
    for _ in range(steps):
        means = []
        for agent in range(n):
            total, count = 0, 0
            for other in graph.neighbors(agent):
                total += x[other]
                count += 1
            means.append(total / count if count else 0.0)
        x = [0.5 * a + 0.5 * b for a, b in zip(x, means)]
    return x


def test_a_vectorized_model_matches_the_python_loop_on_cpu():
    model = _Opinion({**PARAMS, "steps": 5})
    model.cpu(mode="vectorized").run()
    assert _same_floats(model.agents_df.sort("id")["opinion"].to_numpy(), _opinion_reference(5))


@pytest.mark.skipif(not GPU_AVAILABLE, reason="CUDA/CuPy not available")
def test_a_gpu_run_matches_the_cpu_bit_for_bit():
    model = _Opinion({**PARAMS, "steps": 5})
    model.gpu().run()
    assert _same_floats(model.agents_df.sort("id")["opinion"].to_numpy(), _opinion_reference(5))


@pytest.mark.skipif(not GPU_AVAILABLE, reason="CUDA/CuPy not available")
def test_gpu_aggregations_match_the_cpu_bit_for_bit():
    import cupy as cp

    n = 300
    graph = _random_graph(n, 2000, seed=9, directed=True)
    rng = np.random.default_rng(10)
    x = np.concatenate([rng.normal(size=n - len(SPECIAL)), np.array(SPECIAL)])
    k = rng.integers(-(10 ** 15), 10 ** 15, size=n)
    model = _model(n, x=x, k=k, b=k > 0)
    network = am.Network.from_networkx(model, graph, weight="w")
    for direction in ("out", "in"):
        for name in ("x", "k"):
            cpu_values = model.agents_df[name].to_numpy()
            gpu_values = cp.asarray(cpu_values)
            assert _same_floats(
                to_host(network.sum(gpu_values, direction=direction)).astype(np.float64),
                network.sum(cpu_values, direction=direction).astype(np.float64),
            )
            assert to_host(network.sum(gpu_values, direction=direction)).tolist() == network.sum(
                cpu_values, direction=direction
            ).tolist() or name == "x"
            assert _same_floats(
                to_host(network.sum(gpu_values, weighted=True, direction=direction)),
                network.sum(cpu_values, weighted=True, direction=direction),
            )
            assert _same_floats(
                to_host(network.mean(gpu_values, direction=direction)),
                network.mean(cpu_values, direction=direction),
            )
            assert _same_floats(
                to_host(network.mean(gpu_values, weighted=True, direction=direction)),
                network.mean(cpu_values, weighted=True, direction=direction),
            )
        for method in ("min", "max"):
            assert _same_floats(
                to_host(getattr(network, method)(cp.asarray(x), direction=direction)),
                getattr(network, method)(x, direction=direction),
            )
            assert to_host(getattr(network, method)(cp.asarray(k), direction=direction, empty=0)).tolist() == (
                getattr(network, method)(k, direction=direction, empty=0).tolist()
            )
            flags = k > 0
            assert to_host(getattr(network, method)(cp.asarray(flags), direction=direction, empty=0)).tolist() == (
                getattr(network, method)(flags, direction=direction, empty=0).tolist()
            )


class _Racer(am.Agent):
    def step(self):
        self.model.agents.by_id(0).x = self.id


class _NetworkRace(am.Model):
    def setup(self):
        self.add_agents(3, agent_class=_Racer, x=0)
        self.network = am.Network(self, [0, 1], [1, 2], [0.5, 2.0])

    def step(self):
        self.agents.step()
        self.network.add_edges([2], [0])


def test_a_network_on_the_model_keeps_replay_witnesses():
    params = {**PARAMS, "steps": 3, "seed": 7}
    plain_model = _NetworkRace(params)
    plain_model.run(contract="off")
    checked_model = _NetworkRace(params)
    checked = checked_model.run(contract="check")
    races = [
        violation
        for cert in checked["contract"]
        for violation in cert.violations
        if violation.kind == "activation_race"
    ]
    assert races and all(race.divergence_witness is not None for race in races)
    assert checked_model.network.num_edges == plain_model.network.num_edges == 3
    assert checked_model.network.neighbors(0) == plain_model.network.neighbors(0)


def test_a_gpu_run_with_a_numpy_stand_in_matches_the_python_loop(monkeypatch):
    from ambr import execution

    monkeypatch.setattr(execution, "require_gpu", lambda: None)
    monkeypatch.setattr(execution, "get_array_module", lambda _: np)
    monkeypatch.setattr(execution, "to_device", np.copy)
    monkeypatch.setattr(execution, "to_host", np.copy)
    monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
    monkeypatch.setattr(execution, "synchronize", lambda: None)
    model = _Opinion({**PARAMS, "steps": 5})
    model.gpu().run()
    assert _same_floats(model.agents_df.sort("id")["opinion"].to_numpy(), _opinion_reference(5))
