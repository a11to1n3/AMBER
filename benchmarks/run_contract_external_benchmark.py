#!/usr/bin/env python3
"""External-framework-style benchmark for AMBER's ``contract="check"`` monitor.

Evaluates precision, recall, F1, and step-time overhead across five canonical
model patterns modeled after Mesa, AgentPy, and ``mesa-frames`` — each with:

* an **unmodified** in-place sequential variant (expected: conflict detected), and
* a **snapshot-staged** variant reading step-entry state before committing
  disjoint updates (expected: ``cert.clean == True``, zero false positives).

Patterns covered:
1. Mesa-style Schelling segregation (``GridEnvironment``)
2. AgentPy / ``mesa-frames``-style Boltzmann wealth transfer (agent columns)
3. Mesa-style SIR contagion with dynamic rewiring (``NetworkEnvironment``)
4. AgentPy-style predator-prey foraging on a grid (``GridEnvironment``)
5. Mesa-style continuous-space motion / contagion (``SpaceEnvironment``)

Usage::

    python benchmarks/run_contract_external_benchmark.py --agents 100 --steps 8 --repeats 3
    python benchmarks/run_contract_external_benchmark.py --out benchmarks/results/contract_external.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Type

import networkx as nx
import numpy as np

import ambr as am
from ambr.environments import GridEnvironment, NetworkEnvironment, Position, SpaceEnvironment


# ---------------------------------------------------------------------------
# 1. Mesa-style Schelling segregation (GridEnvironment)
# ---------------------------------------------------------------------------


def _grid_size_for(n_agents: int) -> int:
    return max(8, int(math.ceil(math.sqrt(max(n_agents, 1) * 1.6))))


class _SchellingUnmodifiedAgent(am.Agent):
    def step(self) -> None:
        m = self.model
        neighbors = m.grid.get_neighbors(self.id, radius=1)
        if neighbors:
            same = sum(1 for nid in neighbors if int(m.agents.by_id(nid).group) == int(self.group))
            happy = (same / len(neighbors)) >= 0.5
        else:
            happy = True
        if not happy:
            target = m.grid.get_random_empty_cell()
            if target is not None:
                m.grid.move_agent(self.id, Position(target, "grid"))


class SchellingGridUnmodified(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        size = _grid_size_for(n)
        self.grid = GridEnvironment(self, size=size, torus=True)
        groups = (np.arange(n) % 2).astype(np.int64)
        self.add_agents(n, agent_class=_SchellingUnmodifiedAgent, group=groups)
        cells = [(x, y) for x in range(size) for y in range(size)]
        self.rng.shuffle(cells)
        for aid, cell in enumerate(cells[:n]):
            self.grid.add_agent_from_id(aid, cell)

    def step(self) -> None:
        self.activate_agents("sequential")


class SchellingGridStaged(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        size = _grid_size_for(n)
        self.grid = GridEnvironment(self, size=size, torus=True)
        groups = (np.arange(n) % 2).astype(np.int64)
        self.add_agents(n, group=groups)
        cells = [(x, y) for x in range(size) for y in range(size)]
        self.rng.shuffle(cells)
        for aid, cell in enumerate(cells[:n]):
            self.grid.add_agent_from_id(aid, cell)

    def step(self) -> None:
        # Phase 1: snapshot reads only.
        groups = {int(aid): int(g) for aid, g in zip(
            self.agents.ids.to_list(), self.agents.group.to_list()
        )}
        empty = list(self.grid.empty_positions())
        self.rng.shuffle(empty)
        moves: List[Tuple[int, Tuple[int, int]]] = []
        empty_idx = 0
        for aid in sorted(groups):
            neighbors = self.grid.get_neighbors(aid, radius=1)
            if neighbors:
                same = sum(1 for nid in neighbors if groups[nid] == groups[aid])
                happy = (same / len(neighbors)) >= 0.5
            else:
                happy = True
            if not happy and empty_idx < len(empty):
                moves.append((aid, empty[empty_idx]))
                empty_idx += 1
        # Phase 2: disjoint grid writes only.
        for aid, cell in moves:
            self.grid.move_agent(aid, Position(cell, "grid"))


# ---------------------------------------------------------------------------
# 2. AgentPy / mesa-frames-style Boltzmann wealth transfer (agent columns)
# ---------------------------------------------------------------------------


class _BoltzmannUnmodifiedAgent(am.Agent):
    def step(self) -> None:
        if self.wealth > 0:
            other_id = int(self.model.rng.integers(0, len(self.model.agents)))
            if other_id != self.id:
                other = self.model.agents.by_id(other_id)
                self.wealth -= 1
                other.wealth += 1


class BoltzmannUnmodified(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.add_agents(n, agent_class=_BoltzmannUnmodifiedAgent, wealth=np.full(n, 5, dtype=np.int64))

    def step(self) -> None:
        self.activate_agents("sequential")


class BoltzmannStaged(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.add_agents(n, wealth=np.full(n, 5, dtype=np.int64))

    def step(self) -> None:
        # Phase 1: snapshot read and transfer plan.
        ids = self.agents.ids.to_numpy()
        wealth = self.agents.wealth.to_numpy()
        donors = np.flatnonzero(wealth > 0)
        delta = np.zeros(len(ids), dtype=np.int64)
        if donors.size > 0:
            recipients = self.rng.integers(0, len(ids), size=donors.size)
            valid = recipients != donors
            np.add.at(delta, donors[valid], -1)
            np.add.at(delta, recipients[valid], 1)
        # Phase 2: single atomic column commit (or scatter_add).
        self.agents.at[ids].scatter_add(wealth=delta)


# ---------------------------------------------------------------------------
# 3. Mesa-style SIR contagion with dynamic rewiring (NetworkEnvironment)
# ---------------------------------------------------------------------------


def _build_ring_graph(n: int) -> nx.Graph:
    k = 4 if n >= 5 else max(2, n - 1)
    if k % 2 == 1:
        k = max(2, k - 1)
    return nx.watts_strogatz_graph(max(n, 4), k, 0.25, seed=7)


class _NetworkSIRUnmodifiedAgent(am.Agent):
    def step(self) -> None:
        m = self.model
        neighbors = m.net.get_neighbors(self.id)
        if int(self.status) == 1:
            for nid in neighbors:
                nb = m.agents.by_id(nid)
                if int(nb.status) == 0:
                    nb.status = 1
                    break
            if neighbors:
                drop = neighbors[0]
                m.net.remove_edge(self.id, drop)
                new_nb = int(m.rng.integers(0, len(m.agents)))
                if new_nb != self.id and new_nb != drop:
                    m.net.add_edge(self.id, new_nb)


class NetworkSIRUnmodified(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.net = NetworkEnvironment(self, _build_ring_graph(n))
        status = np.zeros(n, dtype=np.int64)
        status[: max(2, n // 10)] = 1
        self.add_agents(n, agent_class=_NetworkSIRUnmodifiedAgent, status=status, node_id=np.arange(n, dtype=np.int64))

    def step(self) -> None:
        self.activate_agents("sequential")


class NetworkSIRStaged(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.net = NetworkEnvironment(self, _build_ring_graph(n))
        status = np.zeros(n, dtype=np.int64)
        status[: max(2, n // 10)] = 1
        self.add_agents(n, status=status, node_id=np.arange(n, dtype=np.int64))

    def step(self) -> None:
        # Phase 1: read statuses, adjacency, and existing edge list before mutating.
        ids = self.agents.ids.to_numpy()
        status = self.agents.status.to_numpy().copy()
        status_by_id = {int(aid): int(st) for aid, st in zip(ids.tolist(), status.tolist())}
        existing_edges = {
            (min(u, v), max(u, v)) for u, v in self.net.edges
        }
        to_infect: set[int] = set()
        removals: List[Tuple[int, int]] = []
        additions: List[Tuple[int, int]] = []
        touched_edges: set[Tuple[int, int]] = set()
        n = len(ids)

        for aid in ids.tolist():
            if status_by_id[aid] != 1:
                continue
            nbs = self.net.get_neighbors(aid)
            for nid in nbs:
                if status_by_id.get(nid) == 0:
                    to_infect.add(nid)
                    break
            if nbs:
                drop = nbs[0]
                rem_key = (min(aid, drop), max(aid, drop))
                if rem_key in existing_edges and rem_key not in touched_edges:
                    removals.append((aid, drop))
                    touched_edges.add(rem_key)
                cand = int(self.rng.integers(0, n))
                add_key = (min(aid, cand), max(aid, cand))
                if cand != aid and add_key not in existing_edges and add_key not in touched_edges:
                    additions.append((aid, cand))
                    touched_edges.add(add_key)

        # Phase 2: apply disjoint edge edits and one column commit.
        for u, v in removals:
            self.net.remove_edge(u, v)
        for u, v in additions:
            self.net.add_edge(u, v)
        if to_infect:
            mask = np.isin(ids, list(to_infect))
            status[mask] = 1
        self.agents.set(status=status)


# ---------------------------------------------------------------------------
# 4. AgentPy-style predator-prey foraging on a grid (GridEnvironment)
# ---------------------------------------------------------------------------


class _ForagerUnmodifiedAgent(am.Agent):
    def step(self) -> None:
        m = self.model
        pos = self.grid_position
        if pos is None:
            return
        empty = m.grid.get_empty_cells_in_radius(pos, 1)
        if empty:
            target = empty[int(m.rng.integers(0, len(empty)))]
            m.grid.move_agent(self.id, Position(target, "grid"))
            self.energy = int(self.energy) - 1


class ForagerGridUnmodified(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        size = _grid_size_for(n)
        self.grid = GridEnvironment(self, size=size, torus=False)
        self.add_agents(n, agent_class=_ForagerUnmodifiedAgent, energy=np.full(n, 20, dtype=np.int64))
        cells = [(x, y) for x in range(size) for y in range(size)]
        self.rng.shuffle(cells)
        for aid, cell in enumerate(cells[:n]):
            self.grid.add_agent_from_id(aid, cell)

    def step(self) -> None:
        self.activate_agents("sequential")


class ForagerGridStaged(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        size = _grid_size_for(n)
        self.grid = GridEnvironment(self, size=size, torus=False)
        self.add_agents(n, energy=np.full(n, 20, dtype=np.int64))
        cells = [(x, y) for x in range(size) for y in range(size)]
        self.rng.shuffle(cells)
        for aid, cell in enumerate(cells[:n]):
            self.grid.add_agent_from_id(aid, cell)

    def step(self) -> None:
        # Phase 1: snapshot reads + reserve disjoint destination cells.
        ids = self.agents.ids.to_list()
        positions = self.agents.grid_position.to_list()
        energy = self.agents.energy.to_numpy().copy()
        claimed: set[Tuple[int, int]] = set()
        moves: List[Tuple[int, Tuple[int, int]]] = []
        for idx, (aid, pos) in enumerate(zip(ids, positions)):
            if pos is None:
                continue
            pos_t = tuple(pos)
            candidates = [
                c for c in self.grid.get_empty_cells_in_radius(pos_t, 1)
                if c not in claimed
            ]
            if candidates:
                target = candidates[int(self.rng.integers(0, len(candidates)))]
                claimed.add(target)
                moves.append((int(aid), target))
                energy[idx] -= 1
        # Phase 2: disjoint moves + single column commit.
        for aid, cell in moves:
            self.grid.move_agent(aid, Position(cell, "grid"))
        self.agents.set(energy=energy)


# ---------------------------------------------------------------------------
# 5. Mesa-style continuous-space motion / contagion (SpaceEnvironment)
# ---------------------------------------------------------------------------


class _SpaceUnmodifiedAgent(am.Agent):
    def step(self) -> None:
        m = self.model
        _ = m.space.get_neighbors(self.id, radius=3.0)
        pos = self.space_position
        if pos is None:
            return
        nx_ = float(np.clip(pos[0] + m.rng.uniform(-0.5, 0.5), 0.0, 20.0))
        ny_ = float(np.clip(pos[1] + m.rng.uniform(-0.5, 0.5), 0.0, 20.0))
        m.space.move_agent(self.id, Position((nx_, ny_), "space"))


class SpaceUnmodified(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.space = SpaceEnvironment(self, bounds=[(0.0, 20.0), (0.0, 20.0)], torus=False)
        self.add_agents(n, agent_class=_SpaceUnmodifiedAgent)
        coords = self.rng.uniform(0.0, 20.0, size=(n, 2))
        self.space.set_position(np.arange(n, dtype=np.int64), coords)

    def step(self) -> None:
        self.activate_agents("sequential")


class SpaceStaged(am.Model):
    def setup(self) -> None:
        n = int(self.p.n)
        self.space = SpaceEnvironment(self, bounds=[(0.0, 20.0), (0.0, 20.0)], torus=False)
        self.add_agents(n)
        coords = self.rng.uniform(0.0, 20.0, size=(n, 2))
        self.space.set_position(np.arange(n, dtype=np.int64), coords)

    def step(self) -> None:
        # Phase 1: single snapshot read of all positions.
        ids, pos = self.space.positions_array()
        if ids.size == 0:
            return
        delta = self.rng.uniform(-0.5, 0.5, size=pos.shape)
        new_pos = np.clip(pos + delta, 0.0, 20.0)
        # Phase 2: single bulk write commit.
        self.space.set_position(ids, new_pos)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


CASES: Tuple[Tuple[str, str, str, Type[am.Model], bool], ...] = (
    ("schelling_grid", "grid", "unmodified", SchellingGridUnmodified, True),
    ("schelling_grid", "grid", "snapshot_staged", SchellingGridStaged, False),
    ("boltzmann_wealth", "columns", "unmodified", BoltzmannUnmodified, True),
    ("boltzmann_wealth", "columns", "snapshot_staged", BoltzmannStaged, False),
    ("network_sir_rewire", "network", "unmodified", NetworkSIRUnmodified, True),
    ("network_sir_rewire", "network", "snapshot_staged", NetworkSIRStaged, False),
    ("forager_grid", "grid", "unmodified", ForagerGridUnmodified, True),
    ("forager_grid", "grid", "snapshot_staged", ForagerGridStaged, False),
    ("spatial_motion", "space", "unmodified", SpaceUnmodified, True),
    ("spatial_motion", "space", "snapshot_staged", SpaceStaged, False),
)


def _time_mode(
    model_cls: Type[am.Model],
    *,
    n_agents: int,
    steps: int,
    seed: int,
    contract: str,
    repeats: int,
) -> Tuple[float, Any]:
    times: List[float] = []
    last_res: Any = None
    for rep in range(repeats):
        model = model_cls({"n": n_agents, "steps": steps, "seed": seed + rep, "show_progress": False})
        t0 = time.perf_counter()
        last_res = model.run(contract=contract)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times.append(elapsed_ms / max(steps, 1))
    return float(statistics.median(times)), last_res


def run_benchmark(
    *,
    n_agents: int = 100,
    steps: int = 8,
    repeats: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all external-model cases and return confusion matrix + overhead metrics."""
    rows: List[Dict[str, Any]] = []
    tp = fp = tn = fn = 0
    ratios: List[float] = []

    for pattern, env_kind, variant, model_cls, expected_conflict in CASES:
        off_ms, _ = _time_mode(
            model_cls, n_agents=n_agents, steps=steps, seed=seed, contract="off", repeats=repeats
        )
        check_ms, res = _time_mode(
            model_cls, n_agents=n_agents, steps=steps, seed=seed, contract="check", repeats=repeats
        )
        certs = res["contract"]
        violation_kinds = sorted({v.kind for c in certs for v in c.violations})
        env_kinds = sorted({v.env_kind for c in certs for v in c.violations if v.env_kind is not None})
        detected = any(not c.clean for c in certs)

        if expected_conflict and detected:
            cls_label = "TP"
            tp += 1
        elif not expected_conflict and not detected:
            cls_label = "TN"
            tn += 1
        elif not expected_conflict and detected:
            cls_label = "FP"
            fp += 1
        else:
            cls_label = "FN"
            fn += 1

        ratio = (check_ms / off_ms) if off_ms > 0.0 else float("inf")
        ratios.append(ratio)
        rows.append(
            {
                "pattern": pattern,
                "env_kind": env_kind,
                "variant": variant,
                "expected_conflict": expected_conflict,
                "detected_conflict": detected,
                "classification": cls_label,
                "violation_kinds": violation_kinds,
                "env_kinds": env_kinds,
                "off_ms_per_step": round(off_ms, 3),
                "check_ms_per_step": round(check_ms, 3),
                "overhead_ratio": round(ratio, 2),
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "config": {"n_agents": n_agents, "steps": steps, "repeats": repeats, "seed": seed},
        "summary": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "median_overhead_ratio": round(float(statistics.median(ratios)), 2),
            "mean_overhead_ratio": round(float(statistics.mean(ratios)), 2),
        },
        "cases": rows,
    }


def _print_report(report: Dict[str, Any]) -> None:
    cfg = report["config"]
    s = report["summary"]
    print(
        f"Contract external-model benchmark "
        f"(n_agents={cfg['n_agents']}, steps={cfg['steps']}, repeats={cfg['repeats']}, seed={cfg['seed']})"
    )
    print(
        f"{'Pattern':20s} {'Env':8s} {'Variant':16s} {'Class':5s} "
        f"{'off ms/st':>9s} {'chk ms/st':>9s} {'ratio':>6s}  Violations"
    )
    print("-" * 102)
    for row in report["cases"]:
        viols = ",".join(row["violation_kinds"]) or "-"
        print(
            f"{row['pattern']:20s} {row['env_kind']:8s} {row['variant']:16s} "
            f"{row['classification']:5s} {row['off_ms_per_step']:9.3f} "
            f"{row['check_ms_per_step']:9.3f} {row['overhead_ratio']:5.2f}x  {viols}"
        )
    print("-" * 102)
    print(
        f"Confusion matrix: TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']} | "
        f"Precision={s['precision']:.3f} Recall={s['recall']:.3f} F1={s['f1']:.3f} | "
        f"Overhead median={s['median_overhead_ratio']:.2f}x mean={s['mean_overhead_ratio']:.2f}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agents", type=int, default=100, help="Number of agents per model.")
    parser.add_argument("--steps", type=int, default=8, help="Simulation steps per run.")
    parser.add_argument("--repeats", type=int, default=3, help="Timing repeats per mode.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = run_benchmark(
        n_agents=args.agents,
        steps=args.steps,
        repeats=args.repeats,
        seed=args.seed,
    )
    _print_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
