"""Tests for the Spatial SEIR 100k and parameter-sweep showcase example."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import ambr as am

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = ROOT / "examples" / "spatial_seir.py"


def _load_example():
    name = "amber_spatial_seir_example"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_seeded_determinism_and_conservation():
    mod = _load_example()
    params = {"n": 1_500, "steps": 25, "seed": 7, "vax_rate": 0.2, "beta": 0.35}
    first = mod.SpatialSEIR(params).run()
    second = mod.SpatialSEIR(params).run()

    m1 = first["model"]
    m2 = second["model"]
    assert m1["infected"].to_list() == m2["infected"].to_list()
    assert m1["attack_rate"].to_list() == m2["attack_rate"].to_list()
    totals = (
        m1["susceptible"] + m1["exposed"] + m1["infected"] + m1["recovered"]
    ).to_list()
    assert totals == [1_500] * 25
    assert int(m1["infected"].max()) > 0


def test_zero_transmission_causes_no_new_infections():
    mod = _load_example()
    res = mod.SpatialSEIR(
        {"n": 800, "steps": 20, "seed": 3, "vax_rate": 0.0, "beta": 0.0, "initial_infected": 20}
    ).run()
    m = res["model"]
    assert m["exposed"].to_list() == [0] * 20
    assert m["attack_rate"][-1] == 0.0


def test_vaccination_reduces_peak_and_attack_rate():
    mod = _load_example()
    unvax = mod.SpatialSEIR(
        {"n": 4_000, "steps": 50, "seed": 2, "vax_rate": 0.0, "beta": 0.25}
    ).run()["model"]
    vaxed = mod.SpatialSEIR(
        {"n": 4_000, "steps": 50, "seed": 2, "vax_rate": 0.6, "beta": 0.25}
    ).run()["model"]

    assert int(vaxed["infected"].max()) < int(unvax["infected"].max())
    assert float(vaxed["attack_rate"][-1]) < float(unvax["attack_rate"][-1])


def test_run_sweep_uses_distinct_run_seeds_and_groups_combinations():
    mod = _load_example()
    exp_res, summary = mod.run_sweep(
        n=600,
        steps=15,
        vax_rates=(0.0, 0.5),
        betas=(0.15, 0.35),
        iterations=3,
        seed=11,
    )
    run_seeds = exp_res["model"]["run_seed"].unique().to_list()
    assert len(run_seeds) == 3
    assert summary.height == 4
    assert summary.columns == [
        "vax_rate",
        "beta",
        "mean_peak_infected",
        "std_peak_infected",
        "mean_attack_rate",
        "std_attack_rate",
    ]


def test_spatial_seir_records_for_viewer():
    mod = _load_example()
    model = mod.SpatialSEIR({"n": 400, "steps": 10, "seed": 1, "world": 40.0, "cells": 20})
    rec = am.animate(
        model,
        steps=10,
        color="state",
        palette={0: "#4c78a8", 1: "#f58518", 2: "#e45756", 3: "#54a24b"},
        chart=["susceptible", "exposed", "infected", "recovered"],
    )
    assert rec.frames == 11
    assert rec.results.agents.height == 400
    assert rec.document["chart"]["names"] == [
        "susceptible",
        "exposed",
        "infected",
        "recovered",
    ]
