"""Spatial SEIR epidemic recorded for the browser player in the docs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import ambr as am

_PATH = Path(__file__).resolve().parents[1] / "examples" / "spatial_seir.py"
_SPEC = importlib.util.spec_from_file_location("amber_docs_spatial_seir", _PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

recording = am.animate(
    _MOD.SpatialSEIR(
        {
            "n": 1_500,
            "world": 50.0,
            "cells": 25,
            "vax_rate": 0.15,
            "initial_infected": 15,
            "beta": 0.4,
            "move_sigma": 0.6,
            "seed": 1,
            "show_progress": False,
        }
    ),
    steps=60,
    color="state",
    palette={
        _MOD.SUSCEPTIBLE: "#4c78a8",
        _MOD.EXPOSED: "#f58518",
        _MOD.INFECTED: "#e45756",
        _MOD.RECOVERED: "#54a24b",
    },
    labels={
        _MOD.SUSCEPTIBLE: "susceptible",
        _MOD.EXPOSED: "exposed",
        _MOD.INFECTED: "infected",
        _MOD.RECOVERED: "recovered",
    },
    chart=["susceptible", "exposed", "infected", "recovered"],
    title="Spatial SEIR",
    fps=12,
)
