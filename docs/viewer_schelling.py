"""The Schelling example that ships with Mesa, recorded for the browser player."""

from mesa.examples.basic.schelling.model import Schelling, SchellingScenario

import ambr as am

recording = am.animate(
    Schelling(SchellingScenario(width=18, height=18, homophily=0.5, rng=42)),
    steps=15,
    color="type",
    palette={0: "#0072B2", 1: "#D55E00"},
    labels={0: "group 0", 1: "group 1"},
    chart=["pct_happy"],
    title="Mesa's Schelling example",
    fps=6,
)
