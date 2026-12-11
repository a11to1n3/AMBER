#!/usr/bin/env python3
"""Draw the pattern of amber drops that goes with the logo.

Each drop is an agent. The drops stand in a ring, start out pointing in
random directions, and at every step turn to the average direction of
themselves and their two neighbours. After a few steps they all point the
same way, although none of them leads. In the picture each row is one drop
and each column is one step::

    python docs/make_pattern.py                  # docs/_static/logo/
    python docs/make_pattern.py --out /tmp/logo  # somewhere else
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import ambr as am
import numpy as np

LOGOS = Path(__file__).resolve().parent / "_static" / "logo"
AMBER, BROWN = "#FFB02E", "#2B1708"


class Drops(am.Model):
    """A ring of drops that turn to the average direction around them."""

    agent_reporters = ["heading"]
    record_initial = True

    def setup(self):
        self.add_agents(self.p.n)
        self.agents.set(heading=self.rng.uniform(-np.pi, np.pi, size=self.p.n))

    def step(self):
        arrow = np.exp(1j * self.agents.heading.to_numpy())
        around = np.roll(arrow, 1) + arrow + np.roll(arrow, -1)
        self.agents.set(heading=np.angle(around))


def headings(n: int, steps: int, seed: int) -> np.ndarray:
    """The direction of every drop (columns) after every step (rows), in radians."""
    results = Drops({"n": n, "steps": steps, "seed": seed}).run()
    return results.agent_vars.sort("t", "id")["heading"].to_numpy().reshape(steps + 1, n)


def drop(x: float, y: float, heading: float, size: float) -> str:
    """One drop as SVG path data: the drop of the logo, its tip pointing at ``heading``."""
    cos, sin = math.cos(heading), math.sin(heading)

    def at(along: float, across: float) -> str:
        return f"{x + size * (along * cos + across * sin):.1f} {y + size * (across * cos - along * sin):.1f}"

    tip, round_end = at(72, 0), f"{46 * size:.1f}"
    return (
        f"M{tip}C{at(43.8, 4.6)} {at(6.5, 46)} {at(-22, 46)}"
        f"A{round_end} {round_end} 0 0 1 {at(-22, -46)}"
        f"C{at(6.5, -46)} {at(43.8, -4.6)} {tip}Z"
    )


def drops(directions: np.ndarray, left: float, top: float, pitch: float) -> str:
    """All drops of a run as one SVG path."""
    data = "".join(
        drop(left + pitch * (step + 0.5), top + pitch * (row + 0.5), heading, pitch / 200)
        for step, column in enumerate(directions)
        for row, heading in enumerate(column)
    )
    return f'<path fill="{AMBER}" d="{data}"/>'


def picture(title: str, width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<title>{title}</title><rect width="{width}" height="{height}" rx="28" fill="{BROWN}"/>{body}</svg>\n'
    )


def pattern() -> str:
    """Seven drops over 17 steps, in a run that starts out mixed and ends pointing right."""
    body = drops(headings(7, 17, seed=281), 30, 30, 60)
    return picture("Amber drops that come to point the same way", 18 * 60 + 60, 7 * 60 + 60, body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the pattern that goes with the AMBER logo.")
    parser.add_argument("--out", type=Path, default=LOGOS, help="folder to write to")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    (out / "amber-pattern.svg").write_text(pattern(), encoding="utf-8")
    print(out / "amber-pattern.svg")


if __name__ == "__main__":
    main()
