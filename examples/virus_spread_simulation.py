#!/usr/bin/env python
# coding: utf-8
"""Interactive AMBER virus-spread (SIR) example.

The model depends only on ``ambr`` and NumPy. Its people are rows of the
agent table, and a step works on whole columns. It can run headlessly::

    python examples/virus_spread_simulation.py --headless
    # or: AMBER_VIRUS_HEADLESS=1 python examples/virus_spread_simulation.py

Interactive Plotly + ipywidgets UI requires ``pip install 'ambr[examples]'``
(which includes ``anywidget`` for Plotly ``FigureWidget``) and is constructed
only under ``if __name__ == "__main__":`` (or when explicitly instantiated).

Randomness uses ``model.rng`` only — never the module-global ``random`` module.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from typing import Callable, Optional

import ambr as am
import numpy as np


SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2
STATUS_LETTERS = np.array(["S", "I", "R"])


class VirusSpreadModel(am.Model):
    """People who move at random in a square and pass a virus on (SIR).

    The agent table has one row per person: the position ``x``, ``y``, the
    ``status`` (0 susceptible, 1 infected, 2 recovered) and ``infection_time``,
    the number of steps the person has been infected. A step works on these
    columns as NumPy arrays, on all people at once:

    1. Everyone moves by a random amount; an infected person moves half as far.
    2. Every infected person can infect every susceptible person within
       ``infection_radius``, each with probability ``transmission_rate``.
    3. A person who has been infected for ``recovery_time`` steps recovers.

    A person infected at a step starts to infect others at the next one.
    """

    def __init__(self, parameters=None, update_callback: Optional[Callable] = None):
        super().__init__(parameters)
        self.update_callback = update_callback
        self.running = False
        self.paused = False

        self.susceptible_history = []
        self.infected_history = []
        self.recovered_history = []
        self.step_history = []

    def _start_columns(self) -> dict:
        """Random positions, with the first ``initial_infected`` people infected."""
        n = int(self.p["n"])
        world = float(self.p.get("world_size", 100))
        status = np.full(n, SUSCEPTIBLE, dtype=np.int64)
        status[: int(self.p.get("initial_infected", 5))] = INFECTED
        return {
            "x": self.rng.uniform(0.0, world, size=n),
            "y": self.rng.uniform(0.0, world, size=n),
            "status": status,
            "infection_time": np.zeros(n, dtype=np.int64),
        }

    def setup(self):
        """Create the people."""
        self.add_agents(int(self.p["n"]), **self._start_columns())
        self._update_history()

    @property
    def agent_positions(self) -> list:
        """The position ``(x, y)`` of every person, for drawing."""
        if self.agents_df.is_empty():
            return []
        x, y = self.agents.numpy("x", "y")
        return list(zip(x.tolist(), y.tolist()))

    @property
    def agent_statuses(self) -> list:
        """``"S"``, ``"I"`` or ``"R"`` for every person, for drawing."""
        if self.agents_df.is_empty():
            return []
        return STATUS_LETTERS[self.agents.numpy("status")].tolist()

    def _update_history(self):
        """Count the three groups, and call ``update_callback`` if there is one."""
        counts = np.bincount(self.agents.numpy("status"), minlength=3)
        self.susceptible_history.append(int(counts[SUSCEPTIBLE]))
        self.infected_history.append(int(counts[INFECTED]))
        self.recovered_history.append(int(counts[RECOVERED]))
        self.step_history.append(self.t)

        if self.update_callback:
            self.update_callback(self)

    def step(self):
        """Execute one simulation step body (called via ``run_step``)."""
        if self.paused:
            return

        world = float(self.p.get("world_size", 100))
        speed = float(self.p.get("movement_speed", 2.0))
        radius = float(self.p.get("infection_radius", 5.0))
        rate = float(self.p.get("transmission_rate", 0.1))
        recovery_time = int(self.p.get("recovery_time", 14))

        x, y, status, infection_time = self.agents.numpy(
            "x", "y", "status", "infection_time"
        )
        n = len(x)
        infected = status == INFECTED

        # 1. Everyone moves; an infected person moves half as far.
        reach = np.where(infected, 0.5 * speed, speed)
        x = np.clip(x + self.rng.uniform(-1.0, 1.0, size=n) * reach, 0.0, world)
        y = np.clip(y + self.rng.uniform(-1.0, 1.0, size=n) * reach, 0.0, world)

        # 2. One row per susceptible person and one column per infected
        #    person: is the pair close enough, and does the virus pass?
        susceptible = np.flatnonzero(status == SUSCEPTIBLE)
        carriers = np.flatnonzero(infected)
        dx = x[susceptible, None] - x[None, carriers]
        dy = y[susceptible, None] - y[None, carriers]
        close = dx * dx + dy * dy <= radius * radius
        passed = close & (self.rng.random(close.shape) < rate)
        caught = susceptible[passed.any(axis=1)]

        # 3. Infected people come one step closer to recovery.
        infection_time = infection_time + infected
        status = status.copy()
        status[infected & (infection_time >= recovery_time)] = RECOVERED
        status[caught] = INFECTED

        self.agents.set(x=x, y=y, status=status, infection_time=infection_time)

    def update(self):
        """Post-step hook: history + optional FPS throttle."""
        self._update_history()

        fps = self.p.get("fps", 0)
        if fps and fps > 0:
            time.sleep(1.0 / float(fps))

    def pause(self):
        """Pause the simulation."""
        self.paused = True

    def resume(self):
        """Resume the simulation."""
        self.paused = False

    def reset(self):
        """Reset simulation to a new initial state."""
        self.t = 0
        self.paused = False
        self.running = False

        self.susceptible_history = []
        self.infected_history = []
        self.recovered_history = []
        self.step_history = []
        # Before the first step there are no people yet: setup() creates them.
        if not self.agents_df.is_empty():
            self.agents.set(**self._start_columns())
            self._update_history()

    def end(self):
        """Finalize simulation."""
        self.running = False


def run_headless(
    steps: int = 3,
    n: int = 40,
    seed: int = 0,
    **overrides,
) -> VirusSpreadModel:
    """Run a short non-interactive virus simulation (CI / smoke).

    Does not import plotly, ipywidgets, or anywidget.
    """
    params = {
        "n": n,
        "steps": steps,
        "seed": seed,
        "show_progress": False,
        "transmission_rate": 0.15,
        "recovery_time": 5,
        "movement_speed": 2.0,
        "infection_radius": 5.0,
        "initial_infected": 3,
        "fps": 0,
        "world_size": 50,
    }
    params.update(overrides)
    model = VirusSpreadModel(params)
    for _ in range(int(steps)):
        model.run_step()
    model.end()
    return model


class VirusSpreadSimulation:
    """Interactive virus-spread UI (requires ``ambr[examples]``)."""

    def __init__(self):
        self.model = None
        self.simulation_thread = None
        self.running = False
        self._last_error: Optional[BaseException] = None
        self._create_interface()

    def _create_interface(self):
        """Create the complete interactive interface."""
        import ipywidgets as widgets

        self._widgets = widgets

        style = {"description_width": "140px"}
        layout = widgets.Layout(width="300px")

        self.population_slider = widgets.IntSlider(
            value=500,
            min=50,
            max=2000,
            step=50,
            description="Population:",
            style=style,
            layout=layout,
        )

        self.transmission_rate_slider = widgets.FloatSlider(
            value=0.05,
            min=0.01,
            max=0.3,
            step=0.01,
            description="Transmission Rate:",
            style=style,
            layout=layout,
        )

        self.recovery_time_slider = widgets.IntSlider(
            value=14,
            min=5,
            max=30,
            step=1,
            description="Recovery Time:",
            style=style,
            layout=layout,
        )

        self.movement_speed_slider = widgets.FloatSlider(
            value=2.0,
            min=0.5,
            max=5.0,
            step=0.1,
            description="Movement Speed:",
            style=style,
            layout=layout,
        )

        self.infection_radius_slider = widgets.FloatSlider(
            value=5.0,
            min=1.0,
            max=15.0,
            step=0.5,
            description="Infection Radius:",
            style=style,
            layout=layout,
        )

        self.initial_infected_slider = widgets.IntSlider(
            value=5,
            min=1,
            max=20,
            step=1,
            description="Initial Infected:",
            style=style,
            layout=layout,
        )

        self.fps_slider = widgets.IntSlider(
            value=15,
            min=1,
            max=30,
            step=1,
            description="FPS:",
            style=style,
            layout=layout,
        )

        self.max_steps_slider = widgets.IntSlider(
            value=300,
            min=100,
            max=1000,
            step=50,
            description="Max Steps:",
            style=style,
            layout=layout,
        )

        button_layout = widgets.Layout(width="90px", height="35px")

        self.start_button = widgets.Button(
            description="▶️ Start",
            button_style="success",
            layout=button_layout,
            tooltip="Start simulation",
        )

        self.pause_button = widgets.Button(
            description="⏸️ Pause",
            button_style="warning",
            layout=button_layout,
            tooltip="Pause/Resume simulation",
        )

        self.reset_button = widgets.Button(
            description="🔄 Reset",
            button_style="info",
            layout=button_layout,
            tooltip="Reset to initial state",
        )

        self.status_display = widgets.HTML(
            value=(
                "<div style='font-size: 14px; font-weight: bold;'>"
                "Status: <span style='color: #666;'>Ready</span></div>"
            )
        )

        self.step_display = widgets.HTML(
            value=(
                "<div style='font-size: 14px;'>Step: "
                "<span style='color: #007acc;'>0</span></div>"
            )
        )

        self.infected_display = widgets.HTML(
            value=(
                "<div style='font-size: 14px;'>Infected: "
                "<span style='color: #d73027;'>0</span></div>"
            )
        )

        self.recovered_display = widgets.HTML(
            value=(
                "<div style='font-size: 14px;'>Recovered: "
                "<span style='color: #1a9641;'>0</span></div>"
            )
        )

        self._create_plots()

        self.start_button.on_click(self._start_simulation)
        self.pause_button.on_click(self._pause_simulation)
        self.reset_button.on_click(self._reset_simulation)

        self._create_layout()

    def _create_plots(self):
        """Create Plotly FigureWidget visualizations (needs anywidget)."""
        import plotly.graph_objects as go

        self.sir_figure = go.FigureWidget()

        self.sir_figure.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Susceptible",
                line=dict(color="#1f77b4", width=3),
            )
        )

        self.sir_figure.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Infected",
                line=dict(color="#d62728", width=3),
            )
        )

        self.sir_figure.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Recovered",
                line=dict(color="#2ca02c", width=3),
            )
        )

        self.sir_figure.update_layout(
            title=dict(text="<b>SIR Epidemic Curves</b>", font=dict(size=16)),
            xaxis_title="Time Step",
            yaxis_title="Number of Agents",
            height=350,
            margin=dict(l=60, r=30, t=60, b=50),
            plot_bgcolor="rgba(240,240,240,0.3)",
            legend=dict(x=0.7, y=0.95),
        )

        self.spatial_figure = go.FigureWidget()
        self.spatial_figure.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="markers",
                marker=dict(
                    size=8,
                    color=[],
                    colorscale=[
                        [0, "#1f77b4"],
                        [0.5, "#d62728"],
                        [1, "#2ca02c"],
                    ],
                    cmin=0,
                    cmax=2,
                    showscale=False,
                ),
                name="Agents",
            )
        )

        self.spatial_figure.update_layout(
            title=dict(text="<b>Spatial Distribution</b>", font=dict(size=16)),
            xaxis_title="X Position",
            yaxis_title="Y Position",
            height=350,
            margin=dict(l=60, r=30, t=60, b=50),
            plot_bgcolor="rgba(240,240,240,0.3)",
            showlegend=False,
            xaxis=dict(range=[0, 100]),
            yaxis=dict(range=[0, 100]),
        )

    def _create_layout(self):
        """Create the responsive layout."""
        widgets = self._widgets

        control_panel = widgets.VBox(
            [
                widgets.HTML(
                    value=(
                        "<h3 style='margin-bottom: 20px; color: #333;'>"
                        "🦠 Epidemic Controls</h3>"
                    )
                ),
                self.population_slider,
                self.transmission_rate_slider,
                self.recovery_time_slider,
                self.movement_speed_slider,
                self.infection_radius_slider,
                self.initial_infected_slider,
                self.fps_slider,
                self.max_steps_slider,
                widgets.HTML("<div style='margin: 15px 0;'></div>"),
                widgets.HBox(
                    [self.start_button, self.pause_button, self.reset_button],
                    layout=widgets.Layout(justify_content="space-between"),
                ),
                widgets.HTML(
                    value=(
                        "<h4 style='margin: 20px 0 10px 0; color: #333;'>"
                        "📊 Status</h4>"
                    )
                ),
                self.status_display,
                self.step_display,
                self.infected_display,
                self.recovered_display,
            ],
            layout=widgets.Layout(
                width="340px",
                padding="20px",
                border="1px solid #ddd",
                border_radius="8px",
                background_color="#fafafa",
            ),
        )

        plots_panel = widgets.VBox(
            [self.sir_figure, self.spatial_figure],
            layout=widgets.Layout(padding="20px"),
        )

        self.interface = widgets.HBox(
            [control_panel, plots_panel],
            layout=widgets.Layout(
                border="2px solid #d62728",
                border_radius="10px",
                padding="10px",
                background_color="white",
            ),
        )

    def _get_parameters(self):
        """Get current parameter values from controls."""
        return {
            "n": self.population_slider.value,
            "transmission_rate": self.transmission_rate_slider.value,
            "recovery_time": self.recovery_time_slider.value,
            "movement_speed": self.movement_speed_slider.value,
            "infection_radius": self.infection_radius_slider.value,
            "initial_infected": self.initial_infected_slider.value,
            "fps": self.fps_slider.value,
            "steps": self.max_steps_slider.value,
            "world_size": 100,
            "show_progress": False,
        }

    def _update_visualizations(self, model):
        """Update plots with current model data."""
        with self.sir_figure.batch_update():
            self.sir_figure.data[0].x = model.step_history
            self.sir_figure.data[0].y = model.susceptible_history
            self.sir_figure.data[1].x = model.step_history
            self.sir_figure.data[1].y = model.infected_history
            self.sir_figure.data[2].x = model.step_history
            self.sir_figure.data[2].y = model.recovered_history

        if model.agent_positions:
            x_coords = [pos[0] for pos in model.agent_positions]
            y_coords = [pos[1] for pos in model.agent_positions]

            status_colors = []
            for status in model.agent_statuses:
                if status == "S":
                    status_colors.append(0)
                elif status == "I":
                    status_colors.append(1)
                else:
                    status_colors.append(2)

            with self.spatial_figure.batch_update():
                self.spatial_figure.data[0].x = x_coords
                self.spatial_figure.data[0].y = y_coords
                self.spatial_figure.data[0].marker.color = status_colors

        self.step_display.value = (
            f"<div style='font-size: 14px;'>Step: "
            f"<span style='color: #007acc;'>{model.t}</span></div>"
        )

        if model.infected_history:
            infected_count = model.infected_history[-1]
            recovered_count = model.recovered_history[-1]

            self.infected_display.value = (
                f"<div style='font-size: 14px;'>Infected: "
                f"<span style='color: #d73027;'>{infected_count}</span></div>"
            )
            self.recovered_display.value = (
                f"<div style='font-size: 14px;'>Recovered: "
                f"<span style='color: #1a9641;'>{recovered_count}</span></div>"
            )

    def _model_update_callback(self, model):
        """Callback function for real-time model updates."""
        self._update_visualizations(model)

    def _set_status(self, label: str, color: str) -> None:
        self.status_display.value = (
            f"<div style='font-size: 14px; font-weight: bold;'>"
            f"Status: <span style='color: {color};'>{label}</span></div>"
        )

    def _start_simulation(self, button):
        """Start simulation in background thread."""
        if self.running:
            return

        params = self._get_parameters()
        self.model = VirusSpreadModel(
            parameters=params,
            update_callback=self._model_update_callback,
        )

        self._last_error = None
        self._set_status("Running", "#28a745")
        self.running = True

        self.simulation_thread = threading.Thread(target=self._run_simulation)
        self.simulation_thread.daemon = True
        self.simulation_thread.start()

    def _run_simulation(self):
        """Main simulation execution loop (uses ``run_step`` lifecycle)."""
        error: Optional[BaseException] = None
        try:
            # First run_step runs setup(); do not call step()/update() by hand.
            while self.model.t < self.model.p["steps"] and self.running:
                if not self.model.paused:
                    self.model.run_step()

                    if (
                        self.model.infected_history
                        and self.model.infected_history[-1] == 0
                        and self.model.t > 0
                    ):
                        break
                else:
                    time.sleep(0.1)

            self.model.end()

        except Exception as exc:
            error = exc
            self._last_error = exc
            print(f"❌ Simulation error: {exc}", file=sys.stderr)
        finally:
            self.running = False
            if error is not None:
                # Surface failures — never claim "Completed" on error.
                msg = f"Failed: {type(error).__name__}: {error}"
                self._set_status(msg, "#dc3545")
            else:
                self._set_status("Completed", "#28a745")

    def _pause_simulation(self, button):
        """Pause or resume the simulation."""
        if not self.model:
            return

        if self.model.paused:
            self.model.resume()
            self.pause_button.description = "⏸️ Pause"
            self._set_status("Running", "#28a745")
        else:
            self.model.pause()
            self.pause_button.description = "▶️ Resume"
            self._set_status("Paused", "#ffc107")

    def _reset_simulation(self, button):
        """Reset simulation to initial conditions."""
        self.running = False
        self._last_error = None

        if self.model:
            self.model.reset()
            self._update_visualizations(self.model)

        self._set_status("Ready", "#666")
        self.pause_button.description = "⏸️ Pause"

    def display(self):
        """Display the interactive interface (notebook-friendly)."""
        return self.interface


def _main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="AMBER virus-spread example")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run a short non-interactive smoke (no plotly/widgets)",
    )
    parser.add_argument("--steps", type=int, default=3, help="Headless step count")
    parser.add_argument("--n", type=int, default=40, help="Population size")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    args = parser.parse_args(argv)

    headless = args.headless or os.environ.get("AMBER_VIRUS_HEADLESS", "").strip() in {
        "1",
        "true",
        "yes",
    }

    if headless:
        model = run_headless(steps=args.steps, n=args.n, seed=args.seed)
        print(
            f"headless ok: t={model.t} "
            f"S={model.susceptible_history[-1]} "
            f"I={model.infected_history[-1]} "
            f"R={model.recovered_history[-1]}"
        )
        return 0

    # Interactive UI — requires ambr[examples]
    try:
        sim = VirusSpreadSimulation()
    except ImportError as exc:
        print(
            "Interactive UI requires: pip install 'ambr[examples]'\n"
            f"Underlying error: {exc}\n"
            "Or run headless: python examples/virus_spread_simulation.py --headless",
            file=sys.stderr,
        )
        return 1

    try:
        from IPython.display import display as ipy_display

        ipy_display(sim.display())
    except Exception:
        # Plain script: interface object exists; user can open in a notebook.
        print(
            "VirusSpreadSimulation UI constructed. "
            "In a Jupyter notebook call VirusSpreadSimulation().display()."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
