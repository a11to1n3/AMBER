"""Interactive viewer for model runs, drawn with three.js in the browser.

:func:`animate` runs a model, records the agents after setup and after every
step, and returns a :class:`Recording`. In Jupyter (JupyterLab, Notebook,
VS Code, Colab) a recording displays as a player with play, pause, step and
a frame slider. :meth:`Recording.save` writes the same player as one HTML
file that opens offline in any current browser, or the frames as a GIF or MP4.

Agents are drawn as circles, squares or shaded spheres at their ``x``/``y``
(and optional ``z``) columns, or at their :class:`~ambr.GridEnvironment` /
:class:`~ambr.SpaceEnvironment` positions. Color and size can follow agent
columns. Optional layers draw network edges and a grid of cell values, and
a chart under the scene follows the model reporters over time.

Example::

    rec = am.animate(ForestFire(params), steps=60, color="condition",
                  palette={0: "forestgreen", 1: "orange", 2: "dimgray"})
    rec                      # shows the player in a notebook
    rec.save("forest.html")  # one self-contained file

Recording format (``Recording.document``): positions are quantised to 16-bit
integers over the world bounds, colors to one byte per agent (a palette
index, or a step of a 256-color map), and sizes to one byte. Each array is
zlib-compressed and base64-encoded. A frame whose array equals the previous
frame's reuses it, so static positions or colors are stored once.
"""

from __future__ import annotations

import base64
import colorsys
import html as _html
import importlib.util
import json
import math
import re
import sys
import warnings
import zlib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import (
    Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union,
)

import numpy as np

__all__ = ["animate", "Recording"]

#: Okabe–Ito colors (distinguishable with common color-vision deficiencies),
#: followed by four further qualitative colors.
DEFAULT_PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
    "#F0E442", "#999999", "#882255", "#44AA99", "#117733", "#DDCC77",
]
DEFAULT_COLOR = "#0072B2"
#: Color of agents and cells whose value is missing: null or NaN.
MISSING_COLOR = "#BDBDBD"

#: The color names of CSS, which the player knows. It also reads #rgb, #rrggbb, rgb() and hsl().
_COLOR_NAMES = frozenset("""
    aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue
    blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk
    crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki
    darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen
    darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue
    dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite
    gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki
    lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
    lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen
    lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen
    magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen
    mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream
    mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid
    palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum
    powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown
    seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen
    steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow
    yellowgreen
""".split())
_NUMBER = r"(\d+(\.\d+)?|\.\d+)"
_COLOR = re.compile(
    "#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})"
    r"|rgba?\(\s*(\d+\s*,\s*\d+\s*,\s*\d+|N%\s*,\s*N%\s*,\s*N%)\s*(,\s*N\s*)?\)"
    r"|hsla?\(\s*[+-]?N\s*,\s*N%\s*,\s*N%\s*(,\s*N\s*)?\)".replace("N", _NUMBER), re.ASCII)
_COLOR_HELP = "a CSS color name, '#rgb', '#rrggbb', 'rgb(r, g, b)' or 'hsl(h, s%, l%)'"

#: Color-map anchors, interpolated to 256 colors.
COLORMAPS: Dict[str, List[str]] = {
    "viridis": ["#440154", "#482475", "#414487", "#355f8d", "#2a788e", "#21918c",
                "#22a884", "#44bf70", "#7ad151", "#bddf26", "#fde725"],
    "magma": ["#000004", "#140e36", "#3b0f70", "#641a80", "#8c2981", "#b73779",
              "#de4968", "#f7705c", "#fe9f6d", "#fecf92", "#fcfdbf"],
    "cividis": ["#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8678",
                "#a59c74", "#c3b369", "#e1cc55", "#fee838"],
    "coolwarm": ["#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#edd1c2", "#f7a889",
                 "#e26952", "#b40426"],
    "grays": ["#f0f0f0", "#bdbdbd", "#737373", "#252525"],
}

_CATEGORICAL_INT_LIMIT = 10
_LAYOUT_SPRING_LIMIT = 2000
_LAYOUT_SPRING_LIMIT_WITHOUT_SCIPY = 499  # networkx lays out 500 nodes or more with SciPy
_LARGE_RECORDING_BYTES = 100 * 1024 * 1024


def _is_color(value: Any) -> bool:
    """Whether the player can draw ``value``; it draws any other color as white."""
    return isinstance(value, str) and (value.lower() in _COLOR_NAMES
                                       or _COLOR.fullmatch(value) is not None)


def _check_colors(name: str, colors: Any) -> None:
    if colors is None:
        return
    for color in colors.values() if isinstance(colors, Mapping) else colors:
        if not _is_color(color):
            raise ValueError(f"{name} holds {color!r}, which is not a color. "
                             f"A color is {_COLOR_HELP}.")


def _player_js() -> str:
    return resources.files("ambr").joinpath("_viewer/player.js").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #


@dataclass
class Recording:
    """A recorded run and the player that shows it."""

    #: The JSON-serialisable recording read by the player.
    document: Dict[str, Any]
    #: The :class:`~ambr.results.RunResults` of the recorded run.
    results: Any = None

    @property
    def frames(self) -> int:
        """Number of recorded frames."""
        return len(self.document["frames"])

    @property
    def nbytes(self) -> int:
        """Size of the encoded agent, edge and cell data in bytes."""
        return sum(len(b["b64"]) for b in self.document["blobs"])

    def html(self) -> str:
        """Return the player as one self-contained HTML document."""
        data = json.dumps(self.document, separators=(",", ":"), allow_nan=False)
        # No "<" in the data, so no text in it can end or open a tag or comment.
        data = data.replace("<", "\\u003c")
        title = _html.escape(self.document.get("title") or "AMBER model")
        return (
            "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{title}</title>"
            "<style>html,body{margin:0;padding:0;background:transparent}</style>"
            "</head><body><div id=\"amber-view\"></div>\n"
            f"<script id=\"amber-view-data\" type=\"application/json\">{data}</script>\n"
            f"<script>{_player_js()}</script>\n"
            "<script>AmberViewer.mount(document.getElementById(\"amber-view\"),"
            "JSON.parse(document.getElementById(\"amber-view-data\").textContent));</script>\n"
            "</body></html>\n"
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Write the recording to ``path`` and return the path.

        A path that ends in ``.gif`` or ``.mp4`` gets the scene of every frame
        as an animation at the recording's ``fps``, without the legend, chart
        and controls. A GIF needs matplotlib and Pillow
        (``pip install "ambr[viz]" pillow``); an MP4 needs
        ``pip install "imageio[ffmpeg]"`` too. Any other path gets
        the player as one HTML file, which needs no further packages.
        """
        out = Path(path)
        if out.suffix.lower() in _EXPORT_NEEDS:
            _export(self.document, out)
        else:
            out.write_text(self.html(), encoding="utf-8")
        return out

    def _repr_html_(self) -> str:
        height = int(self.document["height"]) + 2
        doc = _html.escape(self.html(), quote=True)
        return (
            f"<iframe srcdoc=\"{doc}\" style=\"width:100%;height:{height}px;border:0\" "
            "title=\"AMBER model viewer\"></iframe>"
        )

    def __repr__(self) -> str:
        frames = self.document["frames"]
        last = frames[-1]["t"] if frames else 0
        return (f"<Recording {len(frames)} frames, t=0..{last}, "
                f"{self.nbytes / 1e6:.1f} MB of agent data>")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


ColorSpec = Union[None, str, Callable[[Any], Sequence[Any]]]


def animate(
    model: Any,
    steps: Optional[int] = None,
    *,
    x: str = "x",
    y: str = "y",
    z: Optional[str] = None,
    color: ColorSpec = None,
    palette: Union[None, Mapping[Any, str], Sequence[str]] = None,
    labels: Optional[Mapping[Any, str]] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    size: Union[None, float, str] = None,
    shape: Optional[str] = None,
    edges: Any = None,
    layout: Union[None, str, Mapping[Any, Sequence[float]]] = None,
    cells: Optional[Callable[[Any], Any]] = None,
    cells_palette: Union[None, Mapping[Any, str], Sequence[str]] = None,
    cells_cmap: Optional[str] = None,
    grid: Union[None, bool, Tuple[int, int]] = None,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    every: int = 1,
    trails: int = 0,
    cues: bool = False,
    periodic: Union[None, bool, Sequence[bool]] = None,
    chart: Union[None, bool, Sequence[str]] = None,
    title: Optional[str] = None,
    height: int = 600,
    fps: int = 10,
    autoplay: bool = False,
    theme: str = "auto",
    background: Optional[str] = None,
    **run_kwargs: Any,
) -> Recording:
    """Run ``model`` and record it for the three.js player.

    The model runs through :meth:`~ambr.Model.run` with ``steps`` and
    ``run_kwargs`` (``mode=``, ``device=``, ``auto_batch=``, ``contract=``).
    One frame is recorded after setup and one after every ``every``-th step,
    plus the last step. ``animate`` runs the model itself, so it takes a model
    that has not run yet; one that has run part of the way goes on from there.

    ``model`` can also be a model written with Mesa 3. ``animate`` then calls
    its ``step()`` until ``steps`` is reached or ``running`` is false, and
    takes the agents' places from the model's grid, network or continuous
    space and the chart from its ``DataCollector``. ``run_kwargs`` are refused.

    Args:
        model: The model to run, written with AMBER or with Mesa.
        steps: Number of steps, as in :meth:`~ambr.Model.run`.
        x, y, z: Agent columns holding coordinates. ``z`` gives a 3D view.
            Without ``x``/``y`` columns, agents are placed by the model's
            :class:`~ambr.GridEnvironment` or :class:`~ambr.SpaceEnvironment`,
            or, with ``edges``, by a network layout.
        color: An agent column, a function of the agent table returning one
            value per agent, or a color for all agents: a CSS color name,
            ``"#rrggbb"``, ``"rgb(r, g, b)"`` or ``"hsl(h, s%, l%)"``.
        palette: Colors for category values: a mapping ``value -> color`` or
            a list in category order. Giving a palette makes ``color``
            categorical. Missing values (null or NaN) are drawn in gray and
            named "missing".
        labels: Legend names for category values, ``value -> name``.
        cmap: Color map for numeric values (``"viridis"``, ``"magma"``,
            ``"cividis"``, ``"coolwarm"``, ``"grays"``). Giving a map makes
            ``color`` continuous. Without ``palette`` or ``cmap``, booleans,
            strings and integer columns with at most 10 values are categorical.
        vmin, vmax: Value range for ``cmap``; defaults to the recorded range.
        size: Point diameter in world units, or an agent column that scales
            each point between 0.35 and 1.65 times the default diameter.
        shape: ``"circle"``, ``"square"`` or ``"sphere"``. Defaults to squares
            on grids, spheres in 3D and circles otherwise.
        edges: Network edges: ``True`` for the model's
            :class:`~ambr.NetworkEnvironment`, a networkx graph whose nodes are
            agent ids (or ``node_id`` values when agents have that column),
            or a function of the model returning such a graph or
            ``(agent_id, agent_id)`` pairs. Edges are read at every frame.
        layout: Network layout when agents have no coordinates: ``"spring"``,
            ``"circle"``, ``"random"`` or a mapping from node (or agent id) to
            ``(x, y)``. Defaults to ``"spring"`` up to 2,000 nodes (499 when
            SciPy is not installed), else ``"circle"``. Agents with a ``node_id`` are drawn at their node,
            side by side where they share one.
        cells: A function of the model returning a 2D array indexed
            ``[x, y]``, drawn under the agents (for example a property layer).
            It covers the model's grid or space, else ``bounds``; without
            them, cell ``(i, j)`` spans ``[i, i+1] x [j, j+1]``.
        cells_palette, cells_cmap: As ``palette`` and ``cmap``, for ``cells``.
        grid: ``(width, height)`` of a grid, ``False`` for none. Defaults to
            the model's :class:`~ambr.GridEnvironment`, or to a grid around
            integer coordinates. On a grid, cell ``(i, j)`` spans
            ``[i, i+1] x [j, j+1]``.
        bounds: ``[(xmin, xmax), (ymin, ymax)[, (zmin, zmax)]]``. Defaults to
            the grid, the model's space, or the recorded range.
        every: Record every ``every``-th step.
        trails: Draw a short fading trail from each agent through its positions
            in the last ``trails`` recorded frames.
        cues: Mark the agents that entered since the previous recorded frame
            with a small ring, and those that left with a small cross where
            they were.
        periodic: Which axes wrap, so a trail splits at that edge instead of
            crossing the view. ``True`` or ``False`` sets every axis; a
            sequence sets them one by one. Defaults to the ``torus`` of the
            model's :class:`~ambr.GridEnvironment` or
            :class:`~ambr.SpaceEnvironment`. A long move on an axis that does
            not wrap stays one straight line.
        chart: Model reporters to plot under the scene: names, ``False`` for
            none, or ``None`` for the first four numeric reporters.
        title: Title shown over the scene.
        height: Total height of the player in pixels.
        fps: Initial playback speed in frames per second.
        autoplay: Start playing when the player loads.
        theme: ``"light"``, ``"dark"``, or ``"auto"`` to follow the browser's
            light or dark setting.
        background: Scene background color; defaults to the theme's.

    Returns:
        A :class:`Recording`; ``recording.results`` holds the run results.
    """
    if every < 1:
        raise ValueError("every must be >= 1")
    if trails < 0:
        raise ValueError("trails must be >= 0")
    if periodic is not None and not isinstance(periodic, (bool, np.bool_)) and (
            isinstance(periodic, (str, bytes)) or not isinstance(periodic, Sequence)):
        raise ValueError("periodic must be a bool or one bool per axis")
    if theme not in ("auto", "light", "dark"):
        raise ValueError("theme must be 'auto', 'light' or 'dark'")
    _check_colors("palette", palette)
    _check_colors("cells_palette", cells_palette)
    _check_colors("background", None if background is None else [background])
    mesa_model = None
    if _is_mesa_model(model):
        if run_kwargs:
            raise TypeError(f"animate() of a Mesa model takes no {', '.join(map(repr, run_kwargs))}")
        from .mesa._view import MesaRun

        mesa_model = model
        model = MesaRun(mesa_model, every_field=callable(color),
                        fields=[n for n in (color, size, x, y, z) if isinstance(n, str)])
        if title is None:
            title = type(mesa_model).__name__
        if cells is not None:
            cells = _of_mesa_model(cells, mesa_model)
        if edges is None:
            edges = set(model._ambr_mesa_environments()) == {"network"} or None
        elif callable(edges):
            edges = _of_mesa_model(edges, mesa_model)
    recorder = _Recorder(
        model, x=x, y=y, z=z, color=color, size=size, edges=edges, cells=cells, every=every,
    )
    recorder.target = int(steps if steps is not None else model.p.get("steps", 100))
    if model.t > 0 and model.t >= recorder.target:
        raise RuntimeError(
            f"this model has already run to t={model.t}, so a run to t={recorder.target} takes no "
            "step. animate() runs the model itself: give it a new model.")
    if mesa_model is None:
        _refuse_private_gpu_loop(model, run_kwargs)
    model._step_observers.append(recorder)
    try:
        results = model.run(steps=steps, **run_kwargs)
    finally:
        model._step_observers.remove(recorder)
    if not recorder.frames:
        raise RuntimeError("the run recorded no frames")
    document = _encode(
        recorder, model=model, results=results, palette=palette, labels=labels, cmap=cmap,
        vmin=vmin, vmax=vmax,
        size=size, shape=shape, layout=layout, cells_palette=cells_palette, cells_cmap=cells_cmap,
        grid=grid, bounds=bounds, chart=chart, title=title, height=height, fps=fps,
        autoplay=autoplay, background=background,
    )
    document["theme"] = theme
    if trails:
        document["trails"] = int(trails)
        axes = _periodic_axes(recorder, int(document["dims"]), periodic)
        if any(axes):
            document["periodic"] = axes
    elif periodic is not None:
        _periodic_axes(recorder, int(document["dims"]), periodic)
    if cues:
        document["cues"] = True
    recording = Recording(document=document, results=results)
    if recording.nbytes > _LARGE_RECORDING_BYTES:
        warnings.warn(
            f"the recording holds {recording.nbytes / 1e6:.0f} MB of agent data; "
            "pass every= to record fewer steps", stacklevel=2)
    return recording


def _is_mesa_model(model: Any) -> bool:
    mesa = sys.modules.get("mesa")
    return mesa is not None and isinstance(model, getattr(mesa, "Model", ()))


def _of_mesa_model(read: Callable[[Any], Any], mesa_model: Any) -> Callable[[Any], Any]:
    """``read`` called with the Mesa model, whatever the recorder passes."""
    return lambda _: read(mesa_model)


def _refuse_private_gpu_loop(model: Any, run_kwargs: Mapping[str, Any]) -> None:
    from .execution import resolve_config

    config = resolve_config(model, device=run_kwargs.get("device"), mode=run_kwargs.get("mode"),
                            backend=run_kwargs.get("backend"))
    if model._fast_path_is_eligible(config, run_kwargs.get("contract", "off"),
                                    getattr(model, "_run_gpu_fast", None),
                                    getattr(model, "_setup_gpu_fast", None)):
        raise RuntimeError(
            "This model approves an optimised GPU loop, which does not expose per-step state. "
            "View the general GPU path, which runs when no approval is given, or a CPU run.")


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #


def _environments(model: Any) -> Dict[str, Any]:
    of_mesa = getattr(model, "_ambr_mesa_environments", None)
    if of_mesa is not None:
        return of_mesa()
    from .environments import GridEnvironment, NetworkEnvironment, SpaceEnvironment

    found: Dict[str, Any] = {}
    for value in vars(model).values():
        for key, cls in (("grid", GridEnvironment), ("space", SpaceEnvironment),
                         ("network", NetworkEnvironment)):
            if isinstance(value, cls) and key not in found:
                found[key] = value
    return found


def _column(frame: Any, name: str) -> np.ndarray:
    import polars as pl

    series = frame[name]
    if series.dtype.is_integer() and series.null_count():
        return np.asarray(series.to_list(), dtype=object)  # to_numpy() returns floats
    if series.dtype.is_numeric() or series.dtype == pl.Boolean:
        return series.to_numpy()
    return np.asarray(series.to_list(), dtype=object)


def _tuple_positions(values: List[Any], dims: int) -> Tuple[np.ndarray, np.ndarray]:
    pos = np.full((len(values), dims), np.nan)
    for i, v in enumerate(values):
        if v is not None:
            pos[i, :] = np.asarray(v, dtype=float)[:dims]
    return pos, np.isfinite(pos).all(axis=1)


class _Recorder:
    """Step observer that copies what the player needs from each frame."""

    def __init__(self, model: Any, *, x: str, y: str, z: Optional[str], color: ColorSpec,
                 size: Union[None, float, str], edges: Any, cells: Optional[Callable[[Any], Any]],
                 every: int) -> None:
        self.envs = _environments(model)
        self.x, self.y, self.z = x, y, z
        self.color, self.size, self.edges, self.cells = color, size, edges, cells
        self.every = every
        self.target = 0
        self.frames: List[Dict[str, Any]] = []
        self.nodes: Dict[Any, int] = {}  # number of each network node
        self.source: Optional[str] = None
        self.constant_color: Optional[str] = None

    def __call__(self, model: Any) -> None:
        t = int(model.t)
        last = t >= self.target or model._stop_requested
        if self.frames and t % self.every and not last:
            return
        # Models usually create their environments in setup(), after animate() starts.
        self.envs = _environments(model)
        frame = model.agents_df
        ids = frame["id"].to_numpy() if "id" in frame.columns else np.arange(frame.height)
        pos, keep = self._positions(frame)
        record: Dict[str, Any] = {"t": t, "unplaced": bool(len(keep)) and not keep.any()}
        record["ids"] = np.asarray(ids[keep], dtype=np.int64)
        record["pos"] = None if pos is None else pos[keep]
        record["color"] = self._color(frame, keep)
        if isinstance(self.size, str):
            record["size"] = (np.asarray(_column(frame, self.size)[keep], dtype=float)
                              if frame.height else np.zeros(0))
        record["edges"], record["node"] = (None, None)
        if self.edges is not None:
            record["edges"], node = self._edges(model, frame)
            record["node"] = None if node is None else node[keep]
        record["cells"] = np.array(self.cells(model), copy=True) if self.cells is not None else None
        self.frames.append(record)

    def _positions(self, frame: Any) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Positions (``None`` if the agents have none yet) and a mask of the agents to draw."""
        cols = frame.columns
        n = frame.height
        if not n:
            return None, np.zeros(0, dtype=bool)
        names = [self.x, self.y] + ([self.z] if self.z else [])
        if all(c in cols for c in names):
            self.source = "columns"
            pos = np.column_stack([np.asarray(frame[c].to_numpy(), dtype=float) for c in names])
            return pos, np.isfinite(pos).all(axis=1)
        if self.z:
            raise KeyError(f"animate(z={self.z!r}) needs columns {names}; available: {cols}")
        if "grid" in self.envs and "grid_position" in cols:
            shape = self.envs["grid"].dimensions
            if len(shape) != 2:
                raise ValueError(
                    f"animate() places agents on 2D grids only, and this GridEnvironment has "
                    f"{len(shape)} dimensions {tuple(shape)}. Give the agents x and y columns "
                    "(and z, with animate(z='z')) to draw them.")
            self.source = "grid"
            return _tuple_positions(frame["grid_position"].to_list(), 2)
        if "space" in self.envs and "space_position" in cols:
            dims = min(int(self.envs["space"].dimensions), 3)
            self.source = f"space{dims}"
            return _tuple_positions(frame["space_position"].to_list(), dims)
        if self.edges is not None:
            self.source = "layout"
            return None, np.ones(n, dtype=bool)
        if "grid" in self.envs or "space" in self.envs:
            return None, np.zeros(n, dtype=bool)  # no agent has been placed yet
        raise KeyError(
            f"cannot place agents: no {self.x!r}/{self.y!r} columns, no grid or space "
            f"positions, and no edges for a network layout; available columns: {cols}")

    def _color(self, frame: Any, keep: np.ndarray) -> Optional[np.ndarray]:
        spec = self.color
        if spec is None or not frame.height:
            return None
        if callable(spec):
            values = np.asarray(spec(frame))
            if values.ndim != 1 or len(values) != frame.height:
                raise ValueError(f"color function returned {len(values)} values for "
                                 f"{frame.height} agents")
            return values[keep]
        if spec in frame.columns:
            return _column(frame, spec)[keep]
        if not _is_color(spec):
            raise ValueError(f"color={spec!r} is neither an agent column nor a color. The columns "
                             f"are {frame.columns}; a color is {_COLOR_HELP}.")
        self.constant_color = spec
        return None

    def _edges(self, model: Any, frame: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Edges as pairs, and the node of every agent.

        The edges of a graph are pairs of node numbers (see ``self.nodes``),
        and an agent without a node has node -1. Edges given as pairs of agent
        ids are returned as they are, without nodes.
        """
        import networkx as nx

        spec = self.edges
        if spec is True:
            env = self.envs.get("network")
            if env is None:
                raise ValueError("animate(edges=True) needs a NetworkEnvironment on the model")
            source: Any = env.graph
        elif callable(spec) and not isinstance(spec, nx.Graph):
            source = spec(model)
        else:
            source = spec
        if not isinstance(source, nx.Graph):
            return _id_pairs(source), None
        number = self.nodes
        for node in source.nodes():
            number.setdefault(node, len(number))
        edges = [(number[a], number[b]) for a, b in source.edges()]
        at = frame["node_id"].to_list() if "node_id" in frame.columns else [None] * frame.height
        return (np.asarray(edges, dtype=np.int64).reshape(-1, 2),
                np.asarray([number.get(node, -1) for node in at], dtype=np.int64))


def _id_pairs(pairs: Any) -> np.ndarray:
    try:
        return np.asarray([(int(a), int(b)) for a, b in pairs], dtype=np.int64).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError(
            "edges join agents by id, and these ends are not ids. For a graph with other node "
            "names, give the agents a node_id column that holds the node of each.") from None


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #


class _Blobs:
    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []

    def add(self, array: np.ndarray, dtype: str) -> int:
        raw = np.ascontiguousarray(array).tobytes()
        packed = zlib.compress(raw, 6) if raw else raw
        use_z = bool(raw) and len(packed) < len(raw)
        data = packed if use_z else raw
        self.items.append({"dtype": dtype, "z": use_z,
                           "b64": base64.b64encode(data).decode("ascii")})
        return len(self.items) - 1


class _Field:
    """Adds one array per frame, reusing the previous blob when unchanged."""

    def __init__(self, blobs: _Blobs, dtype: str) -> None:
        self.blobs, self.dtype = blobs, dtype
        self.last: Optional[np.ndarray] = None
        self.ref: Optional[int] = None

    def add(self, array: np.ndarray) -> int:
        if self.last is None or not np.array_equal(self.last, array):
            self.ref = self.blobs.add(array, self.dtype)
            self.last = array
        assert self.ref is not None
        return self.ref


def _lut(name: str, size: int = 256) -> List[str]:
    if name not in COLORMAPS:
        raise ValueError(f"unknown color map {name!r}; choose from {sorted(COLORMAPS)}")
    anchors = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in COLORMAPS[name]], float)
    pos = np.linspace(0.0, 1.0, len(anchors))
    steps = np.linspace(0.0, 1.0, size)
    rgb = np.column_stack([np.interp(steps, pos, anchors[:, k]) for k in range(3)])
    return ["#%02x%02x%02x" % tuple(int(round(v)) for v in row) for row in rgb]


def _sort_key(value: Any) -> Tuple[int, Any]:
    if isinstance(value, (bool, np.bool_)):
        return (0, int(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return (1, float(value))
    return (2, str(value))


def _label(value: Any) -> str:
    if isinstance(value, (np.generic,)):
        value = value.item()
    return str(value)


def _missing(values: np.ndarray) -> np.ndarray:
    """A mask of the missing values, null or NaN."""
    if values.dtype.kind == "f":
        return np.isnan(values)
    if values.dtype.kind == "O":
        return np.asarray([v is None or (isinstance(v, (float, np.floating)) and v != v)
                           for v in values], dtype=bool)
    return np.zeros(len(values), dtype=bool)


def _color_spec(arrays: List[np.ndarray], *, name: Optional[str], palette: Any, cmap: Optional[str],
                vmin: Optional[float], vmax: Optional[float],
                labels: Optional[Mapping[Any, str]] = None) -> Tuple[Dict[str, Any], Callable]:
    """Return the legend/color spec and an encoder from values to bytes."""
    values = [a for a in arrays if a is not None and len(a)]
    sample = np.concatenate(values) if values else np.zeros(0)
    absent = _missing(sample)
    any_missing = bool(absent.any())
    sample = sample[~absent]
    if sample.dtype.kind == "O" and {type(v) for v in sample} <= {int, float}:
        sample = np.asarray(sample.tolist())  # numbers of a column with nulls
    kind = "continuous"
    if palette is not None or labels is not None:
        kind = "categorical"
    elif cmap is None:
        if sample.dtype.kind in "bOUS" or (any_missing and not len(sample)):
            kind = "categorical"
        elif sample.dtype.kind in "iu" and len(np.unique(sample)) <= _CATEGORICAL_INT_LIMIT:
            kind = "categorical"

    if kind == "categorical":
        found = set(sample.tolist()) if sample.dtype.kind == "O" else np.unique(sample).tolist()
        given = dict(palette) if isinstance(palette, Mapping) else {}
        names = dict(labels or {})
        missing_color, missing_name = given.pop(None, MISSING_COLOR), names.pop(None, "missing")
        # Equal values, such as 1, 1.0 and True, are one category, named as in the palette.
        cats = sorted({**dict.fromkeys(given), **dict.fromkeys(found)}, key=_sort_key)
        if len(cats) + any_missing > 256:
            raise ValueError(f"{name or 'color'} has {len(cats)} categories; at most 256 can be "
                             "drawn. Pass cmap= to draw the values on a color map.")
        if isinstance(palette, Mapping):
            defaults = iter(c for c in DEFAULT_PALETTE if c not in given.values())
            colors = [given[c] if c in given else next(defaults, "#999999") for c in cats]
        elif palette is not None:
            colors = [palette[i % len(palette)] for i in range(len(cats))]
        elif len(cats) <= len(DEFAULT_PALETTE):
            colors = DEFAULT_PALETTE[:len(cats)]
        else:
            lut = _lut("viridis")
            colors = [lut[int(round(i * 255 / max(len(cats) - 1, 1)))] for i in range(len(cats))]
        legend = [str(names[c]) if c in names else _label(c) for c in cats]
        if any_missing:
            colors, legend = colors + [missing_color], legend + [str(missing_name)]
        codes = {c: i for i, c in enumerate(cats)}

        def encode_cat(a: np.ndarray) -> np.ndarray:
            out = np.zeros(len(a), dtype=np.uint8)
            gone = _missing(a)
            if gone.any():
                out[gone] = len(cats)
            known = a[~gone]
            if known.dtype.kind == "O":
                out[~gone] = [codes[v] for v in known.tolist()]
            else:
                distinct, at = np.unique(known, return_inverse=True)
                out[~gone] = np.asarray([codes[v] for v in distinct.tolist()], dtype=np.uint8)[at]
            return out

        spec: Dict[str, Any] = {"kind": "categorical", "name": name, "colors": colors,
                                "labels": legend}
        return spec, encode_cat

    numeric = sample.astype(float)
    finite = numeric[np.isfinite(numeric)]
    lo = float(vmin) if vmin is not None else (float(finite.min()) if finite.size else 0.0)
    hi = float(vmax) if vmax is not None else (float(finite.max()) if finite.size else 1.0)
    if hi <= lo:
        hi = lo + 1.0
    top = 254 if any_missing else 255  # the byte after the last color is a missing value

    def encode_num(a: np.ndarray) -> np.ndarray:
        v = np.asarray(a, dtype=float)
        q = np.clip(np.round((v - lo) / (hi - lo) * top), 0, top)
        return np.where(np.isnan(v), top + 1, q).astype(np.uint8)

    spec = {"kind": "continuous", "name": name, "lut": _lut(cmap or "viridis", top + 1),
            "vmin": lo, "vmax": hi}
    if any_missing:
        spec["missing"] = MISSING_COLOR
    return spec, encode_num


def _lattice(frames: List[Dict[str, Any]]) -> Optional[Tuple[int, int]]:
    """``(width, height)`` when every recorded coordinate is a non-negative integer."""
    stacked = [f["pos"] for f in frames if f["pos"] is not None and len(f["pos"])]
    if not stacked or not _whole(frames) or min(float(p.min()) for p in stacked) < 0:
        return None
    width, height = np.max([p.max(axis=0) for p in stacked], axis=0)
    return int(width) + 1, int(height) + 1


def _whole(frames: List[Dict[str, Any]]) -> bool:
    """Whether every recorded coordinate is a whole number, as positions on a grid are."""
    return all(np.array_equal(f["pos"], np.round(f["pos"])) for f in frames
               if f["pos"] is not None)


def _network(frames: List[Dict[str, Any]], nodes: Mapping[Any, int], *, layout: bool) -> bool:
    """Turn the edges of graphs into pairs of agent ids, or leave them between nodes.

    Returns whether the edges join nodes, which is so when the network places
    the agents: their nodes are laid out, and agents that have none are left
    out of the frame.
    """
    graphs = [f for f in frames if f["node"] is not None]
    placed = any((f["node"] >= 0).any() for f in graphs)
    if layout and placed and len(graphs) == len(frames):
        for f in frames:
            on_node = f["node"] >= 0
            for key in ("ids", "node", "color", "size"):
                if f.get(key) is not None:
                    f[key] = f[key][on_node]
        return True
    names = list(nodes)
    for f in graphs:
        if not placed:  # the nodes are the agents
            f["edges"] = _id_pairs((names[a], names[b]) for a, b in f["edges"])
            continue
        agents: Dict[int, List[int]] = {}
        for agent, node in zip(f["ids"].tolist(), f["node"].tolist()):
            agents.setdefault(node, []).append(agent)
        f["edges"] = _id_pairs((a, b) for u, v in f["edges"].tolist()
                               for a in agents.get(u, ()) for b in agents.get(v, ()) if a != b)
    return False


def _layout_positions(nodes: Sequence[Any], edges: Sequence[Tuple[Any, Any]],
                      layout: Any) -> Dict[Any, Tuple[float, float]]:
    import networkx as nx

    if isinstance(layout, Mapping):
        absent = [n for n in nodes if n not in layout]
        if absent:
            raise ValueError(f"layout has no position for {absent[:5]}")
        return {n: (float(layout[n][0]), float(layout[n][1])) for n in nodes}
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    n_nodes = graph.number_of_nodes()
    can_spring = (n_nodes <= _LAYOUT_SPRING_LIMIT_WITHOUT_SCIPY
                  or importlib.util.find_spec("scipy") is not None)
    method = layout or ("spring" if can_spring and n_nodes <= _LAYOUT_SPRING_LIMIT else "circle")
    if method == "spring":
        if not can_spring:
            raise ImportError(f"layout='spring' needs SciPy for {n_nodes} nodes; install scipy, "
                              "or use layout='circle'")
        placed = nx.spring_layout(graph, seed=0)
    elif method == "circle":
        placed = nx.circular_layout(graph)
    elif method == "random":
        placed = nx.random_layout(graph, seed=0)
    else:
        raise ValueError(f"unknown layout {method!r}; use 'spring', 'circle', 'random' or a mapping")
    return {k: (float(v[0]), float(v[1])) for k, v in placed.items()}


def _on_nodes(node: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Positions of agents on the nodes ``node``, side by side where they share one."""
    n, count = len(node), np.bincount(node, minlength=len(place))
    order = np.argsort(node, kind="stable")
    rank = np.empty(n)
    rank[order] = np.arange(n) - np.repeat(np.cumsum(count) - count, count)
    # A disk around the node, well inside the mean distance between nodes.
    span = float(np.ptp(place, axis=0).max()) or 1.0
    radius = np.where(count[node] > 1, 0.3 * span / math.sqrt(len(place)), 0.0)
    radius *= np.sqrt((rank + 0.5) / count[node])
    angle = rank * math.pi * (3.0 - math.sqrt(5.0))
    return place[node] + np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def _chart(results: Any, chart: Union[None, bool, Sequence[str]]) -> Optional[Dict[str, Any]]:
    if chart is False or results is None:
        return None
    table = results.get("model") if hasattr(results, "get") else None
    if table is None or not hasattr(table, "columns") or "t" not in table.columns or not table.height:
        return None
    if chart is None or chart is True:
        names = [c for c in table.columns
                 if c != "t" and table[c].dtype.is_numeric()][:4]
    else:
        names = list(chart)
        missing = [c for c in names if c not in table.columns]
        if missing:
            raise KeyError(f"chart reporters {missing} are not in the model table "
                           f"(columns: {table.columns})")
    if not names:
        return None

    def clean(v: Any) -> Optional[float]:
        if v is None:
            return None
        f = float(v)
        return f if math.isfinite(f) else None

    return {"names": names, "t": [int(t) for t in table["t"].to_list()],
            "values": [[clean(v) for v in table[c].to_list()] for c in names]}


def _periodic_axes(rec: _Recorder, dims: int,
                   periodic: Union[None, bool, Sequence[bool]]) -> List[bool]:
    """Which axes wrap: the caller's choice, else the model's torus."""
    if periodic is None:
        flags = [False] * dims
        grid = rec.envs.get("grid")
        space = rec.envs.get("space")
        if dims == 2 and grid is not None and getattr(grid, "torus", False):
            flags = [True, True]
        if space is not None and getattr(space, "torus", False):
            flags = [True] * dims
        return flags
    if isinstance(periodic, (bool, np.bool_)):
        return [bool(periodic)] * dims
    flags = [bool(flag) for flag in periodic]
    if len(flags) != dims:
        raise ValueError(f"periodic needs {dims} flags, one per axis")
    return flags


def _trail_ends(start: np.ndarray, end: np.ndarray, bounds: np.ndarray,
                periodic: Sequence[bool]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The straight pieces of a trail, split at each periodic seam in crossing order."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    dims = len(bounds)
    span = bounds[:, 1] - bounds[:, 0]
    wrapped = np.array(end[:dims] - start[:dims], dtype=float)
    crossed = np.zeros(dims, dtype=bool)
    for d, wraps in enumerate(periodic):
        if d >= dims or not wraps or span[d] <= 0:
            continue
        if wrapped[d] > span[d] / 2:
            wrapped[d] -= span[d]
            crossed[d] = True
        elif wrapped[d] < -span[d] / 2:
            wrapped[d] += span[d]
            crossed[d] = True
    if not crossed.any():
        return [(start, end)]

    def point_at(t: float) -> np.ndarray:
        point = np.array(start, dtype=float, copy=True)
        point[:dims] = start[:dims] + t * wrapped
        if len(point) > dims:
            point[dims:] = start[dims:] + t * (end[dims:] - start[dims:])
        return point

    def fold(point: np.ndarray, axes: List[int]) -> np.ndarray:
        point = point.copy()
        for d in axes:
            point[d] += -span[d] if wrapped[d] > 0 else span[d]
        return point

    hits: List[Tuple[float, int]] = []
    drawn = np.array(start, dtype=float, copy=True)
    done: List[int] = []
    for d in range(dims):
        if not crossed[d] or wrapped[d] == 0:
            continue
        edge = bounds[d, 1] if wrapped[d] > 0 else bounds[d, 0]
        t = float((edge - start[d]) / wrapped[d])
        if t <= 1e-12:
            drawn[d] = bounds[d, 0] if wrapped[d] > 0 else bounds[d, 1]
            done.append(d)
        elif t <= 1 + 1e-12:
            hits.append((min(t, 1.0), d))
    hits.sort()

    pieces: List[Tuple[np.ndarray, np.ndarray]] = []
    index = 0
    while index < len(hits):
        t = hits[index][0]
        group: List[int] = []
        while index < len(hits) and abs(hits[index][0] - t) <= 1e-9:
            group.append(hits[index][1])
            index += 1
        exit_at = fold(point_at(t), done)
        if not np.allclose(drawn, exit_at):
            pieces.append((drawn, exit_at))
        entry = exit_at.copy()
        for d in group:
            entry[d] = bounds[d, 0] if wrapped[d] > 0 else bounds[d, 1]
            done.append(d)
        drawn = entry
    if not pieces or not np.allclose(drawn, end):
        pieces.append((drawn, np.array(end, dtype=float, copy=True)))
    return pieces


def _encode(rec: _Recorder, *, model: Any, results: Any, palette: Any,
            labels: Optional[Mapping[Any, str]], cmap: Optional[str],
            vmin: Optional[float], vmax: Optional[float], size: Union[None, float, str],
            shape: Optional[str], layout: Any, cells_palette: Any, cells_cmap: Optional[str],
            grid: Union[None, bool, Tuple[int, int]], bounds: Any, chart: Any,
            title: Optional[str], height: int, fps: int, autoplay: bool,
            background: Optional[str]) -> Dict[str, Any]:
    frames = rec.frames
    source = rec.source
    if source is None:  # no agent was ever placed
        source = f"space{min(rec.envs['space'].dimensions, 3)}" if "space" in rec.envs else "columns"
        if any(f["unplaced"] for f in frames):
            warnings.warn("no agent had a position in any frame, so the player shows none",
                          stacklevel=3)

    if source != "layout":
        for f in frames:  # agents that only a network placed, before they had coordinates
            if f["pos"] is None:
                f.update({key: f[key][:0] for key in ("ids", "node", "color", "size")
                          if f.get(key) is not None})
    on_nodes = _network(frames, rec.nodes, layout=source == "layout")
    place = np.zeros((0, 2))
    if source == "layout":
        pairs = np.concatenate([f["edges"] for f in frames] or [np.zeros((0, 2), dtype=np.int64)])
        joined = [(int(a), int(b)) for a, b in np.unique(pairs, axis=0)]
        if on_nodes:
            names = list(rec.nodes)
            spots = _layout_positions(names, [(names[a], names[b]) for a, b in joined], layout)
            place = np.asarray([spots[name] for name in names], dtype=float).reshape(-1, 2)
            for f in frames:
                f["pos"] = _on_nodes(f["node"], place)
        else:
            ids = list(dict.fromkeys(int(i) for f in frames for i in f["ids"]))
            spots = _layout_positions(ids, joined, layout)
            for f in frames:
                f["pos"] = np.asarray([spots[int(i)] for i in f["ids"]], dtype=float).reshape(-1, 2)

    dims = 3 if (rec.z or source == "space3") else 2

    # Grid: explicit, the model's GridEnvironment, or integer coordinates.
    cell_shape: Optional[Tuple[int, int]] = None
    if rec.cells is not None:
        shapes = {tuple(f["cells"].shape) for f in frames}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError(f"cells must return one 2D shape for every frame; got {sorted(shapes)}")
        if dims != 2:
            raise ValueError("cells draws a 2D layer, and this view is 3D")
        width, height_ = next(iter(shapes))
        cell_shape = (int(width), int(height_))
    grid_size: Optional[Tuple[int, int]] = None
    if grid not in (None, False, True):
        grid_size = (int(grid[0]), int(grid[1]))  # type: ignore[index]
    elif grid is not False and "grid" in rec.envs and dims == 2:
        env_grid = rec.envs["grid"]
        grid_size = (int(env_grid.width), int(env_grid.height))
    if cell_shape is not None and grid_size is not None and cell_shape != grid_size:
        raise ValueError(f"cells shape {cell_shape} does not match the grid {grid_size}")
    given_grid = grid_size is not None
    if grid is None and grid_size is None and source == "columns" and dims == 2 and bounds is None:
        grid_size = _lattice(frames)
    # Agents on a grid are drawn in the middle of their cells. Cells given with cells= do not
    # make a grid: they are drawn under the agents, which stay where they are.
    offset = 0.5 if grid_size is not None and _whole(frames) else 0.0

    # The area the cells cover.
    area: Optional[List[Tuple[float, float]]] = None
    if cell_shape is not None:
        space = rec.envs.get("space")
        if not given_grid and space is not None and len(space.bounds) == 2:
            area = [(float(a), float(b)) for a, b in space.bounds]
        elif grid_size is None and bounds is not None:
            area = [(float(a), float(b)) for a, b in bounds][:2]
        else:  # cell (i, j) spans [i, i+1] x [j, j+1]
            area = [(0.0, float(cell_shape[0])), (0.0, float(cell_shape[1]))]
            if grid_size is not None:
                grid_size = (max(grid_size[0], cell_shape[0]), max(grid_size[1], cell_shape[1]))

    # World bounds.
    if bounds is not None:
        world = [(float(a), float(b)) for a, b in bounds][:dims]
        if len(world) != dims:
            raise ValueError(f"bounds needs {dims} (min, max) pairs")
    elif grid_size is not None:
        world = [(0.0, float(grid_size[0])), (0.0, float(grid_size[1]))]
    elif source.startswith("space") and "space" in rec.envs:
        world = [(float(a), float(b)) for a, b in rec.envs["space"].bounds][:dims]
    else:
        stacked = [p for p in [place, *(f["pos"] for f in frames)] if p is not None and len(p)]
        if stacked:
            allpos = np.concatenate(stacked)
            lo, hi = allpos.min(axis=0), allpos.max(axis=0)
        else:
            lo, hi = np.zeros(dims), np.ones(dims)
        world = []
        for d in range(dims):
            a, b = float(lo[d]), float(hi[d])
            pad = (b - a) * 0.02 if b > a else 0.5
            world.append((a - pad, b + pad))
    if area is not None and bounds is None:
        world = [(min(a, c), max(b, d)) for (a, b), (c, d) in zip(world, area)]

    blobs = _Blobs()
    pos_field, col_field = _Field(blobs, "u16"), _Field(blobs, "u8")
    size_field, ids_field = _Field(blobs, "u8"), _Field(blobs, "i32")
    edge_field, cell_field = _Field(blobs, "u32"), _Field(blobs, "u8")

    # Colors.
    if rec.color is not None and rec.constant_color is None:
        name = rec.color if isinstance(rec.color, str) else None
        # A frame without agents has no color values.
        colors = [f["color"] if f["color"] is not None else np.zeros(0) for f in frames]
        color_spec, encode_color = _color_spec(colors, name=name, palette=palette, cmap=cmap,
                                               vmin=vmin, vmax=vmax, labels=labels)
    else:
        color_spec = {"kind": "constant", "name": None,
                      "colors": [rec.constant_color or DEFAULT_COLOR]}
        encode_color = None

    # Sizes, in world units.
    n_max = max(len(place), *(len(f["ids"]) for f in frames), 1)
    if isinstance(size, (int, float)) and not isinstance(size, bool):
        base = float(size)
    elif offset:
        base = 0.86
    else:
        spans = [b - a for a, b in world]
        volume = float(np.prod(spans)) if spans else 1.0
        base = (0.4 if source == "layout" else 0.55) * (volume / n_max) ** (1.0 / dims)
        base = min(base, 0.08 * max(spans))
    size_spec: Dict[str, Any] = {"base": base, "min": base, "max": base, "name": None}
    size_lo = size_hi = 0.0
    if isinstance(size, str):
        allsizes = np.concatenate([f["size"] for f in frames if len(f["size"])] or [np.zeros(1)])
        finite = allsizes[np.isfinite(allsizes)]
        size_lo = float(finite.min()) if finite.size else 0.0
        size_hi = float(finite.max()) if finite.size else 1.0
        if size_hi > size_lo:
            size_spec = {"base": base, "min": 0.35 * base, "max": 1.65 * base, "name": size}

    # Cells.
    cells_spec = None
    encode_cells = None
    if cell_shape is not None:
        color_cells, encode_cells = _color_spec([f["cells"].ravel() for f in frames], name="cells",
                                                palette=cells_palette, cmap=cells_cmap,
                                                vmin=None, vmax=None)
        assert area is not None
        cells_spec = {"width": cell_shape[0], "height": cell_shape[1],
                      "bounds": [list(b) for b in area], "color": color_cells}

    ids_fit = all(len(f["ids"]) == 0 or (f["ids"].min() >= -2**31 and f["ids"].max() < 2**31)
                  for f in frames)
    def encode_positions(pos: np.ndarray) -> np.ndarray:
        q = np.empty((len(pos), dims), dtype=np.uint16)
        for d, (a, b) in enumerate(world):
            span = (b - a) or 1.0
            q[:, d] = np.clip(np.round((pos[:, d] - a) / span * 65535.0), 0, 65535)
        return q.ravel()

    nodes_spec = {"n": len(place), "pos": blobs.add(encode_positions(place), "u16")} if on_nodes \
        else None
    out_frames = []
    for number, f in enumerate(frames):
        n = len(f["ids"])
        entry: Dict[str, Any] = {"t": f["t"], "n": n}
        pos = f["pos"] if f["pos"] is not None else np.zeros((n, dims))
        entry["pos"] = pos_field.add(encode_positions(pos))
        if encode_color is not None:
            entry["col"] = col_field.add(encode_color(colors[number]))
        if size_spec["name"] is not None:
            s = np.clip(np.round((f["size"] - size_lo) / (size_hi - size_lo) * 255.0), 0, 255)
            entry["size"] = size_field.add(np.where(np.isfinite(s), s, 0).astype(np.uint8))
        if ids_fit:
            entry["ids"] = ids_field.add(f["ids"].astype(np.int32))
        if on_nodes:
            entry["edges"] = edge_field.add(f["edges"].astype(np.uint32).ravel())
        elif f["edges"] is not None:
            order = np.argsort(f["ids"], kind="stable")
            sorted_ids = f["ids"][order]
            e = f["edges"]
            if len(e) and n:
                ia = np.searchsorted(sorted_ids, e[:, 0]).clip(0, n - 1)
                ib = np.searchsorted(sorted_ids, e[:, 1]).clip(0, n - 1)
                ok = (sorted_ids[ia] == e[:, 0]) & (sorted_ids[ib] == e[:, 1])
                pairs = np.column_stack([order[ia[ok]], order[ib[ok]]]).astype(np.uint32)
            else:
                pairs = np.zeros((0, 2), dtype=np.uint32)
            entry["edges"] = edge_field.add(pairs.ravel())
        if encode_cells is not None:
            entry["cells"] = cell_field.add(encode_cells(f["cells"].ravel()))
        out_frames.append(entry)

    if shape is None:
        shape = "sphere" if dims == 3 else ("square" if offset else "circle")
    if shape not in ("circle", "square", "sphere"):
        raise ValueError("shape must be 'circle', 'square' or 'sphere'")

    return {
        "version": 1,
        "title": title if title is not None else type(model).__name__,
        "dims": dims,
        "bounds": [list(b) for b in world],
        "offset": offset,
        "grid": list(grid_size) if grid_size is not None else None,
        "shape": shape,
        "size": size_spec,
        "color": color_spec,
        "cells": cells_spec,
        "edges": rec.edges is not None,
        "nodes": nodes_spec,
        "chart": _chart(results, chart),
        "height": int(height),
        "fps": int(fps),
        "autoplay": bool(autoplay),
        "background": background,
        "frames": out_frames,
        "blobs": blobs.items,
    }


# --------------------------------------------------------------------------- #
# Export to GIF and MP4
# --------------------------------------------------------------------------- #


#: The modules each format needs, with the name and the pip requirement of their packages.
_EXPORT_NEEDS: Dict[str, List[Tuple[str, str, str]]] = {
    ".gif": [("matplotlib", "matplotlib", "ambr[viz]"), ("PIL", "pillow", "pillow")],
    ".mp4": [("matplotlib", "matplotlib", "ambr[viz]"),
             ("imageio", "imageio", "imageio[ffmpeg]"),
             ("imageio_ffmpeg", "imageio-ffmpeg", "imageio[ffmpeg]")],
}
#: The marks of agents that entered and left, as in the player.
_CUE_STYLES: Tuple[Dict[str, Any], Dict[str, Any]] = (
    {"marker": "o", "facecolors": "none", "edgecolors": "#009E73", "alpha": 0.95},
    {"marker": "x", "c": "#D55E00", "alpha": 0.95},
)


def _export(doc: Mapping[str, Any], out: Path) -> None:
    suffix = out.suffix.lower()
    for module, package, requirement in _EXPORT_NEEDS[suffix]:
        try:
            importlib.import_module(module)
        except ImportError as error:
            raise ImportError(f"saving a {suffix} file needs {package}. "
                              f'Install it with: pip install "{requirement}"') from error
    fps = doc["fps"] or 10
    if suffix == ".gif":
        from PIL import Image

        images = (Image.fromarray(image) for image in _images(doc))
        # GIF times are in 1/100 s, and browsers slow down frames shorter than 2/100 s.
        next(images).save(out, format="GIF", save_all=True, append_images=images, loop=0,
                          duration=10 * max(round(100 / fps), 2))
    else:
        import imageio.v2 as imageio

        with imageio.get_writer(str(out), format="FFMPEG", fps=fps, codec="libx264",
                                macro_block_size=2) as writer:
            for image in _images(doc):
                writer.append_data(image)


def _decode(blob: Mapping[str, Any]) -> np.ndarray:
    raw = base64.b64decode(blob["b64"])
    dtype = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "i32": np.int32}[blob["dtype"]]
    return np.frombuffer(zlib.decompress(raw) if blob["z"] else raw, dtype=dtype)


def _rgb(color: str) -> Tuple[float, ...]:
    """Red, green and blue, from 0 to 1, of a color that ``_is_color`` accepts."""
    from matplotlib.colors import to_rgb

    if "(" not in color:
        return to_rgb(color.lower())
    a, b, c = (float(v) for v in re.findall(r"[+-]?[\d.]+", color)[:3])
    if color.startswith("hsl"):
        return colorsys.hls_to_rgb(a / 360 % 1, min(c / 100, 1), min(b / 100, 1))
    return tuple(min(v / (100 if "%" in color else 255), 1) for v in (a, b, c))


def _rgb_table(spec: Mapping[str, Any]) -> np.ndarray:
    """The color of every byte that stands for a value."""
    colors = spec["lut"] if spec["kind"] == "continuous" else spec["colors"]
    return np.array([_rgb(c) for c in [*colors, *([spec["missing"]] if "missing" in spec else [])]])


def _text_width(words: str, weight: str) -> float:
    """Width of export caption text, in pixels at 72 dpi."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(2, 1), dpi=72)
    canvas = FigureCanvasAgg(figure)
    artist = figure.text(0, 0, words.replace("$", r"\$"), weight=weight, size=13)
    canvas.draw()
    return float(artist.get_window_extent(canvas.get_renderer()).width)


def _captions_fit(width: int, title: str, status: str) -> bool:
    """Whether the title and the status share the top line without touching."""
    return _text_width(title, "bold") + _text_width(status, "normal") + 28 <= width


def _images(doc: Mapping[str, Any]) -> Iterator[np.ndarray]:
    """Draw every frame as an RGB image, in the view that the player opens with."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    blobs = [_decode(b) for b in doc["blobs"]]
    frames, dims, bounds = doc["frames"], doc["dims"], np.asarray(doc["bounds"], dtype=float)
    center, extent = bounds.mean(axis=1), np.maximum(np.ptp(bounds, axis=1), 1e-9)

    def positions(ref: int) -> np.ndarray:
        return bounds[:, 0] + blobs[ref].reshape(-1, dims) / 65535.0 * extent + doc["offset"]

    def sizes(f: Mapping[str, Any]) -> np.ndarray:
        size = doc["size"]
        if "size" not in f:
            return np.full(f["n"], size["base"])
        return size["min"] + blobs[f["size"]] / 255.0 * (size["max"] - size["min"])

    # Video encoders need even sizes. The title and the step take the top of the frame.
    height = max(int(doc["height"]), 100) // 2 * 2
    aspect = 4 / 3 if dims == 3 else min(extent[0] / extent[1], 2)
    header = 30
    scene = height - header
    width = max(int(scene * aspect), 400) // 2 * 2  # the text needs some room
    # The camera of a 3D view: to its right, up, and back from the scene.
    back = np.array([1.0, -1.4, 0.9]) / np.linalg.norm([1.0, -1.4, 0.9])
    right = np.cross([0.0, 0.0, 1.0], back) / np.linalg.norm(back[:2])
    camera = np.array([right, np.cross(back, right), back])
    half_angle = math.radians(20)
    distance = (1.12 if doc.get("cues") else 1.05) * np.linalg.norm(extent) / 2 / math.sin(half_angle)

    def project(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates, and the pixels per world unit at each point."""
        at = points - center
        if dims == 3:
            at = at @ camera.T
            scale = scene / 2 / math.tan(half_angle) / (distance - at[:, 2])
        else:
            pad = 1.14 if doc.get("cues") else 1.06
            scale = np.full(len(at), min(width / extent[0], scene / extent[1]) / pad)
        return at[:, :2] * scale[:, None] + [width / 2, scene / 2], scale

    corners = np.array(np.meshgrid(*bounds)).reshape(dims, -1).T
    outline = [(a, b) for i, a in enumerate(corners) for b in corners[:i] if (a != b).sum() == 1]
    colors = _rgb_table(doc["color"])
    cells = doc["cells"]
    cell_colors = _rgb_table(cells["color"]) if cells else None
    nodes = positions(doc["nodes"]["pos"]) if doc["nodes"] else None
    named = all("ids" in f for f in frames)
    periodic = list(doc.get("periodic") or [False] * dims)
    captions = []
    for number, f in enumerate(frames):
        words = f"t = {f['t']} · {f['n']:,} agents"
        if named and doc.get("cues"):
            before = frames[max(number - 1, 0)]
            entered = int((~np.isin(blobs[f["ids"]], blobs[before["ids"]])).sum())
            left = int((~np.isin(blobs[before["ids"]], blobs[f["ids"]])).sum())
            words += f" · {entered:,} new · {left:,} gone"
        captions.append(words)
    if any(not _captions_fit(width, doc["title"], words) for words in captions):
        header = 48
        scene = height - header
        width = max(int(scene * aspect), 400) // 2 * 2

    ground: Any = _rgb(doc["background"] or ("#1c1c1e" if doc.get("theme") == "dark" else "#ffffff"))
    light = max(ground) + min(ground) > 1
    text, line = ("#1d1d1f", "#a1a1a8") if light else ("#f5f5f7", "#636366")
    # At 72 dots per inch, matplotlib's points are pixels.
    figure = Figure(figsize=(width / 72, height / 72), dpi=72, facecolor=ground)
    canvas = FigureCanvasAgg(figure)
    axes: Any = figure.add_axes((0, 0, 1, 1))

    def lines(ends: Any, **style: Any) -> None:
        flat: Any = project(np.asarray(ends, dtype=float).reshape(-1, dims))[0].reshape(-1, 2, 2)
        axes.add_collection(LineCollection(flat, **style))

    for number, f in enumerate(frames):
        axes.clear()
        axes.set_axis_off()
        pos = positions(f["pos"])
        rgb = colors[blobs[f["col"]]] if "col" in f else np.repeat(colors[:1], f["n"], axis=0)
        status = f"t = {f['t']} · {f['n']:,} agents"
        if cell_colors is not None:
            (x0, y0), (x1, y1) = project(np.array(cells["bounds"]).T)[0]
            image = cell_colors[blobs[f["cells"]]].reshape(cells["width"], cells["height"], 3)
            axes.imshow(image.transpose(1, 0, 2), extent=(x0, x1, y0, y1), origin="lower",
                        interpolation="nearest", aspect="auto", zorder=0)
        lines(outline, colors=line, linewidths=1, zorder=1)
        if doc["edges"]:
            ends = (pos if nodes is None else nodes)[blobs[f["edges"]]]
            lines(ends, colors=line, linewidths=1, alpha=0.45, zorder=1)

        newer = pos
        for age in range(min(doc.get("trails", 0), number) if named else 0):
            before = frames[number - 1 - age]
            _, row, there = np.intersect1d(blobs[f["ids"]], blobs[before["ids"]],
                                           return_indices=True)
            older = np.full_like(pos, np.nan)
            older[row] = positions(before["pos"])[there]
            older[np.isnan(newer)] = np.nan  # a trail stops at a frame that lacks the agent
            drawn = ~np.isnan(older[:, 0])
            fade = (1 - age / doc["trails"]) ** 1.4
            pieces, shades = [], []
            for i in np.flatnonzero(drawn):
                for start, end in _trail_ends(newer[i], older[i], bounds, periodic):
                    pieces.append((start, end))
                    shades.append(rgb[i])
            if pieces:
                lines(pieces, colors=shades, linewidths=1.0, alpha=0.62 * fade, zorder=2)
            newer = older

        at, scale = project(pos)
        wide = np.maximum(sizes(f) * scale, 1.5)
        order = np.argsort(scale, kind="stable")  # far agents first
        axes.scatter(*at[order].T, s=(0.94 * wide[order]) ** 2, linewidths=0.06 * wide[order],
                     marker="s" if doc["shape"] == "square" else "o", facecolors=rgb[order],
                     edgecolors=0.72 * rgb[order], zorder=3)

        if named and doc.get("cues"):
            before = frames[max(number - 1, 0)]
            for g, other, style, word in zip((f, before), (before, f), _CUE_STYLES, ("new", "gone")):
                changed = ~np.isin(blobs[g["ids"]], blobs[other["ids"]])
                status += f" · {int(changed.sum()):,} {word}"
                # Matplotlib 3.8 draws a marker for an empty scatter, which
                # paints a cue-colored pixel on frames that have no such cue.
                if not np.any(changed):
                    continue
                at, scale = project(positions(g["pos"])[changed])
                wide = np.maximum(1.15 * sizes(g)[changed] * scale, 9)
                axes.scatter(*at.T, s=(0.9 * wide) ** 2, linewidths=np.maximum(1.5, 0.16 * wide),
                             zorder=4, **style)

        title_y = height - (16 if header == 48 else 15)
        status_y = height - (34 if header == 48 else 15)
        for x, side, words, weight, y in (
                (10, "left", doc["title"], "bold", title_y),
                (width - 10, "right", status, "normal", status_y)):
            # matplotlib would read text between dollar signs as mathematics.
            axes.text(x, y, words.replace("$", r"\$"), ha=side, va="center",
                      weight=weight, size=13, color=text, zorder=5)
        axes.set_xlim(0, width)
        axes.set_ylim(0, height)
        canvas.draw()
        yield np.array(canvas.buffer_rgba())[..., :3]
