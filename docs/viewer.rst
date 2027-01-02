Watching a run in the browser
=============================

:func:`ambr.animate` runs a model, records its agents after setup and after each
step, and returns a :class:`~ambr.viewer.Recording`. In a Jupyter notebook the
recording shows as a player with play, pause, single steps and a frame slider.
:meth:`Recording.save <ambr.viewer.Recording.save>` writes the same player to
one HTML file that opens without a server or a network connection. The player
draws agents with `three.js <https://threejs.org>`_ (WebGL 2) and needs no
Python packages beyond those AMBER installs.

.. literalinclude:: viewer_example.py
   :language: python
   :start-at: import numpy as np

.. raw:: html

   <iframe src="viewer/forest_fire.html" title="Forest fire player"
           style="width:100%;height:602px;border:0" loading="lazy"></iframe>

``animate`` also records models written with Mesa. Two more players are on
:doc:`mesa_adapter` (the Schelling example that ships with Mesa) and :doc:`examples/spatial_seir` (Spatial SEIR
epidemic). For an end-to-end table-ingestion and HTML replay script
(GeoPandas/DuckDB with Polars fallback), see
`examples/city_geospatial_pipeline.py <https://github.com/a11to1n3/AMBER/blob/main/examples/city_geospatial_pipeline.py>`__
and :doc:`data_pipelines`.

Display it in a notebook cell or save it:

.. code-block:: python

   recording                          # the player, in Jupyter
   recording.save("forest_fire.html")
   recording.results["model"]         # the run's results, as from model.run()

``animate`` runs the model itself: give it a model that has not run yet. It
passes ``steps`` and any further keyword arguments (``mode=``, ``device=``,
``auto_batch=``, ``contract=``) to :meth:`ambr.Model.run`. For a model written
with Mesa it calls the model's ``step()`` and takes no such arguments.

Placing agents
--------------

Agents are drawn at their ``x`` and ``y`` columns; pass ``x=``/``y=`` to use
other columns and ``z=`` for a 3D view. Without such columns, agents are
placed by the model's two-dimensional :class:`~ambr.GridEnvironment`
(``grid_position``) or its :class:`~ambr.SpaceEnvironment`
(``space_position``, 2D or 3D). Agents without a position in a frame are left
out of that frame, and a model may have no agents at all until a later step.

On a grid, cell ``(i, j)`` spans ``[i, i+1] x [j, j+1]`` and agents are drawn
as squares. Integer ``x``/``y`` columns are drawn as a grid too; pass
``grid=False`` to draw them as points. ``bounds=[(xmin, xmax), (ymin, ymax)]``
sets the drawn area; otherwise it comes from the grid, the space, or the
recorded positions.

Color and size
--------------

``color`` takes an agent column, a function of the agent table that returns
one value per agent, or a color for every agent (a CSS color name,
``"#rrggbb"``, ``"rgb(r, g, b)"`` or ``"hsl(h, s%, l%)"``):

.. code-block:: python

   am.animate(model, color="wealth", cmap="viridis", vmin=0, vmax=50)
   am.animate(model, color="state", palette={"S": "#0072B2", "I": "#D55E00", "R": "gray"})
   am.animate(model, color=lambda df: df["wealth"].to_numpy() > 10, labels={True: "rich"})
   am.animate(model, color="tomato", size=0.5, shape="sphere")

Booleans, strings and integer columns with at most 10 values are drawn as
categories, with a legend. Other numbers are drawn on a color map
(``"viridis"``, ``"magma"``, ``"cividis"``, ``"coolwarm"`` or ``"grays"``) over
``[vmin, vmax]``, which defaults to the recorded range. Passing ``palette`` or
``labels`` makes a column categorical; passing ``cmap`` makes it numeric.
Their keys match equal values: ``palette={0: "green"}`` colors ``0``, ``0.0``
and ``False``, and not the text ``"0"``. Missing values (null or NaN) are
drawn in gray and named "missing".

``size`` is a diameter in world units, or an agent column that scales each
point between 0.35 and 1.65 times the default diameter. ``shape`` is
``"circle"``, ``"square"`` or ``"sphere"``.

Births, deaths and trails
-------------------------

A frame holds the agents present after its step, so agents that
:meth:`~ambr.Model.spawn_agents` and :meth:`~ambr.Model.remove_agents` add and
remove come and go in the player. A population may die out and return: frames
without agents play like any other, and later agents have new ids.

.. code-block:: python

   am.animate(model, trails=10, cues=True)

``trails`` and ``cues`` are off unless you ask for them: the defaults are
``trails=0`` and ``cues=False``. ``cues=True`` marks the agents that entered
since the previous recorded frame with a small green ring and those that left
with a small orange cross where they were, and counts both next to the number
of agents. The marks stay inside the view, including next to the edge of the
drawn area. An agent that loses or gets its position counts as one that left
or entered. ``trails=k`` draws a short fading trail from each agent through
its positions in the last ``k`` recorded frames. A trail goes with its agent,
and joins recorded positions by straight lines. When an axis wraps, the trail
splits at that edge and continues from the opposite edge. ``periodic=True``
or ``periodic=False`` sets every axis; a sequence sets them one by one, as in
``periodic=(True, False)``. Without ``periodic=``, the wrap comes from the
``torus`` of the model's grid or space. A long move on an axis that does not
wrap stays one line. ``periodic=`` changes the drawing only when trails are
on.

A model that wraps coordinates itself, and has no grid or space with
``torus``, is not seen as periodic. Sugarscape, Spatial SEIR and
``examples/flocking.py`` are such models. Pass ``periodic=True`` when their
trails are on. Wolf-sheep wraps the same way, and its example passes
``periodic=True``.

Both are drawn from the ids and positions that a recording holds anyway, so they
do not make it larger. Ids that do not fit in 32 bits are not recorded, and the
player then shows neither.

Networks and cell layers
------------------------

``edges`` draws a network: ``True`` for the model's
:class:`~ambr.NetworkEnvironment`, a networkx graph, or a function of the
model that returns a graph or ``(agent_id, agent_id)`` pairs. Edges are read
at every recorded frame, so links that form or break during the run are
shown. The nodes of a graph are agent ids, unless agents have a ``node_id``
column, as a ``NetworkEnvironment`` gives them, that holds the node of each.

A network also places agents that have no coordinates, by ``layout``:
``"spring"`` (the default up to 2,000 nodes, or 499 when SciPy is not
installed), ``"circle"`` (the default above that), ``"random"`` or a mapping
from node, or agent id, to ``(x, y)``. Agents with a ``node_id`` are
drawn at their node, so they can move along the network, and agents on the
same node are drawn side by side. The player draws the links of every node,
with or without an agent.

.. code-block:: python

   am.animate(model, edges=lambda m: m.graph, color="cluster_size")

``cells`` draws a 2D array indexed ``[x, y]`` under the agents, for example a
resource layer. It takes a function of the model, read at every recorded
frame, and colors values as ``color`` does (``cells_palette``,
``cells_cmap``). The cells cover the model's grid or space, or ``bounds``;
without any of these, cell ``(i, j)`` spans ``[i, i+1] x [j, j+1]``:

.. code-block:: python

   am.animate(model, cells=lambda m: m.sugar, cells_cmap="cividis")

Chart
-----

Under the scene, the player plots up to four numeric model reporters over
time, each scaled to its own range, with a marker at the current frame and
the values at that step. ``chart=["gini", "total"]`` picks reporters;
``chart=False`` removes the chart.

Controls
--------

Drag to pan (2D) or rotate (3D), scroll to zoom. **Space** plays and pauses,
**←**/**→** step, **Home**/**End** jump to the first and last frame, and **F**
fits the view. Hovering over an agent shows its id and color value. The player
follows the browser's light or dark setting; ``theme="light"`` or
``theme="dark"`` fixes it, and ``background=`` sets the scene color.

Saving a GIF or a video
-----------------------

:meth:`Recording.save <ambr.viewer.Recording.save>` writes an animation when the
path ends in ``.gif`` or ``.mp4``, and the HTML player for any other path:

.. code-block:: python

   recording.save("forest_fire.gif")  # pip install "ambr[viz]" pillow
   recording.save("forest_fire.mp4")  # pip install "ambr[viz]" "imageio[ffmpeg]"

A GIF needs ``ambr[viz]`` and Pillow. An MP4 needs ``ambr[viz]`` and
``imageio[ffmpeg]``. The HTML player needs none of them. They show
the scene as the player opens it, with the title, the step, the number of agents,
and any trails and cues, but no legend, chart or controls. ``height`` sets the
height in pixels and ``fps`` the speed. ``theme="auto"`` is light, and spheres
are drawn as flat circles.

Size of a recording
-------------------

The player adds about 0.6 MB to each file. Each frame stores 2 bytes per
coordinate and 1 byte per color and size value of every agent, compressed
with zlib; an array equal to the previous frame's is stored once. Positions
are kept to 1/65,535 of the drawn area and color values to 1/255 of
``[vmin, vmax]``. The forest fire above (2,178 trees, 81 frames) takes 0.61 MB
in all; 20,000 agents moving in 3D over 60 steps take 10 MB. ``every=k`` records
every ``k``-th step (and the last), and ``animate`` warns when a recording
holds more than 100 MB of agent data.

A model that approves an optimised GPU loop
(:meth:`~ambr.Model.approve_fast_path`) runs that loop without exposing
per-step state, so ``animate`` raises an error for it. The general GPU path and
CPU runs can be viewed.
