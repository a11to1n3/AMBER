# Changelog

## Unreleased

- Browser viewer:
  - `am.animate()` can draw trails and birth and death cues. Both stay off
    unless `trails=` or `cues=True` is passed. A trail splits at a wrapping
    edge. The wrap comes from `periodic=`, or from the `torus` of the model's
    grid or space. `periodic=True` or `False` sets every axis, and a sequence
    sets them one by one. A model that wraps coordinates itself and has no
    such torus, such as Sugarscape, Spatial SEIR or `examples/flocking.py`,
    needs `periodic=True` when trails are on (#237).
  - `Recording.save()` writes a GIF or an MP4 when the path ends in `.gif` or
    `.mp4`. A GIF needs `ambr[viz]` and Pillow. An MP4 also needs
    `imageio[ffmpeg]`. The HTML player still needs no extra packages (#237).

## v0.14.1 - 2026-12-31

- Verification & diagnostics:
  - `compare_modes()` now records an explanatory note in `report.notes`
    whenever automatic batching falls back to zero batches on a single-step
    model (for example, under random activation order) instead of silently
    reporting agreement between two identical Python loops (#256).
- Examples & documentation:
  - Modernized `examples/wolf_sheep.py` and `examples/sugarscape.py` to use
    staged dynamic populations (`spawn_agents` / `remove_agents`),
    `compare_modes()` parity checks (wolf-sheep), optional replacement
    (Sugarscape), and `am.animate()` HTML export (#238, #253, #254).
  - Updated the paper citation across `README.md`, `CITATION.cff`, and
    `docs/index.rst` to the AAMAS 2027 Findings arXiv preprint
    (`arXiv:2601.16292`) and added the AAMAS 2027 Findings acceptance
    announcement (#250, #255).
- CI & release automation:
  - Bumped `softprops/action-gh-release` from `3.0.6` to `3.1.1` in
    `.github/workflows/release.yml` (#256, superseding #251).

## v0.14.0 - 2026-12-27

- Dynamic populations & vectorized keyed draws:
  - Added `Model.spawn_agents`, `Model.remove_agents`, and
    `Model.flush_population_changes` with step-boundary staging,
    device-resident GPU compaction/append and `searchsorted` ID resolution,
    contract lifecycle tracking, and empty-table schema preservation (#235).
  - Added public vectorized keyed draws `view.draw(event, index=0)` on
    `AgentList`, `FilteredAgentList`, and scatter views with bit-for-bit
    `Agent.draw` parity across CPU and GPU while preserving existing `draw`
    columns (#246).
  - Added bulk `remove_agents(ids)` and automatic cleanup hooks on
    `Model.remove_agents()` for `GridEnvironment`, `SpaceEnvironment`,
    `NetworkEnvironment`, and CSR `Network` (#246).
- Contract verification:
  - Extended `contract="check"` activation-order monitoring to
    `GridEnvironment`, `SpaceEnvironment`, `NetworkEnvironment`, and CSR
    `Network` (#234).
- GPU ensembles & Simulation-Based Inference (`ambr[sbi]`):
  - Added `BatchedWealth`, `BatchedOpinion`, and `BatchedSchelling`
    GPU-batched model templates (#231).
  - Added multi-channel `(B, C, T)` observation support in `batch_simulate`
    and `sbi_batch_calibrate` for 1D CNN / sequence embedding networks (#230).
  - Added `examples/sbi_network_extinction.ipynb` and
    `examples/sbi_network_extinction.py` for stochastic-extinction calibration
    on `BatchedNetworkSIR` (#232), plus flow/device timing guidance (#221,
    #229).
- Data pipelines & visualization:
  - Added `examples/city_geospatial_pipeline.py` offline geospatial city
    pipeline with `am.animate()` HTML export (#233).
- Contributor onboarding & packaging:
  - Added root `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and
    updated `docs/contributing.rst` (#240).
  - Refreshed `docs/llms.txt`, `skills/ambr/SKILL.md`, and
    `skills/ambr/references/recipes.md` for dynamic populations, keyed draws,
    environment-aware `contract="check"`, new batched templates, and
    `(B, C, T)` SBI observations.
  - Bumped `packaging/conda-forge/recipe.yaml` to `0.13.0` (#219) and
    `softprops/action-gh-release` to `3.0.6`.

## v0.13.0 - 2026-12-21

- Simulation-Based Inference (`ambr[sbi]`):
  - `batch_simulate` and `sbi_batch_calibrate` now accept any `am.Model`
    subclass directly (not an instance), without rewriting it into `(B, N)`
    tensor form. Supports in-process execution (`n_workers=1`), spawned
    multiprocessing (`n_workers > 1` with picklability checks), custom
    `n_agents_param`, `model_device` (`"cpu"` or `"gpu"`), and `run_kwargs`.
  - Added `BatchedNetworkSIR` for SIR contagion on static sparse networks
    (`am.Network`, `am.NetworkEnvironment`, NetworkX graphs, `(src, dst)`
    tuples, `(E, 2)` edge lists, and `erdos_renyi`, `watts_strogatz`, and
    `barabasi_albert` constructors), using `scipy.sparse` on CPU (with a
    pure-NumPy fallback) and `cupyx.scipy.sparse` on GPU.
  - Added `BatchedSpatialSEIR` for cell-binned 2D torus spatial SEIR with
    Gaussian movement and optional per-run `vax_rate` and `move_sigma`.
- AI coding assistants & hybrid LLM adoption:
  - Added `docs/llms.txt` and an HTML-build hook generating `llms-full.txt`
    for Read the Docs / LLMs.
  - Added the cross-tool Agent Skill (`skills/ambr/SKILL.md` and
    `skills/ambr/references/recipes.md`, installable via
    `npx skills add a11to1n3/AMBER`).
  - Added `examples/hybrid_llm_policy.py` and `docs/hybrid_llm.rst` showing
    100k+ columnar agents steered periodically by a vendor-agnostic LLM
    policymaker callback with deterministic fallback.
  - Added `context7.json` and expanded the README introduction for the Agent
    Skill and `llms.txt`.
- Packaging:
  - Bumped the `packaging/conda-forge/` recipe to `0.12.0` and excluded
    `skills/` and `context7.json` from the sdist.

## v0.12.0 - 2026-12-20

- Simulation-Based Inference (`ambr[sbi]`):
  - Added `batch_simulate`, `sbi_batch_calibrate`, and `SBICalibrationResult`
    for amortized and sequential Neural Posterior Estimation (`NPE`) over
    `GPUEnsembleRunner` batches, with lazy `torch`/`sbi` imports and
    `sbi 0.28+` density-estimator config resolution.
  - Added `GPUEnsembleRunner.run(..., prefer_gpu=True)` with parameter length
    validation, and updated `BatchedWellMixedSIR` to respect the input array
    module so CPU/GPU execution stays consistent.
  - Added `examples/sbi_epidemic_calibration.py`, the Colab T4 notebook
    `examples/sbi_epidemic_calibration.ipynb`, `docs/sbi_calibration.rst`, and
    Tesla T4 throughput + 100-outbreak SBC benchmarks in
    `benchmarks/run_sbi_benchmark.py` and
    `benchmarks/results/sbi_calibration.json`.
- Data-native table ingestion:
  - Added `Model.add_agents_from_table(...)` (backed by `src/ambr/_table_io.py`)
    with duck-typed support for Polars `DataFrame`/`LazyFrame`,
    `.parquet`/`.pq`/`.csv`/`.ipc`/`.feather`/`.ndjson`/`.jsonl` files,
    Arrow PyCapsule sources as well as pre-PyCapsule PyArrow tables/batches and
    DuckDB relations, pandas `DataFrame` (with no-`pyarrow` fallback),
    GeoPandas `GeoDataFrame` (`geometry="centroid" | "drop" | "wkb"`), and
    column mappings.
  - Drops incoming `"step"` columns and renames incoming `"id"` to
    `source_id_column` (default `"source_id"`, or drops when `None`), making
    joins and `results.agents` round-trips straightforward.
  - Added `examples/parquet_census_epidemic.py` and `docs/data_pipelines.rst`.
- Docs and README:
  - Updated `README.md` and `docs/index.rst` for `ambr[mesa]` Python 3.11+,
    `am.animate`, `am.compare_modes`, `am.Memory`, `am.Network`,
    `sbi_batch_calibrate`, `data_pipelines`, and Mesa Schelling / viewer
    highlights.

## v0.11.1 - 2026-12-20

- GPU fixes:
  - `fused_random_walk` now works with `float64` arrays as well as `float32`.
    It raised `ValueError: Wrong type double` on `float64` inputs under CuPy.
  - `DeviceColumn` now supports `min()`, `max()`, `std()`, `to_list()`,
    empty-column reductions, arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`,
    unary `+`/`-`/`abs`), bitwise operators (`&`, `|`, `~`), and operand
    unwrapping for `DeviceColumn`, Polars, and NumPy inputs.
  - `KeyedDeviceRNG.choice()` now accepts a tuple `size` (including empty
    shapes and `replace=True`/`False`) with NumPy and CuPy parity.
  - `ArrayKernelModel.run(prefer_gpu=False)` now reports `"device": "cpu"`
    instead of the GPU name.
- Table, export, and optimization fixes:
  - Partial writes into `Object` columns (such as
    `agents.at[...].set(grid_position=...)` on `GridEnvironment`) now rebuild
    the column directly instead of joining, preserving the `Object` dtype and
    Python tuple values.
  - `animate` and `Recording` are exported in `ambr.__all__`, and the lazy
    export docstring names `animate`.
  - SMAC calibration uses ConfigSpace's `add()` (falling back to
    `add_hyperparameter()` on older versions) to avoid deprecation warnings.
- Docs and examples:
  - `SpatialWealthModel` in the quickstart and tutorial now places agents on
    `GridEnvironment` and transfers wealth between occupied grid neighbors.
  - `examples/gpu_quickstart.ipynb` uses integer wealth (`wealth=10`) and
    targets AMBER `0.11.0` or later; the science notebooks and
    `examples/spatial_seir_sweep.ipynb` install `ambr>=0.10.0`.
  - `examples/virus_spread_simulation.py` drops deprecated `ipywidgets.Layout`
    arguments.
  - `docs/api/gpu.rst`, `docs/api/index.rst`, `docs/api/performance.rst`,
    `docs/going_faster.rst`, `docs/mesa_adapter.rst`, `docs/viewer.rst`, and
    `README.md` are updated for 0.11.1 (including `DeviceColumn` operations,
    public reference links, and `RunOutcome`).

## v0.11.0 - 2026-12-20

- `ambr.mesa` is rebuilt. It was a second implementation of a part of Mesa, on
  which one of the 32 example models of Mesa 3.5.4 and mesa-examples ran. It is
  now Mesa itself, so every Mesa model runs under `import ambr.mesa as mesa`,
  with Mesa's results and in Mesa's time. Two things make it useful:
  - `ambr.mesa.columns(self.agents, "wealth")` gives the agents of a Mesa model
    as AMBER columns for a `with` block and assigns the changes to the agents.
    With its step in such a block, Mesa's Game of Life runs 14 to 20 times
    faster from 10,000 cells, and Mesa's Schelling example 1.7 to 2.1 times
    faster from about 8,000 households, with the same states.
  - `am.animate(model)` records any Mesa model whose agents have a place on a
    cell grid, a network or a continuous space.
- The extra `ambr[mesa]` installs Mesa 3.2 or later, which `ambr.mesa` now
  needs. Code written for the earlier `ambr.mesa` can need a change: a model
  from `ambr.mesa` is a Mesa model without AMBER methods such as
  `model.run()`. Call `model.step()` in a loop and read the results from
  Mesa's `DataCollector`, or write the model with `am.Model`. Models written
  with `am.Model` keep `run()` and `record_model()`.
- "Coming from Mesa" starts with a table of when AMBER is faster than Mesa and
  when it is slower.
- The documentation no longer has the pages "Roadmap to 1.0", "Deprecations",
  "Release gates", "Versioning policy" and "Public API surface". The release
  steps are in the contributing guide. The benchmarks page leaves out the
  measurements of releases before 0.9, which stay in `benchmarks/README.md`.
- The warning of an older name, such as `model.record`, names the replacement
  and no longer announces a removal in 1.0. All older names still work. The
  module `ambr.deprecation_inventory`, a list for that removal, is gone.

## v0.10.0 - 2026-12-19

- A model can end its run early. `self.stop()`, called in `setup()`, `step()`,
  `update()` or an agent method, lets the current step finish and be recorded,
  and `run()` then calls `end()` and returns. `results.info["steps"]` gives the
  steps taken. `am.animate` keeps the last step, `am.compare_modes` compares
  the steps up to the stop and reports modes that stop after different steps,
  and in `ambr.mesa` `stop()` sets `running` to false. The "Coming from
  AgentPy" programs use it.
- In a GPU run, `self.rng` has more of the methods of NumPy's generator:
  `shuffle`, `permuted`, `normal`, `lognormal`, `laplace`, `logistic`,
  `gumbel`, `rayleigh`, `weibull`, `pareto`, `triangular`, `standard_cauchy`,
  `standard_t` and `negative_binomial`. `choice` takes weights (`p`) and a
  tuple as `size`. CuPy's generator has none of these, so a model that used
  them raised `AttributeError` on the GPU. For the methods that are still
  missing, such as `zipf`, the error names a way around. `shuffle` refuses the
  array of an agent column, as NumPy 1.23 and newer do in a CPU run.
- In a GPU run, `self.rng.choice(..., replace=False)` and
  `self.rng.permutation(...)` work. Both raised `AttributeError`, because
  CuPy's generator has no `permutation`. `self.rng.choice(n, size=k)` with an
  integer `n` now draws from `range(n)`, as NumPy does, instead of raising
  `IndexError`, and a matrix is sampled by rows. The keyed generator
  (`make_keyed_device_rng`) gets the same two `choice` fixes. Draws from a
  one-dimensional array with replacement do not change.
- In a GPU run, `self.agents.array(name)` returns a device array also for a
  Boolean column without nulls, a numeric column with nulls and a column added
  during the run. It returned a NumPy array, which CuPy refuses to combine with
  the arrays of the other columns.
- In a GPU run of a model without agent objects, agents added during a step
  and a table assigned to `self.agents_df` reach the columns on the device. Up
  to 0.9.2 they did not, and some results were wrong without an error: after
  `self.add_agents(...)`, `self.agents.x.sum()` left out the new agents, and
  after `self.agents_df = self.agents_df.sort("x")` the columns kept the old
  order. Other models stopped with `ShapeError` or `ValueError`. Models with
  agent objects (`agent_class=...`) were not affected.
- In a GPU run, a Boolean attribute that a batched agent method has set is
  read with its new value. Up to 0.9.2, `self.agents.infected` and
  `self.agents.array("infected")` gave the values from before the method,
  while single agents and `agents_df` gave the new ones.
- In a GPU run, `scatter_max` is exact for Float64 columns and keeps NaN, as
  in a CPU run. Up to 0.9.2 it used `cupy.maximum.at`, which rounds the values
  to single precision and skips NaN.
- In a GPU run, `scatter_add` and `scatter_max` also work on Int8, Int16,
  UInt8 and UInt16 columns, and on Int64 columns with CuPy before 14.1, the
  version on Google Colab in December 2026 (14.0.1).
- A model with millions of agents runs faster. Reading or writing a whole
  column compared the ids of all agents each time, and `add_agents` turned
  NumPy arrays into Python lists. On an RTX 3090, an epidemic model with 7.6
  million agents took 1.2 s instead of 6.6 s for 200 steps and its setup.
- A parameter named like a dictionary method (`copy`, `items`, `values`, ...)
  raises a `UserWarning`, because `self.p.copy` is then the method and not the
  parameter. `self.p["copy"]` reads the parameter.
- Two case studies use AMBER to answer research questions
  (`docs/science/`). "Why do wealth distributions grow fat tails?"
  (`examples/wealth_tails.py`, `examples/wealth_tails.ipynb`) checks a kinetic
  exchange model against the exponential, gamma and Pareto laws and shows
  that, with saving rates that differ between agents, the share of the
  richest 1% keeps rising for many times as many rounds as there are agents,
  and that the level at which an economy settles grows with its number of
  agents. "How big does an epidemic get?" (`examples/epidemic_size.py`,
  `examples/epidemic_size.ipynb`) simulates up to 100,000 towns in one model
  to check the final-size theory of stochastic epidemics, and measures how
  variation in activity lowers the final size and the herd immunity
  threshold. The figures are drawn from records of runs on an RTX 3090
  (`docs/science/data/`) by `docs/science/make_figures.py`;
  `tests/test_case_studies.py` ties the pages to the records, and the CI
  notebook job runs both notebooks.
- Four more case studies, three of them with real data (`docs/science/`):
  "Where would measles spread?" puts the 1,129,795 pupils in the school records
  of Washington State in their real schools; "Can chance alone drive the lynx cycle?" compares
  predators and prey that are born and die at random with 114 years of lynx
  trapped in Canada; "Why do wild days on the stock market cluster?" fits
  traders who copy each other's mood to 100 years of daily returns; and "Do
  long-distance ties help a new habit spread?" measures when they do in towns
  of up to 10,000,000 people. Each has a script, a notebook, a record of its
  full run and tests that tie the page to the record
  (`tests/test_case_studies_2.py`). The overview page shows all studies
  with a picture each, sorted by field.
- Four case studies of classic models (`docs/science/`): "Did a third of the boys escape the
  school flu of 1978?" fits a model of every boy to the daily counts of an outbreak and shows
  why they cannot tell immune boys from silent infections; "When do neighbours cooperate?"
  runs Nowak and May's grid with and without a common clock and checks a formula for
  cooperation on networks; "How do opinions split into groups?" finds the tiny groups that
  theory predicts among 10,000,000 people; and "Does a flock form gradually or all at
  once?" follows up to 131,072 birds. Each has a script, a notebook, a record of its full run
  and tests that tie the page to the record (`tests/test_case_studies_3.py`).
- The Mesa-style benchmark (`benchmarks/run_mesa_style.py`) is re-timed on
  AMBER 0.9.2 against Mesa 3.5.4 (Apple M2 Pro, 50 steps). With the
  sequential pass from 0.9.1, the random-partner exchange runs 1.1–1.7 times
  faster than in Mesa from 10,000 agents up; on 0.9.0 it ran about three
  times slower. The own-field rule runs 2.9–4.4 times faster. Mesa stays
  faster at 1,000 agents and whenever AMBER makes one Python call per agent.
  The benchmarks page, the "Coming from Mesa" page and `benchmarks/README.md`
  quote the new record. A "When to use AMBER" section in the README separates
  column operations and the GPU from agent objects written like Mesa code.
- AMBER 0.9.2 in its column mode and on the GPU is timed next to Mesa 3.5.4
  on the four matched-rule workloads, on an Intel Core i9-11900KF and an RTX
  3090 (`benchmarks/results/column_gpu_mesa_0_9_2.json`). At 100,000 agents
  the column mode runs 6.8–85 times faster than Mesa and the GPU 110–761
  times faster; with 1,000 agents Mesa is faster than the column mode on SIR
  and than the GPU on Schelling. The README quotes this record instead of
  the 0.5.2 build; the benchmarks page and `benchmarks/README.md` add it.
- The framework scaling figure in the README, the benchmarks page and
  `benchmarks/README.md` is re-timed with AMBER 0.9.2 from PyPI next to
  AgentPy, Agents.jl, FLAME GPU 2, Melodie, Mesa, mesa-frames and SimPy, on
  an RTX 5090 with an AMD EPYC 7K62
  (`benchmarks/results/framework_scaling_0_9_2.json`). The Agents.jl port
  keeps its rules and draw order with typed containers; it is the fastest
  with 1,000 and 10,000 agents, and from 100,000 agents AMBER on the GPU is
  the fastest on all four workloads. `benchmarks/plot_framework_scaling.py`
  takes `--data` to replot the earlier 0.5.2 record.
- Package metadata (`pyproject.toml`, `ambr.__email__`) and `CITATION.cff`
  give the author's address at Universität Osnabrück.

## v0.9.2 - 2026-12-13

- `ambr.mesa` adds an experimental Mesa 3 compatibility adapter for trying
  existing Mesa model classes (such as wealth exchange and Schelling) on AMBER
  (`import ambr.mesa as mesa`) before rewriting into native vectorized AMBER
  (grid operations run in Python on CPU): `Model` (`run_for`, `run_model`),
  `Agent`, `DataCollector` (`model_vars`), `Cell` (`neighborhood`),
  `CellAgent`, `OrthogonalMooreGrid` (`ambr.mesa.discrete_space`), and
  `Scenario` (`ambr.mesa.experimental.scenarios`). `CellAgent.cell` writes
  `grid_position` and registers a `GridEnvironment` so `ambr.animate()` works.
  `DataCollector` reads plain string `agent_reporters` directly from the
  agent table and holds agent columns during callable `model_reporters`,
  returning pandas DataFrames when pandas is installed (or Polars DataFrames
  otherwise). On an Apple M2 Pro with Python 3.13.14 and Mesa 3.5.4 (median
  of five alternating runs, construction plus `run_for` with reporters), the
  wealth exchange takes 0.241 s vs 0.269 s in Mesa at 10,000 agents and
  2.41 s vs 3.03 s at 100,000 agents; Schelling takes 0.0576 s vs 0.0264 s
  at 30×30 and 0.659 s vs 0.383 s at 100×100. See `docs/mesa_adapter.rst`.
- `NPRandomCompat` (`src/ambr/base.py`) implements `__getstate__`/`__setstate__`
  and guards uninitialized/dunder lookups in `__getattr__`, fixing
  `RecursionError` during `pickle.loads` and `copy.deepcopy` on models.
- `Population._next_id()` tracks the maximum id of held rows in O(1) and
  caches the table's maximum id per frame (invalidating whenever a frame is
  handed out). Python-loop sweeps (`ambr._sweep.begin`) flush named
  pending-only columns into the table when starting outside an active sweep
  so they are held on the first sweep, and `begin_names` / `callable_names`
  expose the same column holding for callables.
- The docs drop the paper-versus-package audit page.
  `docs/from_agentpy.rst` shows the wealth, virus, flocking, segregation,
  forest fire, and button network demos from AgentPy 0.1.5 next to the
  AMBER programs, and compares seeds 1 to 5. The README links that page.

## v0.9.1 - 2026-12-12

- An agent method that gives a positive integer constant from one of its own
  Int64 fields to one agent runs as one sequential pass when automatic
  batching is on. The method tests that field with `>`, draws the agent with
  `self.model.random.choice` from a list of the sweep's agents in sweep order,
  adds the constant to that agent's field and subtracts it from its own. The
  pass makes the same draws and leaves the same values as the Python loop.
  `run(auto_batch=False)`, `run(contract="check")`, sweeps of fewer than 64
  agents, a `model.random` that is not `random.Random` or whose `choice` or
  `randrange` has been replaced, a list in any other order, and a GPU run stay
  in the Python loop.

## v0.9.0 - 2026-12-12

- AMBER has a logo, an ant carrying a drop of amber, and a pattern of drops
  that turn to point the same way. The README shows the logo in its title,
  and the docs show it in the sidebar and the browser tab.
  `docs/make_pattern.py` (`make pattern`) draws the pattern from a short AMBER
  model in which each drop is an agent.
- `Experiment(..., iterations=k)` runs `k` different replicates of a
  parameter combination that holds a `seed`: iteration 0 runs with the given
  seed and iteration `i >= 1` with a seed derived from it and `i`, the first
  32-bit word of `numpy.random.SeedSequence(seed, spawn_key=(i,))`. Before,
  all `k` runs used the given seed and were the same run. The experiment
  returns the same frames every time it runs. The `run_seed` column of the
  `model` and `agents` frames holds the seed each run used, and
  `info['run_seeds']` lists the seeds of each combination; the `seed`
  column holds the given seed. A single model run with a `run_seed` as its
  `seed` repeats that iteration. `self.p.seed` is the seed of the run, so a
  model that used it to build the same world in every repeat needs a
  parameter of its own for that. Results with `iterations=1`, and results of
  combinations without a `seed`, are unchanged.
- `grid_search`, `random_search` and `bayesian_optimization` average their
  `iterations` over the same seeds. Before, when the parameters held a `seed`
  the average was taken over `k` copies of one run. This includes every
  `bayesian_optimization` with `iterations > 1`: SMAC seeds each trial
  when the parameter space holds no `seed`.
- `am.iteration_seeds(seed, k)` returns the `k` seeds.
  `ParallelRunner.run_with_seeds(params, am.iteration_seeds(seed, k))` runs
  the replicates of an experiment in processes.
- `agent.remove()` takes an agent out of its model. The agent leaves
  `model.agents`, every other `AgentList` of the model and the agent table:
  `model.agents_df`, column reads such as `model.agents.wealth`, the cells of
  a grid and `results.agents` no longer contain it, and `results["agent_vars"]`
  has a row for it for each step at whose end it was in the model. A method
  call on the agents that is running (`agents.step()`, `activate_agents()`,
  a `stage_agents()` loop) does not call the agent if its turn had not come,
  and no other agent loses its turn. The object keeps `id`, `model` and the
  values of its attributes, later assignments change only the object, and no
  later agent gets its id. Views made earlier by `where` stop listing the
  agent. Method calls that are batched stay batched after a removal. A class
  whose agents set an attribute named `remove` keeps it as a column.
- `model.agents.remove(agent)` does what `agent.remove()` does. Before, it
  took the agent out of the list only: the agent's row stayed in the agent
  table, `results.agents` listed it with the values it had, a grid kept its
  cell occupied, and later method calls were no longer batched. `remove` on
  a list that is not `model.agents`, and `pop` and `clear` on every list,
  shorten the list only, as before. An agent put back with
  `model.agents.append(agent)`, `extend` or `insert` is an agent of the model
  again, as with `model.add_agent(agent)`: its row, with its id and the
  values the object holds, is the last of the table.
- An `AgentList` whose agents have all left it is empty: its length is 0, its
  columns have no values and a column write to it changes no agent. Before,
  it stood for the whole agent table, as a list that never held an agent
  object still does, and as `model.agents` does after `pop` or `clear` took
  its last agent.
- A method call on a list's agents, such as `agents.step()`, calls the
  agents that the list holds when it starts, in their order then. An agent
  taken out of the list before its turn is not called and no other agent
  loses its turn; an agent put back before its turn keeps that turn. An
  agent new to the list, such as one that `model.add_agents` makes during
  the call, is called from the next call on, as with Mesa's `do`,
  `where(...).step()` and `activate_agents()`. Before, taking an agent out
  of `model.agents` during `agents.step()` made the next agent lose its
  turn, and an agent added during the call was called in it after the
  others. `sort` and `reverse` on the list during the call set the order of
  the next call.
- `agents.of_type(AgentClass)` returns a view of the agents that are
  instances of a class, subclasses included, in list order. It is a view like
  the one `where` returns, and `view.of_type(AgentClass)` narrows a view. The
  list keeps the classes of its agents until an agent is added or removed or
  the class or id of an agent is assigned.
- A method call on a view calls the method that the view's own agents
  have. Before, the method was looked up on the first agent of the whole
  list, so in a model of sheep and wolves
  `agents.where(agents.kind == "wolf").hunt()` raised `AttributeError` when
  the first agent was a sheep. A method call on an empty view from `of_type`,
  from `add_agents(n, agent_class=...)` or from a `where` on either reaches
  no agent.
- `model.add_agents(...)` returns a view of the agents it made, of the type
  that `where` returns. Before, it returned `model.agents`, the list of all
  agents, so `wolves = self.add_agents(5, agent_class=Wolf)` after an earlier
  call held the sheep too. Code that used the result as the whole list now
  reads `model.agents`; `self.agents = self.add_agents(...)` leaves
  `model.agents` the list of every agent, as before, also when the call made
  only some of them. A method call on a view of every agent of
  `model.agents` in list order, such as the result of a model's first
  `add_agents` call, is batched as the call on `model.agents` is.
  `AgentList(model, n, AgentClass)` is the list of its `n` agents, as before.
- A Python-loop call holds agent columns from the first call after agents
  were added or removed, when the list holds the table's rows in order.
  Before, the first call after the table's rows changed read each agent's
  cells through the column descriptors.
- `docs/from_mesa.rst` maps Mesa's `agent.remove()` to `agent.remove()` and
  `model.agents_by_type[Wolf]` to `self.agents.of_type(Wolf)`, and describes
  how both differ from Mesa. The API pages for agents, agent lists, the model
  and the results describe removal, `of_type` and the result of `add_agents`.
- `am.AgentList(model, n, AgentClass)` gives each new agent a row in the agent
  table, as `model.add_agents(n, agent_class=AgentClass)` does, and both make
  the same table: `id`, `step` (the step at which the agents were made) and a
  column for each attribute set in `setup()`. Before, the agents of a new
  list had rows only after a write of a single agent's attribute, such as
  `self.wealth = 1` in `setup()`, had reached the table. On a list of agents
  that had set nothing, `agents.set(x=values)`, `agents.x = values` and
  `agents.at[ids].scatter_add(...)` raised `KeyError`,
  `agents.where(expression)` selected no agent, and `model.agents_df` and
  `results.agents` had no rows; when only some agents had set an attribute,
  the table had rows for those agents only. The new agents take the ids after
  the highest id in the table, 0 to n - 1 in an empty one; before, each list
  numbered its agents from 0, so a second list wrote to the rows of the
  first.
- An attribute that only some agents set in `setup()` is null for the other
  agents created by the same call. `add_agents(n, agent_class=...)` raised
  `ValueError: Attribute ... length mismatch` for such a class.
- A column written through a list that is not `model.agents`, such as
  `self.people.wealth = values` on `self.people = AgentList(self, n, Person)`,
  reaches the agents of the list. Before, `agent.wealth` kept the value the
  agent had set, and its next write replaced the column value.
- Agents can have an attribute named `count` or `step` with
  `add_agents`, and `add_agents(n, count=...)` makes a column of that name.
  Before, both raised `TypeError`.
- Agents that a `setup()` makes have ids of their own, and a `setup()` that
  reads the agent table before the model has any rows leaves one row per
  agent. Before, the new agents took the ids of the agents being made, and
  the read left a row without an agent.
- After `add_agents(0, ...)` the `id` and `step` columns of a model without
  agents are integers. Before, they had no type.
- An attribute that an agent sets to `None` is null in the agent table also
  when an agent that `add_agent` has not added yet has set attributes.
  Before, the agent kept the value it had.
- A column write or a `scatter_add` to an id that has no row in the agent
  table raises a `KeyError` that names the id and the calls that give agents
  their rows. Before, the message was the id alone or "target ID is outside
  the population".
- `GridEnvironment` keeps an index of its cells: the agent on each cell, the
  cell of each agent, and the empty cells. `get_agent_at_pos`,
  `add_agent_from_id`, `add_agent`, `remove_agent_from_pos`, `move_agent`,
  `get_random_empty_cell`, `get_empty_cells_in_radius` and `empty_positions`
  answer from it; before, each call read the `id` and `grid_position` columns
  of the agent table. The time of a lookup, a placement and a removal does
  not depend on the number of agents; a random empty cell, and the record of
  the empty cells at a placement or removal, take a number of steps that
  grows with the logarithm of the number of cells. The helpers
  return what they returned before, and `get_random_empty_cell` draws the
  same cells from the same seed: tests give a grid with the index and a grid
  that reads the table the same random calls, mixed with writes of
  `grid_position` by other code, and compare every answer, error and agent
  table. On an Apple M2 Pro, one step of the `SegregationModel` of
  `examples/smac_calibration_advanced.py` takes 0.62, 1.27, 2.75 and 5.60
  seconds at 500, 1,000, 2,000 and 4,000 agents, 9.0 times the time for 8
  times the agents (before: 0.86, 2.18, 6.29 and 19.2 seconds, 22 times),
  and the `update()` and recording that follow it 0.03, 0.05, 0.10 and
  0.20 seconds (before: 0.17, 0.61, 2.25 and 8.68).
- A placement, a move or a removal by these helpers is queued like an agent
  attribute write. `agent.grid_position`, the helpers, `model.agents_df`
  and `model.population.data` give the new position at once: the
  `grid_position` column takes the queued positions when the agent table
  is next read, or changed through the model or its population. A helper
  call no longer applies the pending attribute writes of other columns,
  which wait in the same way, unless one is for a column that the table does
  not have yet; a pending `agent.grid_position = ...` is applied by the next
  helper call. Of the values that an agent writes to one attribute between
  two reads of the table, only the last is stored, and a column does not
  take a wider type for a value that was overwritten before it was stored.
  A value that the column cannot hold raises its error at the next read of
  the table, no longer at a helper call; the read keeps the placements and
  the writes made before the last helper call, except that value.
- A subclass of `GridEnvironment` that replaces `positions`,
  `empty_positions`, `get_agent_at_pos` or `df` reads the agent table at
  each helper call, as before.
- The first helper call after a read of `model.agents_df` compares the `id`
  and `grid_position` columns with the index once and gives the model a copy
  of the returned frame. In-place edits of the returned frame made after
  that call do not change the model; before, they did until a placement
  replaced the model's table.
- `model.get_agent_data(agent_id)` returns its one-row frame without marking
  the agent table as held by other code: agent attribute reads keep their
  cached columns after it, and the grid helpers do not compare the table
  again.
- `Model.add_agent` and `Population.add_agent` hold back a row whose values
  fit the columns of the agent table as they are: an `int` for an Int64
  column, a `float` for a Float64 column, a `str` for a string column, a
  `bool` for a Boolean column, or None for a column of numbers, booleans or
  strings. The held rows are appended together, as one chunk of each column,
  when the table is next read or changed; before, each call appended its row
  and added a chunk to each column. A row of other values, a row with a new
  column, a row without an id and the first row of an empty table are
  appended in the call, with the column types, warnings and errors they gave
  before. `model.agents_df`, `model.population.data`, `population.size`,
  agent attributes, `agents.ids`, the grid helpers, `add_agents` and calls
  on all agents include an added agent at once: tests give a model that
  holds rows back and a model that appends each row in the call the same
  random calls and compare every answer, error, warning and agent table. On
  an Apple M2 Pro, `setup()` of the `SegregationModel` of
  `examples/smac_calibration_advanced.py`, which adds its agents and places
  them on the grid one at a time, takes 0.018, 0.034, 0.068 and 0.129
  seconds at 500, 1,000, 2,000 and 4,000 agents, 7.4 times the time for 8
  times the agents (before: 0.15, 0.35, 0.93 and 2.89 seconds, 19 times).
- On Polars 1.18, reading the agent table raised `SchemaError` when the
  pending agent attribute writes held values of one column for agents in
  another order than their rows (agent 4, then agent 2) together with a
  tuple for a column of Python objects, such as `agent.grid_position = (4, 3)`
  on a grid with placed agents. Polars 1.18 writes values into a column only
  at ascending row positions; the writes are now sorted by row first.
- When one read of the agent table stored values of a column of dicts, or
  None in a column without a type, together with the pending writes of other
  columns, a None that an agent wrote to one of those was not stored, and a
  `grid_position` that an agent wrote on a grid with placed agents raised
  `SchemaError`. Each column now takes its values apart from the others.
- `examples/gpu_quickstart.ipynb` runs a wealth model with `model.run()` and
  with `model.gpu().run()`, compares the two results, plots them, and times
  both for 100,000, 1,000,000 and 10,000,000 agents. It installs
  `ambr>=0.8.0` and asks Colab for a T4 GPU; without a GPU it says that none
  was found and runs the CPU parts. With `compare_modes()` it also checks
  that a rule with keyed draws leaves the same agent table in a Python loop,
  in batches on the CPU, and on the GPU. The README, the examples page and
  the GPU pages of the docs link to it on Colab. Tests run its code cells
  with smaller populations, without a GPU and, where CuPy finds one, on it.
- The GPU page of the docs says which CuPy versions cannot run `scatter_add`
  and `scatter_max` on an Int64 column in a GPU run: CuPy 14.0 and older
  raise `TypeError`, and CuPy 14.1 accepts them. Colab's GPU runtime had
  CuPy 14.0.1 on 8 December 2026, so the notebook keeps its coins in a
  Float64 column.
- `am.animate(model, steps=...)` runs a model and records its agents after
  setup and after every step for a browser player drawn with three.js. In
  Jupyter the returned `Recording` shows as the player (play, pause, single
  steps, frame slider, zoom and pan, 3D rotation, and the agent under the
  pointer); `Recording.save()` writes it to one HTML file that opens offline
  in a browser with WebGL 2. Agents are placed by `x`/`y` (and `z`) columns,
  a 2D `GridEnvironment`, a `SpaceEnvironment` or a network layout, and are
  colored and sized by agent columns; they may appear, move and disappear at
  any step. Missing color values are drawn in gray. `edges=` draws a network
  as it is at every frame, with agents at their nodes, `cells=` draws a 2D
  layer under the agents, over the model's grid or space, and a chart follows
  the model reporters. `animate` takes a model that has not run yet and needs no
  extra Python packages. See `docs/viewer.rst`.
- A model class that declares a default `seed` in `params`, such as
  `"seed": (int, 0)`, is seeded with it when the caller gives no seed:
  `self.random`, `self.rng` and `agent.draw` start from it, and two such runs
  are equal. Before, these runs were unseeded while `model.p` and
  `results.info` reported the declared seed, and only GPU device draws used
  it. `compare_modes` also uses the declared seed when its parameters give
  none, and `Experiment(..., iterations=k)` and `objective_function` derive
  the seeds of repeated runs from it as from a given seed. A class with no
  declared seed, or a given `"seed": None`, still runs unseeded.
- The README and the docs home page show three example models running: a
  forest fire, Schelling segregation and flocking. The examples page of the
  docs is a gallery with a picture of each model (wealth, forest fire,
  segregation, flocking, virus spread, button network), what the model
  does, which parts of AMBER it uses, and links to its script and notebook.
- `docs/make_gallery.py` (`make gallery`) draws the pictures by running the
  example scripts and recording the state of each model after every step.
  Tests check that the script's list of pictures, the picture files and the
  page agree, that the page lists every file in `examples/`, and that the
  script draws every picture.
- The example models that the gallery shows are rewritten so that their
  agents are rows of the agent table and their positions are plain columns.
  - `examples/schelling_vectorized.py` runs a step of Schelling's model as
    column operations, with no code that runs once per household.
    `examples/segregation_model.py` is the same model with a method per
    household. Before, both looked up positions and neighbours with calls
    that read the whole agent table for every household.
  - `examples/virus_spread_simulation.py` keeps its people in the agent
    table (`x`, `y`, `status`, `infection_time`) and runs a step as column
    operations. Before, the people were Python objects in a dictionary and
    the table was rebuilt from them at every step. A person infected at a
    step now starts to infect others at the next step.
  - `examples/flocking_tensor.py`: a boid is steered by the boids within
    `radius` of it, and its speed stays between `vmin` and `vmax`. Before,
    every boid steered toward the centre and the mean velocity of all
    boids, and the boids collapsed into one cluster.
  - The notebooks for the forest fire, flocking and button network models
    install AMBER in their first code cell, and the gallery links to them on
    Colab.
- Four classic models are added to the example gallery. Each has a script
  in `examples/`, a picture drawn by `docs/make_gallery.py`, and a docs page
  that describes the model, shows its code and says what a changed parameter
  does.
  - `examples/game_of_life.py`: Conway's Game of Life. The cells are the
    rows of the agent table, and a generation is computed from the `alive`
    column with array operations.
  - `examples/wolf_sheep.py`: wolf-sheep predation with grass. Sheep and
    wolves are two agent classes of one model (`agents.of_type()` selects
    one), and animals are born (`add_agents`) and die (`agent.remove()`)
    during the run.
  - `examples/sugarscape.py`: Sugarscape with constant growback. The agents
    act one after another in a random order (`activate_agents`), each moves
    to the free cell with the most sugar in its sight, and an agent whose
    sugar runs out is removed.
  - `examples/virus_on_network.py`: a virus that spreads over the links of
    an `am.NetworkEnvironment`. Nodes are susceptible, infected or
    resistant, and a step is computed with array operations over the links.
  - Tests check each model against its rule. The Game of Life equals a
    cell-by-cell implementation for 50 steps, a blinker has period 2 and a
    glider moves one cell in four steps. In the wolf-sheep model every
    living animal acts once per step, no dead one acts, and the recorded
    counts equal the numbers of living animals. In Sugarscape the sugar
    harvested equals the sugar that left the grid. On the network the three
    counts sum to the number of nodes at every step, and the virus passes
    only along links. Further tests run the code that the pages print and
    compare every number that the pages state with a new run.
- `docs/environments_schelling.rst` explains the two Schelling examples.
- `docs/from_mesa.rst` ("Coming from Mesa") is a page for readers who know
  Mesa 3. It shows the wealth exchange of Mesa's tutorial in Mesa and in
  AMBER, where the agent's `step()` is the same text and both programs print
  the same result for the same seed. It lists the AMBER call for each Mesa
  call, describes what works differently (the step counter, one list for
  all agent classes, removed agents, random order, parameter sweeps), reports
  timings of both frameworks, and lists what each framework has that the
  other lacks. The README, the quickstart and the docs index link to it.
  Tests run the page's code, evaluate every call in its table and compare its
  timings with the benchmark records.
- `benchmarks/run_schelling_examples.py` times a step of the Schelling
  example that ships with Mesa 3 and of AMBER's two Schelling examples. On an
  Apple M2 Pro with Mesa 3.5.4, a step with 8,000 households takes 12 ms in
  Mesa's example, 0.66 ms in `examples/schelling_vectorized.py` and 47 ms in
  `examples/segregation_model.py`. With 80 households Mesa's example is the
  fastest of the three. Results: `benchmarks/results/schelling_examples.json`.
- `docs/from_agentpy.rst` no longer says that Mesa has schedulers, which
  Mesa 3 does not have.
- Python 3.14 is supported: the CI test matrix and the release wheel tests
  run on it on Linux, macOS and Windows. Coverage runs of the test suite
  measure with the trace function on every Python version
  (`core = "ctrace"`). From Python 3.14 coverage.py measures with
  `sys.monitoring` by default, and AMBER runs agent calls in the Python loop
  while a monitoring tool is registered, as it does under a trace function.
- `pip install "ambr[pandas]"` installs pandas and pyarrow, which
  `results.model.to_pandas()` and `results.agents.to_pandas()` need. After a
  plain `pip install ambr` these calls raised `ModuleNotFoundError` for
  pyarrow. The oldest versions that convert results are pandas 1.3.5 and
  pyarrow 7.0.0; the minimum-dependency CI job runs with them.
- `examples/quickstart.ipynb` holds the wealth model of the README and the
  quickstart, with a plot and the `step_vectorized()` version. The README,
  the docs home page and the quickstart link to it on Colab. A test keeps its
  code the same as the pages'.
- The PyPI page links to the documentation, and its summary says what the
  package is: "agent-based modeling in Python on Polars columns, with
  optional GPU execution". The docs home page is titled "AMBER ABM:
  agent-based modeling in Python", lists the features the README lists, and
  no longer repeats the release notes. Docs pages on Read the Docs name one
  canonical URL each, and their titles no longer carry the version.
- `agents.random_agent()` returns a random agent of a view, drawn with
  `model.rng`, for rules that act on another agent:
  `self.model.agents.random_agent().wealth += 1`. It takes the place of
  `agents.by_id(agents.random())`, whose `random()` returns an id.
  `agents.random()` draws the same ids from the same seed as before, in less
  time. On an Apple M2 Pro with 10,000 agents, a pick takes 0.4 microseconds
  with `random_agent()`, and an id from `random()` 1.2 instead of 2.0
  microseconds. `model.rng` takes about half the time it did to read.
- `ambr` now requires Polars 1.18 (was 0.20) and networkx 2.6 (was 2.5);
  NumPy stays at 1.21. These are the oldest versions on which the full test
  suite passes. On Polars 1.17, 2 tests fail, both writing integers beyond
  the Int64 range, and older versions fail more. networkx 2.5 cannot be
  imported with NumPy 2, so `import ambr` failed with that pair. The
  minimum-dependency CI job now runs the full test suite on Polars 1.18.0,
  NumPy 1.21.6 and networkx 2.6, in place of eight test files.
- A `SpaceEnvironment` or `NetworkEnvironment` created before
  `add_agents()` now records positions: its column is created when the
  first agent is placed. Before, `set_position()` and `move_agent()`
  raised a missing-column error.
- On NumPy before 1.25, writing integers beyond the Int64 maximum into an
  Int64 column, for example from an agent rule, raised a Polars
  `InvalidOperationError` instead of giving the column a type that holds
  them. The range check compared uint64 values with the Int64 bounds in
  float64, where 2**63 equals 2**63 - 1; it now compares Python integers.
- A model parameter that Polars cannot put in a column, such as a dict of
  NumPy arrays on Polars 1.30, no longer stops the model from being created:
  its column in `model.model_df` holds the value as a Polars Object.
- A Python-loop call (`agents.step()`, `agents.call()`,
  `activate_agents()`) gives the same agent table as writes queued one by
  one when code changes the table without the write queue before the next
  flush. The call queues a value only when it is not the object the column
  held before, so writes such as `x = x`, `True` over `True`, or a value
  written and set back were not queued; a queued write puts its value back
  over a later change of the table, and these did not. The call now keeps a
  record of such writes until the next flush. `population.set_agent_value()`,
  `batch_update()`, `batch_update_by_ids()`, the `population.data` setter and
  `replace_frame()` queue them before they change those columns, and a flush
  that gives a column a wider type counts them, as it counts queued writes.
  Called while agents run, `set_agent_value()`, `batch_update()` and
  `batch_update_by_ids()` now first end the call's holding of columns, as
  the other two do, so the agents after them read the changed table. The
  record costs about 13 ns per write in such a call: on an Apple M2 Pro,
  100,000 own-field writes take about 1.3 ms more per step.
- The type a column takes when agents write numbers of mixed types to it no
  longer depends on the order of the writes. NumPy scalars among values of
  other types count as the Python numbers they hold: `np.float32(0.5)`
  written together with integers gives Float64 in any order (before:
  Float32 when the float32 came first). Writes of one NumPy type keep its
  type.
- Python-loop calls that write other agents' fields take less time. A write
  to a held column looks the agent up in the held values, not in a second
  table keyed by `id(agent)`. When a quarter or more of a held column's
  values changed, the flush writes the whole column at once, provided the
  agent table is still the one the call read and the column keeps its type.
  Pending writes still hold only the changed values. `model.random` and
  `model.nprandom` check inline whether the contract monitor records an
  activation. Steps of the Boltzmann wealth exchange in
  `benchmarks/run_mesa_style.py`, timed on an Apple M2 Pro (minimum of
  interleaved runs):
  - 100,000 agents: 70 ms instead of 80 ms (Mesa 3.5.4: 23 ms).
  - 1,000,000 agents: 1.00 s instead of 1.35 s (Mesa 3.5.4: 0.36 s).
- `benchmarks/run_mesa_style.py` times the same Mesa-style agent code
  (an agent class with `step()`, activated by `self.agents.step()` or Mesa's
  `self.agents.do("step")`) in AMBER and Mesa 3, and checks that every lane
  ends in the same state. On an Apple M2 Pro at 100,000 agents and 50 steps,
  an own-field rule takes 0.19 s in AMBER and 0.76 s in Mesa 3.5.4; the
  Boltzmann wealth exchange with a random partner takes 4.8 s in AMBER and
  1.7 s in Mesa. Results and figure: `benchmarks/results/mesa_style.json`
  and `.svg`.
- `agents.random()` draws an index into the kept agent ids instead of
  converting every id to a Python list on each call. With a NumPy generator
  it returns the same ids as before and leaves the generator in the same
  state. A call takes about 1.3 µs at 10,000 agents (313 µs before), so a
  model in which each agent picks a random partner no longer slows down with
  the square of the population: 10,000 agents for 20 steps run in 0.30 s
  instead of 45 s.
- Agent attribute reads in the Python loop keep the agent table's column
  names and height until the table changes. After 64 reads of the same table,
  a column that holds no lists, arrays or structs is read from a Python list
  (tables of up to 1,000,000 rows). A frame handed out through
  `model.agents_df`, `agents.frame` or the results of `run()` can be edited
  in place, so reads of it go to the frame itself until the model replaces
  it.
- `Model.random`, `Model.nprandom` and `Model.rng` are properties that tell
  the contract monitor when an activation reads a shared stream. `Model` no
  longer overrides `__getattribute__`, so reading another model attribute,
  such as `model.p`, costs about 8 ns instead of 85 ns. The streams keep
  their values under the same keys in `model.__dict__`.
- Each column of the agent table is a data descriptor on the agent class, and
  `Agent` no longer overrides `__getattribute__`. Looking up a method on an
  agent costs about 31 ns instead of 274 ns and `agent.model` about 7 ns
  instead of 101 ns. A column read takes about 0.41 µs and a write about
  0.40 µs (1.3 µs and 1.0 µs before). A rule that updates one field of
  100,000 agents in the Python loop runs 20 steps in 1.0 s instead of 6.1 s,
  with the held columns described below.
  A plain class value with a column's name, such as `energy = 10`, is still
  what `AgentClass.energy` returns and what agents read until the agent table
  has a column of that name; `vars(AgentClass)` lists one descriptor per
  column. The descriptor is a `property`, so code that collects the
  properties of a class finds the columns among them; its `fget(agent)`
  returns what `agent.<column>` returns, and `help(AgentClass)` lists a
  column under "Data descriptors", without the plain class value.
  `super().energy` in a subclass method reads the column, as `self.energy`
  does; before, it returned the base class's value. Agents of class `Agent`
  itself read their columns through descriptors on `Agent`. Each subclass
  gets descriptors of its own, also where `Agent` has one, and a sweep of its
  agents leaves those on `Agent` in place.
- An agent method that automatic batching leaves to the Python loop, called
  as `agents.<method>()` or `agents.call(...)` on at least 64 agents and at
  least an eighth of the model's agent list, holds the columns of numbers,
  booleans and strings that its code names in one dict per column while it
  runs. Its code includes the class methods it names and the base-class
  definitions that `super()` reaches. A read of a held column is a dict
  lookup, a write stores the value there and on the instance, and when the
  call ends each changed value is queued as the write it stands for. Code
  that reads queued writes or changes the agent table, the agent list or an
  agent class ends the hold first, and so do writes of `id`, `model`,
  `__class__` or `__dict__`, attribute deletions, and writes of a held
  column by objects the call did not load, such as copies of agents. The
  final agent table, the instance values and what each agent reads are
  those of the per-write path. A rule that updates one field of 100,000
  agents runs 20 steps in 1.0 s instead of 3.5 s (Mesa 3.5.4: 0.35 s).
  Calls under `run(contract=...)` and on a GPU run as before, and so do
  calls on models that override `_queue_write`, on agent classes that define
  `__eq__` or `__hash__` or share a column descriptor with one, and on a
  column while an agent holds a callable under its name. While a call holds
  a column, `AgentClass.<column>` returns the column descriptor instead of
  raising `AttributeError`, and reads of the column do not see in-place
  edits of an agent frame handed out before the call.
- `activate_agents()` and `ambr.activate()` hold columns as
  `agents.<method>()` does, for each phase they call (`step`, and then
  `advance` in simultaneous mode), unless a contract monitor watches the run.
  An agent method that calls `activate_agents()` ends the hold of the call it
  runs in first. While the model has no index from agent ids to table rows,
  as when nothing has read the agent table since it changed, a column is
  held only if every agent has a pending write of it, because such reads do
  not use the table. The final agent table is the same as without holding.
  Random activation of a rule that updates one field of 100,000 agents runs
  20 steps in 1.7 s instead of 4.2 s (Mesa 3.5.4 `shuffle_do`: 0.80 s), and
  sequential activation in 1.1 s instead of 3.5 s (Mesa `do`: 0.36 s).
- A Python-loop call that holds columns writes no attribute of the agent
  classes. Each class keeps one descriptor object per column, and the call
  switches that object to its holding state and back. CPython 3.13 and 3.14
  give a class at most 1,000 type version tags, one for each time the class
  is looked up after one of its attributes was replaced, and a class with
  none left runs without the interpreter's attribute and method caches. On
  an Apple M2 Pro with Python 3.13.14, 1,500 Python-loop steps
  (`run(auto_batch=False)`) of the Boltzmann wealth exchange of
  `benchmarks/run_mesa_style.py` with 10,000 agents take a median of 7.0 ms
  per step in steps 1–500 and 6.9 ms in steps 501–1,500; its own-field rule
  takes 4.2 ms in both.
- Models can run in several threads of one process, each thread with its
  own models, also when the models share agent classes: each run ends with
  what it gives alone. A Python-loop call that holds columns belongs to the
  thread that made it, and one call holds columns at a time in the process.
  While it runs, a call in another thread holds no column and reads and
  writes through the column descriptors, and another thread's reads and
  writes of the agents of its own models leave the hold in place. Values
  that a batch leaves to store on the agent instances are stored by one
  thread at a time, and two threads that first write the same attribute of
  an agent class give the class one column descriptor. Work on a model that
  a step hands to another thread and waits for reads and writes what the
  same work does in the step. After a `KeyboardInterrupt` while a
  call takes or gives back its columns, the thread's next call gives them
  back, and later calls hold their columns as before. Two threads that use
  the same model at the same time are not supported.
- A checked run (`contract="check"`) of a model that holds one of its
  agent classes compares and restores that class without its column
  bookkeeping: the class's column registry and its column descriptors that
  have no class default. A restore keeps the descriptors that the class
  gained since the snapshot and puts back those it lost, and the check of
  the step's state reports a lost descriptor as a change. While such a run
  goes on, another thread that first writes or reads an attribute of the
  class for a model of its own leaves the run's certificates as they are
  alone, and its own agents read what they read alone.
- `Agent.__init__` writes `model`, `id` and `p` into the instance dict when
  the agent class defines none of these names and does not override
  `__setattr__`, with the same effects as writing them through
  `Agent.__setattr__`. Creating an agent costs about 0.4 µs instead of
  1.0 µs.
- `add_agents(n, agent_class=...)` reads each new agent's attributes from its
  instance dict when no GPU run is active, adds them to the new columns as
  each `setup()` returns, and turns off automatic cyclic garbage collection
  while it creates the agents (a collector that was off stays off). The
  columns hold the values each agent has after its own `setup()`, as before.
  Creating 100,000 agents whose `setup()` sets one attribute takes 0.13 s
  instead of 0.24 s (Mesa 3.5.4 `create_agents`: 0.13 s), and creating
  100,000 agents without attributes takes 0.078 s instead of 0.18 s (Mesa:
  0.13 s).
- A Polars expression written to every agent, as in
  `agents.set(wealth=pl.when(w > 0.5).then(w * 0.99).otherwise(w + 0.1))` or
  `agents.wealth = expr`, is evaluated with one `with_columns` over the agent
  table when the view covers every row in table order and no id is null.
  Other views still match their ids and join. Rows where the expression gives
  null keep their value, as before. A run of 20 steps that writes one such
  expression per step, setup included, takes 8 ms instead of 0.13 s at
  100,000 agents and 64 ms instead of 1.6 s at 1,000,000 agents.
- A Polars expression written to agents no longer changes values silently.
  Polars gives the column the supertype of its values and the expression's;
  when that type would round, truncate or reinterpret a value that a row
  keeps or a new value, the column takes the type that a write of the same
  values through a view gives it, and the write raises `TypeError` when no
  type holds both. Before, `agents.set(x=pl.when(pl.col("id") == 0).then(1.5))`
  turned an Int64 column holding 2**53 + 1 into Float64 and stored 2**53; it
  now raises `TypeError`, and with `then(1.0)` the column stays Int64. A
  Datetime and a number written to one column raise `TypeError` instead of
  turning the datetimes into numbers. Writes whose values Polars' type holds
  exactly give the same column as before.
- `add_agents` stores a Polars Series in its own type, as it stores a NumPy
  array, instead of converting it to Python values: a Float32, Int32 or
  UInt8 Series no longer becomes Float64 or Int64, a Categorical or Enum
  Series no longer becomes String, and a nanosecond Datetime or Duration
  Series keeps its nanoseconds instead of being cut to microseconds.
- New agents no longer change values when they meet an existing column of
  another type in `add_agents` or `add_agent`. The column keeps its type when
  the new values convert to it exactly and otherwise takes the first type
  that holds the old and the new values exactly, as a write through a view
  does; when Boolean, integer, float, datetime or duration values have none,
  `TypeError` is raised and no row is added to the agent table. Before, 2.5
  added to an Int64 column was stored as 2, 0.1 added to a Float32 column was
  rounded to Float32, 2 added to a Boolean column became `True`, 300 added to
  a UInt8 column turned the column into strings, an integer added to a
  Datetime column became a datetime, and 2**53 + 1 added to a Float64 column
  was rounded. Strings and other non-numeric values are added as before.
- Columns that a later `add_agents` or `add_agent` call adds follow the
  existing columns in the order given. Before, their order depended on
  Python's string hashing, so it could differ between runs of the same
  model.
- Lists and Arrays of Boolean, integer, float, datetime and duration values
  follow the type rules of single values element by element, on every write
  route and in `add_agents`. Before, Polars cast their elements without a
  check: `[3.5]` added to a List(Int64) column was stored as `[3]`, `[300]`
  added to a List(UInt8) column raised, and a write could round integers
  beyond 2**53 in a list. Now `[3.5]` gives List(Float64), `[300]` gives
  List(Int64), and a list that no type holds exactly raises `TypeError`. An
  Array column that widens stays an Array when the new lists have its width.
- A write of an Array of the column's type through a view no longer
  changes null elements. Before, null elements of the column became NaN (and
  an integer Array column became Float64), null elements of the written
  values became 0, and the empty slots of a `Memory` written this way became
  NaN, so `mean()` gave NaN for those agents.
- `None` assigned to a List or Array attribute of an agent is stored as a
  null. Before, the write was dropped and the old list kept.
- Values written one by one reach the agent table without a change: agent
  attributes set before the table is next read (one at a time or in a sweep
  of `agents.step()`), and the items of a Python list assigned to a view or
  passed to `add_agents`. Polars gave such values one inferred type and
  converted the others to it, so `2**53 + 1` set on one agent and `2.5` on
  another stored a rounded integer, `2.5` after a NumPy integer was stored as
  2, `2.5` after a NumPy Boolean as `True` (1.0 in a float column), and a
  string after a NumPy
  integer as null. The values now take the inferred type when it holds them
  all, and otherwise the first type that holds them all exactly; when there
  is none, `TypeError` names the column and the table keeps its values.
  `add_agents(2, x=[1, 2.5])` gives Float64 instead of raising a Polars
  error, and `add_agents(2, x=[[1], [2.5]])` stores `[2.5]` instead of `[2]`.
- A call to `add_agents(n, agent_class=...)` that raises, in an agent's
  `setup()` or when the agent table takes the new rows (a column of the
  wrong length, or values no column type holds), adds no agents. Before,
  the agents created before the error stayed in `model.agents` without
  rows in the agent table, and the next call gave its agents the same ids,
  so `model.agents` listed two agents with one id. The created agents now
  leave the agent list again, with the writes their `setup()` queued.
- Agent methods that read and write only the agent's own Int64, Float64 and
  Boolean fields batch as column operations. They can use `if`, `elif` and
  `else`, local variables, `and`, `or`, `not`, conditional expressions,
  comparisons, `+`, `-`, `*`, `/`, `//`, `%`, `abs()`, `min()`, `max()` and
  integer, float and Boolean constants. Before, own-field updates batched only
  as additions and subtractions of integer constants under at most one
  condition. A batch writes each field only for the agents that assign it and
  gives the same agent table and agent values as the Python loop. A sweep runs
  in the Python loop when some agent would divide by zero (new fallback kind
  `division_by_zero`), an integer result would leave the Int64 range, an
  integer beyond 2**53 meets a float, or a value's type differs from its
  column's. On an Apple M2 Pro, the rule `if self.wealth > 0.5: self.wealth =
  self.wealth * 0.99`, `else: self.wealth = self.wealth + 0.1` runs 20 steps
  over 100,000 agents in 0.04 s instead of 0.84 s in the Python loop (Mesa
  3.5.4: 0.23 s); with agent creation, the run takes 0.18 s (Mesa: 0.32 s). On
  an NVIDIA RTX 3090 under `gpu()`, with the device synchronized after each
  step, the 20 steps take 0.033 s at 100,000 agents and 0.31 s at 1,000,000
  after a warm-up run of the same size in the same process (best of three).
  The first run in a process takes 0.19 s and 0.47 s, almost all of it in its
  first step.
- A batched CPU sweep that updates every agent keeps each updated field as
  one pending column and makes the per-agent pending entries only when code
  reads or changes them one by one; the next batch and the flush read the
  column at once. The agent objects receive the new values when code next
  reads or changes an agent's attributes through the agent (`vars(agent)`,
  `agent.__dict__`, assignment, deletion, copying, pickling) and at the end
  of `run()`; until then attribute reads return them from the agent table. A
  dict kept from an earlier `vars(agent)` call shows them after that. The
  agent table, attribute reads and the values on the agent objects are those
  of the Python loop. On an Apple M2 Pro, a step of the rule `if self.wealth
  > 0.5: self.wealth = self.wealth * 0.99`, `else: self.wealth = self.wealth
  + 0.1` over 100,000 agents takes about 0.4 ms instead of 6.8 ms: 20 steps
  take 0.04 s instead of 0.16 s (Mesa 3.5.4: 0.23 s), and with agent creation
  the run takes 0.18 s instead of 0.38 s (Mesa: 0.32 s). At 1,000,000 agents
  the 20 steps take 0.38 s instead of 1.70 s (Mesa: 2.59 s).

## v0.8.0 - 2026-12-05

- `ambr.Network` stores edges between agents as compressed sparse row
  arrays. `sum`, `mean`, `min`, `max` and `count` aggregate a column over
  each agent's neighbours in a pass over those arrays on the CPU or a CUDA
  kernel during `model.gpu().run()`, and return one value per agent. The CPU and GPU give
  the result of the Python loop over the neighbours in networkx order, bit
  for bit; integer sums are exact or raise `OverflowError`.
  `Network.from_networkx()`, `to_networkx()`, `add_edges()` and
  `remove_edges()` build and change the network.
- `ambr.Memory` keeps the last `window` values pushed for each agent in one
  `Array(dtype, window)` column of the agent table. `push()` and `clear()`
  change every agent's memory at once, and `count`, `sum`, `mean`, `min`,
  `max` and `last` return one value per agent; the CPU and GPU give the
  result of the Python loop over each agent's values, bit for bit. During
  `model.gpu().run()` the memory stays on the device until a host read.
  `agent.<name>` gives the same operations for one agent, and a method
  whose body only pushes own fields or constants into memories runs as one
  vectorized push per memory.
- Package metadata, the citation file, the README and the documentation name
  the project AMBER ABM, to set it apart from the Amber molecular dynamics
  package. The PyPI name and the import name stay `ambr`.
- A conda-forge recipe for `ambr` is in `packaging/conda-forge/recipe.yaml`.
- With Polars 1.x, a step in which a thousand or more agents write an
  attribute that holds Python objects, such as a `deque`, no longer fails
  inside Polars; the column keeps the Object type.
- `model.agents` keeps the ids of its agent objects between column reads
  and writes such as `agents.array()`, `agents.x = ...` and `agents.ids`,
  and reads them again only after the agent list or an agent's `id`
  changes. Each such call used to read every agent's id in Python, about
  130 ms at a million agents.
- Batched agent methods (`agents.step()`, `agents.call(...)`,
  `activate_agents()`) keep the per-agent checks a sweep passed: class,
  `id`, `model`, instance attributes that replace the method, and callable
  field values. The next sweep over the same agents checks them again only
  after the agent list or the ids in the agent table change, or after an
  agent gains or loses an attribute, stores a callable, or has its `id`,
  `model`, `__class__` or `__dict__` assigned. Each call used to check every
  agent object in Python. On an RTX 3090, a batched GPU step of `self.age += 1`
  over a million agents took about 270 ms and takes about 2.5 ms.
  Writes through `object.__setattr__` or `agent.__dict__` after a sweep has
  kept its checks are not seen by later sweeps.
- On the CPU, a batched sweep that updates every agent, such as
  `self.age += 1` or a bounded random walk, queues each updated field as one
  column instead of one pending write per agent, and the flush at the end of
  the step writes that column into the agent table at once. The writes stay
  pending until the flush, as in the Python loop. If code changes the
  pending writes of that field before the flush, for example with a Python
  write to one agent, the flush applies them one agent at a time as before.
  A batched CPU step of `self.age += 1` over a million agents took about
  290 ms and takes about 65 ms. Conditional sweeps still queue one write per
  selected agent.

## v0.7.1 - 2026-12-04

- Swapped-order replay under `contract="check"` treats more model and
  private agent state as immutable values or records and restores it, so
  `activation_race` reports for models that hold it get a
  `divergence_witness`. Previously the swap was skipped whenever the
  state reached a value listed in the next three items.
- Kept as immutable values and compared by value: NumPy data types without
  fields, subarray shape, or metadata, other than `StringDType` (compared
  with NumPy's `==`); slices whose start, stop, and step are immutable
  values; and `operator.itemgetter` and `operator.attrgetter` objects whose
  arguments are immutable values (compared by their arguments). Polars data
  type classes such as `pl.Float64` are treated as library code and
  compared by identity, as AMBER's own classes are.
- Recorded field by field and restored in place: Polars data type instances
  (`pl.Float64()`, `pl.List(pl.Int64)`, `pl.Struct(...)`) and struct fields;
  and dataclass instances and namespaces held by a plain object's
  attributes, which were kept by identity only.
- Recorded and restored: `functools.partial` objects (function, arguments,
  keywords dict, and attributes), and NumPy ufuncs such as `np.maximum`
  (attribute dict) and NumPy's public functions such as `np.sum`
  (attribute dict and Python implementation). An object with no attributes
  held by a plain object is recorded as having none.
- A frozen dataclass, or a Polars data type instance or struct field, whose
  fields all hold immutable values is compared by its fields, so a step
  that rebinds an attribute to an equal new one neither changes model state
  for the certificate nor counts as a divergence.
- Enum members are still compared by identity, but their state is now
  recorded and put back: the value (`_value_`), the other attributes
  except the ones enum sets, and slots (`__slots__`). This covers every
  member the replay state reaches, also inside an immutable value, a dict
  key, a set item, or an Object column of a Polars frame or of the agent
  frame (a public agent attribute such as `(Colour.RED, 1)`). Before, a
  swapped replay that changed a member's state left the change in the
  forward run, so `contract="check"` could differ from `contract="off"`,
  and a step that changed it did not count as a change of model state for
  the certificate.
- The swap is still skipped for a Polars expression or `LazyFrame`, a class
  with a custom metaclass such as an enum class or an ABC, a
  `pl.Categorical()` that holds a `pl.Categories` object, a ufunc made by
  `np.frompyfunc`, a structured NumPy data type, one with metadata,
  `StringDType`, a slice or getter that holds a mutable value, an enum
  member with a mutable value, attribute, or slot, and an object with attributes held below
  a plain object, also through a dataclass.
- Column writes follow one rule on CPU and GPU: when every written value
  converts to the column's type exactly, the column keeps its type;
  otherwise a whole-column write gives the column the value's type, and a
  partial write (view, `at[...]`, `set()`, agent attribute, `scatter_add`,
  `scatter_max`) widens the column to a type that holds its existing and new
  values exactly, or raises `TypeError` naming the column when Boolean,
  integer, float, datetime and duration types offer none. No write truncates,
  rounds, wraps or reinterprets a value any more; writes involving strings,
  lists, structs or objects keep the type Polars chooses. Behaviour changes:
  - CPU: `agents.x = 0` keeps a Float64 column Float64 (it gave Int64), and
    `agents.f32 = 0.5` keeps Float32 (it gave Float64).
  - CPU and GPU: a view write of 2.5 to an Int64 column gives Float64 (it
    stored 2), and 300 written through a view to a UInt8 column gives Int64
    (it stored 44). `set()` on a view and agent attribute writes follow the
    same rule: `agent.u8 = 5` keeps UInt8 and `agent.b = 1` keeps Boolean
    (both gave Int64).
  - An integer written to some rows of a Datetime column, or a fraction to
    some rows of an Int64 column holding integers beyond 2**53, raises
    `TypeError`; it turned the column into Int64 or rounded the integers.
  - GPU: whole-column assignment gives the CPU result: 300 to a UInt8 column
    gives Int64 (it stored 44), 2.5 to an Int64 column gives Float64 (it
    stored 2), and large integers written to a float column are no longer
    rounded.
  - `scatter_add` and `scatter_max` keep the column type when every result
    fits (an Int32 column after `+= 1` stays Int32) and otherwise widen as
    above; GPU `scatter_add` and both devices' `scatter_max` truncated a
    float into an integer column, and CPU `scatter_add` widened Int32 to
    Int64.
  `commit` still keeps the column type and converts values.
- Writing `None` to a column, whole, through a view, `at[...]` or `set()`,
  stores nulls and keeps the column dtype. A view write stored 0, NaN, `True`
  or -9223372036854775808 instead, a whole-column write gave a Null column,
  `set(col=None)` on a view changed nothing, and under `gpu()` writing `None`
  or a list containing `None` to a device-resident column raised.
- A column that holds nulls keeps its dtype and nulls through later writes
  and scatter reductions, which leave a null cell null; these writes turned
  it into Float64 with NaN. A device column released because it holds nulls
  returns to the device once it no longer does.
- Under `gpu()`, assigning one device column to another (`agents.a =
  agents.b`) writes its values instead of storing objects, and a value beyond
  Int64 gives an Int128 column as on CPU instead of failing.
- `ambr.compare_modes()` and `Model.compare_modes()` check automatic
  batching, a vectorised port or a GPU run against the Python loop. They
  build a fresh model for every mode from one model class and parameters, run
  a reference mode (`'oop'`: every agent method in Python, automatic batching
  off) and candidate modes (`'vectorized'`, `'gpu'`, or a dict of `device`,
  `mode` and `auto_batch`) from the same seed, and compare the agent tables
  after setup (step 0) and after every step, pairing agents by id. Integer,
  Boolean, string and other non-float values must be equal, including
  integers above 2**53 and integers of another width or sign; float columns,
  and lists and arrays of floats element by element, accept `atol` and
  `rtol`, and only they report a maximum error. NaN matches NaN and a null
  matches only a null. Object cells compare by value: agents by class and
  id, objects without `__eq__` by their attributes; the reference copies
  them when it reads them, so a later change in place does not alter an
  earlier step. A column stored with another dtype or present in one table
  only, and an agent present in one table only, make the step differ. The
  report gives, for each candidate, the steps that agree and the first
  differing step with example agents. `state=` compares extra values, and
  `check=True` runs the reference under `contract="check"` and attaches its
  violations. `ModeComparisonReport`, `ModeComparison`, `StepDifference` and
  `ColumnDifference` are exported from `ambr`.
- `results.info["auto_batch"]["fallbacks"]` lists each agent method that ran in
  the Python loop: its class, name, source file and first line, a reason
  category (`kind`), a one-sentence reason, the line of the construct that
  kept it out of a batch when there is one (`reason_line`), and how many
  sweeps and agent calls it covered. Recording the reasons does not change
  which sweeps batch. `results.save()` and `RunResults.load()` keep the list.
- On CPU, a bounded keyed random walk called through `activate_agents()` or
  `agents.call()` batches on every step. It used to batch on the first step
  only, because it refused the writes its own batch had queued until something
  read the agent table; it now reads queued writes as each agent would, like
  the integer rules. Results are unchanged.
- Calling an agent method such as `self.agents.step()` on a population that
  has no agents, because none were added (`add_agents(0, agent_class=...)`)
  or all were removed, calls nothing and returns an empty array. It returned
  the `step` column, so the run failed with "'Series' object is not
  callable".

## v0.7.0 - 2026-11-29

- `ambr.gpu.make_keyed_device_rng` returns a counter-based GPU generator.
  Each draw is a SplitMix64 function of seed, step, event, agent ID and
  stream, the rule the SIR infection kernel already uses, so its values do not
  depend on the CUDA device. The four timed GPU benchmark models draw from it
  on their fast path. CuPy's `default_rng` sizes its state by the device's
  multiprocessor count, so the same seed gave different draws on different
  GPU models.
- Keyed GPU draws use separate streams for scalar and bulk calls. When a
  draw uses bound agent keys, the array must contain exactly one key per
  value drawn. Scalar draws require one key, and `choice(..., replace=False)`
  requires one key per candidate. `set_agent_keys(None)` clears the binding.
- Keyed draws made before the first `begin_step` use a separate step.
  Equal sampling priorities retain input order on NumPy and CuPy. Integer
  draws validate the requested dtype and support its full range.
- Keyed draws support `float32` and `float64` as floating dtypes. A
  `float32` result that would round up to 1.0 is clamped to the largest
  `float32` below 1. This applies to `random` and to `uniform` over a
  positive-width interval ending at 1. The generator uses the original
  53-bit conversion and reproduces the recorded benchmark draws.
- Activation replay compares CuPy RNG state arrays by value. CuPy RNG
  snapshot and restore already worked. The sweep RNG check became
  inconclusive because it caught an error from `_replay_values_equal`
  when comparing device arrays.

## v0.6.1 - 2026-11-29

- Column assignment, `agents.set(...)`, writes through `where(...)` views,
  `agents.commit(...)`, `add_agents(...)` attribute arrays and agent-object
  writes accept CuPy arrays. `agents.col = ...` with a Boolean array, `set`,
  view writes, `commit`, `add_agents` and 0-d device scalars previously stored
  the whole array in every row (an Object column) or raised; they now write one
  value per agent. A 0-d NumPy array is written as its scalar on these routes;
  most of them raised before. `agents.commit(c=value)` repeats a scalar
  or 0-d value (Python, NumPy or CuPy) for every row. For an existing column the
  value is cast to the column dtype, as for arrays (`2.5` committed to an Int64
  column stores `2`); for a new column the dtype is inferred from the value.
  `TensorLane.commit` and `write_result` accept device arrays. A 0-d device
  value written with `agents.c = value` or through an agent object gives the
  column dtype that the same NumPy value gives under `cpu()`. Under
  `contract="check"` the race check records the host value of a device scalar
  written through an agent object or `agents.at[ids].set(...)`, as it does for
  the NumPy value under `cpu()`.
- Contract checking treats a read of `model.agents_df`, `Agent.get_data()`, or
  `Agent.get_neighbors(...)` inside an activation as a read of every column,
  so `activation_race` covers these accessors.
- An activation that reads a column committed by an earlier phase of the step
  (for example `agents.flag = ...` before a sweep, then `get_data()`,
  `model.agents_df`, or a column view inside the sweep) no longer receives a
  false `read_after_write` error. Reads of values written by another
  activation of the same sweep are still reported. Consecutive sweeps over
  the whole agent list (for example `self.agents.call("write")` then
  `self.agents.call("read")`) are checked on their own, so the second sweep
  reading what the first wrote is no longer an `activation_race`. Sweeps over
  a subset or view (`agents.at[ids].call(...)`) are still checked against
  each other and against the sweep before them: the model chooses their
  order, for example by shuffling one-agent sweeps, so a read in one of what
  another wrote is still reported.
- Swapped-order replay restores every agent instance attribute, including
  underscore-prefixed ones, so `contract="check"` leaves forward results
  unchanged when a replay sets private agent state. The top-level contents of
  private lists, dicts, sets, and numeric arrays are restored in place.
- Swapped-order replay starts from the agents' step-entry private attributes,
  so a rule that depends on private state does not report a false divergence.
- Swapped-order replay also snapshots the model's underscore-prefixed
  attributes and the state that model and private agent attributes reach,
  and it saves and restores the global `random` and legacy `numpy.random`
  streams. The snapshot covers nested lists, deques, dicts (including a
  `defaultdict`'s `default_factory`), sets, tuples, NumPy arrays (a view is
  restored through the array that owns its memory, with its shape),
  dataclass instances, `SimpleNamespace` objects, Polars frames and series,
  `random.Random` and NumPy generators, functions and classes with their own
  state, and slot attributes. Immutable values such as enum members (with
  immutable values and attributes), dates
  and times, `Decimal`, `Fraction`, and paths need no restore. Any other
  object, for example a `GridEnvironment` or a `Logger`, is kept by
  identity; for a class written in Python its own attributes are restored
  too. A read-only array whose memory a Polars series owns, such as one
  returned by `agents.numpy(...)`, is compared by value and never written by
  a restore. A replay whose state reaches a container it cannot restore
  without running user code (a container or array subclass, a `bytearray`, a
  module), or an object whose internal state the snapshot does not record
  (an object that a plain object's attributes refer to, an instance of a
  class not written in Python, a class with a custom metaclass, an enum
  member with a mutable value or attribute, or a Polars frame with a mutable
  object in an Object column; logging objects and locks excepted), is not
  run, and `divergence_reason` names the attribute. Neither is a replay
  whose agent frame holds a mutable object in an Object column (a public
  agent attribute such as a `deque` or an instance of your own class): the
  frame restore puts back the references, not the objects' contents. A model whose activations change only this state
  gives the same results under `contract="check"` or `"warn"` as under
  `contract="off"`. A replay runs agent code again and does not undo changes
  to module-level variables, class attributes outside the model, logging
  state, or files; for a model with such effects, `check` can change the
  forward run and a witness can be wrong. Private state is part of the
  swapped-order comparison, so a swap that changes only private state is a
  witness.
- Snapshot comparison is exact and type-aware: a value changed from `1` to
  `True`, from `{1}` to `{True}`, or from `0.0` to `-0.0` is a change, and
  an untouched NaN (also in either part of a complex number) or NaT is not,
  so it neither withholds the certificate nor confirms a divergence. The
  certificate checks the live state against the step-entry snapshot in one
  pass and builds a second snapshot only when something differs.
- Monitoring never raises into the model: a written value whose replay key
  cannot be built (for example `np.longdouble`, which crashed a `check` or
  `warn` run) counts as unrecorded, and a failed replay or certificate check
  is reported in the certificate.
- The race check chooses swapped-order replays by coverage. With three or more
  writers to one cell, it reports a swap of the last writer with one earlier
  writer per distinct written value (previously only the first two writers).
  Activations that use the same mix of reduction operators on a cell now get
  a cross-activation replay. The five-replay budget goes first to the
  reported pairs in report order, with one pair per many-writer cell, as
  before; the other coverage pairs use the replays left over. A two-writer
  report is therefore replayed unless the reports before it used all five
  replays, and a reported pair left out by the budget says so in
  `divergence_reason`. Values written with
  `agents.at[ids].set(...)` (scalars or lists, up to 64 agents) and scalar
  reduction operands are recorded, so a lane writer or a reducer whose effect
  differs gets a replay; writers whose values were not recorded are sampled
  across the sweep, and an unconfirmed pair says in `divergence_reason` how
  many of the cell's candidate pairs were replayed. Written values are compared only when
  they are built-in or NumPy scalars, so the monitor never calls a user
  `__hash__` or `__eq__`; other values count as unknown.
- The order-independence certificate is withheld when the step also commits a
  column or replaces the agent frame outside the verified sweep, or changes
  model or private agent state (for example `self.agents.other = ...` or
  `self.total = ...` after `self.agents.step()`), and when that state cannot
  be compared with step entry; `certification_reason` names the attribute.
  An object kept by identity does not withhold it, and `cert.assumptions`
  names each such attribute. It is also withheld for a write through
  `update_agent_data()`, an in-place edit of the agent frame or a
  `Population` write (found by comparing the frame at step entry, sweep entry,
  sweep exit, and step end), a draw from a model random stream before or after
  the sweep, a `record_model()` value, and a changed agent ID binding. A step
  that is only a supported sweep is certified as before.
- `update_agent_data()` inside an activation is attributed to that
  activation, so a same-sweep read of the written cell is an
  `activation_race`.
- `activation_race` violations list their activation IDs in sorted order, and
  the order of reported races does not depend on `PYTHONHASHSEED`.

## v0.6.0 - 2026-11-18

- Automatically batch bounded random-walk updates on committed Float64
  columns with keyed draws on CPU and GPU.
- CPU and GPU runs automatically batch supported integer updates guarded by
  `Agent.draw(...)` while preserving per-agent draw values.
- Swapped-order replay checks model-owned random streams around the sweep.
  A cached shared draw now leaves the witness inconclusive.
- `Agent.draw(event, index=0)` keys a uniform draw by seed, step and agent ID.
  Supported keyed branches can earn a certificate under sequential or shuffled
  activation. Saved certificates retain the draw provenance.
- Contract checking certifies order independence for supported sequential CPU
  sweeps with exact integer rules and preserves the verdict in saved results.
  Agent method broadcasts record their activation effects.
- Ordinary view writes reject repeated target IDs. The monitor checks ID
  multiplicities at step endpoints and attributes view writes to each issuing
  agent when the target IDs are known.
- GPU views preserve selected IDs and read current device values. Host reports
  see completed updates, and retained device arrays can still be written in
  `end()`. GPU batching leaves unrelated pending agent values untouched.
- Replay restores parameters and agent membership. The monitor traces
  expression filters and both simultaneous phases, records shared random
  streams and unattributed OOP writes, and persists activation counts.
- Agents support `scatter_add()` and `scatter_max()` for reductions into
  their own attributes. Activation tracing tracks reduction targets and
  whole-column reads.
- Flush pending writes and synchronize dirty CUDA columns before `end()`.
  The hook can still use the active device and commit further updates.
- Use `model.vectorize().run()` to select vectorized execution on the current
  device from the run call. A single `setup()` / `step()` declaration works
  with `run()`, `vectorize().run()`, and `gpu().run()`.
- `agents.step()` broadcasts the agent method even when `add_agents()` created
  a `step` column. Use `agents.frame["step"]` to read the creation step.
- CPU and GPU runs automatically batch eligible integer additions and subtractions
  in ordinary agent methods. Use the same model with `run()` or `gpu().run()`.
  Results report the number of calls batched. Use `run(auto_batch=False)` to
  compare with the Python loop.
- Models that define only `step_oop()` can use the default run mode on either device.
- Automatic batching supports a single condition on each agent's own state,
  such as `if self.active:` or `if self.age < 65:`. Only selected agents receive writes.
- Tracked agent reads use direct scalar column access. Agent reads and writes
  skip monitor calls when tracking is inactive.
- Tracked agent attributes now read the same state as the column API, including
  values set by bulk writes and reductions.
- Activation replay keeps the forward model metrics and consumes the scheduler's
  random draws before swapping the recorded order. The witness stays inconclusive
  if replay cannot isolate a sweep or match its random inputs.
- Empty GPU reductions preserve earlier updates, and GPU batches see edits to
  the live host frame. Python agent lists and dicts remain mutable after a frame
  read. Replay restores supported CuPy RNG streams, array writeability, and
  agent identities, and compares recorded step values.

## v0.5.2 - 2026-10-07

Patch over 0.5.1. Counter-tape draws change: spec 2 mixes the seed before
the step, so published spec 1 tapes are not comparable. Contract
certificates name the seams they observe. Activation replay restores the
forward step after a swap.

### Fixed

- **Counter tape spec 2**: mix the seed before the step in the Python
  reference and the CUDA SIR kernel. Spec 1 aliased any keys with the same
  ``seed XOR step``. Published spec 1 tapes are not comparable to spec 2.
- **Contract certificates** name the seams they observe, including
  attributed activation reads and writes, the state they assume is outside
  the trace, and that the conditional activation guarantee is not
  established. ``clean`` still means no observed violation.
- **Reduction domains**: declared scatter additions record their dtype.
  IEEE floating-point addition warns (``inexact_reduction``): ``ok`` stays
  true and ``clean`` becomes false, because the trace does not establish
  order independence. Integer scatter stays clean. Integer overflow is not
  checked.
- **Staged activation conflicts** are reported without replaying the step.
  Replaying from a stage exit recursed and compared a mid-step frame with a
  full rerun. The witness stays inconclusive until the step has finished,
  and a completed replay restores monitor mode.
- **Activation replay** reruns from the step-entry random streams and then
  restores the forward post-step streams. A stream without restorable state
  leaves ``divergence_witness`` as ``None``. Cross-activation read/write
  overlap is reported, and the witness is included in contract JSON.
- **Activation replay** restores public attribute bindings and supported
  containers in place from the step-entry snapshot, then puts the forward
  post-step objects back. Aliases keep their identity. A value that cannot
  be restored leaves ``divergence_witness`` as ``None``. Nested containers
  are compared without using an array's truth value. Alias relationships
  use a one-to-one node mapping; when that mapping does not exist, the
  witness stays inconclusive.
- **Activation replay** puts the original stream objects back on their
  bindings before restoring generator state. If that restoration fails, the
  witness stays inconclusive. An exception from the swapped execution is
  recorded with a reason and does not abort the forward step.
- **Activation replay** restores the legacy ``nprandom`` adapter as well as
  its inner generator. Random-stream restoration and supported model-state
  restoration are both attempted on the way out, so a stream that cannot be
  put back does not leave the swapped containers in place.

## v0.5.1 - 2026-08-14

Patch over 0.5.0: make the release wheel test suite pass so PyPI can
publish. **v0.5.0** is tagged but was never uploaded (CPU matrix failed).

### Fixed

- **Deprecation inventory vs wheel install**:
  ``test_inventory_covers_all_warn_deprecated_sites`` scans the installed
  ``ambr`` package when ``src/ambr`` is hidden (release job). The 0.5.0
  tag failed every OS × Python cell on this single assertion.

## v0.5.0 - 2026-08-13

Production-candidate cut of the post-0.4.7 correctness, integrity, and
release-gate series. **Requires a new PyPI version** (0.4.7 already published).

### Fixed

- **MultiObjectiveSMAC seed**: optimizer ``seed`` (or ``fixed_params['seed']``)
  is applied to every trial and to incumbent re-scoring so Pareto values match
  the searched front on stochastic models.
- **Experiment concat**: ``agents`` / ``model`` frames use
  ``diagonal_relaxed`` so param-gated extra columns do not raise ShapeError.
- **Virus example**: live ``agents_df`` is the unique-id population table
  (no per-step history concat).
- **SMAC basic example**: default ``__main__`` is 10 trials × 15 steps;
  ``--full`` restores the long comparison/importance workflow.
- **README / UX**: 0.5.0 upgrade note; ``help(ambr)`` matches the vectorized
  quickstart; ParallelRunner documented as core; GPU quickstart CI no longer
  ``|| true``.
- **Windows GPU quickstart**: print ``DataFrame.to_dicts()`` (ASCII) instead
  of Polars box-drawing ``tail()`` so CP1252 stdout does not raise.
- **SMAC deterministic**: ``SMACOptimizer`` / ``MultiObjectiveSMAC`` set
  ``Scenario(deterministic=True)`` only when ``fixed_params['seed']`` is
  not ``None`` (``{"seed": None}`` stays stochastic).
- **SMAC basic example**: parse ``--help`` first; label incumbent vs history
  min; replay the best config with the same seed.
- **First-run / Windows**: example scripts print ASCII (no emoji; Polars
  ``to_dicts()`` instead of box-drawing ``tail()``). Simple SMAC defaults to
  10x15 with a pinned seed; ``--full`` restores comparison.
- **bayesian_optimization**: ``deterministic`` follows a pinned non-``None``
  model ``seed`` (same rule as ``SMACOptimizer``); SMAC trial seed is applied
  via ``setdefault``. Penalize-path failure records look up the config
  without the injected trial seed.
- **Install wording**: officially tested/supported on Python 3.10–3.13
  (``requires-python`` remains ``>=3.10``; 3.14+ is not a declared target).
- **README extras**: document standalone ``ambr[gpu]`` and ``ambr[viz]``.
  Remaining README / Sphinx DataFrame prints use ``.to_dicts()``.
  Tutorial fences (spatial inspect + experiment summary) included; CI
  scans doc fences for ``print(df)`` without ``.to_dicts()``.
- **Version-line / first-run status**: paper-vs-package and roadmap say
  0.5.0; ``print_status`` / ``recommend`` include native
  ``model.gpu().run()``; gpu_quickstart and API viz heading drop 0.4.x
  pins.

- **MultiObjectiveSMAC strategy**: `strategy` is validated and forwarded to
  each scalar `SMACOptimizer` (`bayesian` / `random` /
  `algorithm_configuration`). `strategy='pareto'` now raises `ValueError`
  (the Pareto set is always assembled after the fact; it is not a search
  facade). `fixed_params` are applied to trials and incumbent re-scoring.
- **SMAC advanced example**: `n_trials` is documented as per-objective;
  default demo is 3×4 evaluations with `fixed_params` (`steps=8`,
  `grid_size=10`) instead of 20×4 implicit 100-step runs.

- **Example notebooks**: regenerated `button_network_simulation.ipynb`,
  `flocking_simulation.ipynb`, and `forest_fire_simulation.ipynb` from the
  working `.py` models (no more `pl.concat` of history into `agents_df`).
  CI executes the notebooks (`example-notebooks` job).
- **bayesian_optimization docs**: the helper uses SMAC's RandomForest, not a
  Gaussian process. README, API docs, and the function docstring now match
  the implementation.
- **SMAC examples**: plotting is optional; a clean `ambr[advanced]` install
  completes search without matplotlib. Document `ambr[advanced,viz]`.
- **Release metadata**: contact email is `anh-duy.pham@uni-wuerzburg.de`
  (no `example.com` placeholder); `CITATION.cff` `date-released` matches
  this 0.5.0 date.

- **SMACOptimizer contract (0.5.x)**: ``strategy='random'`` selects RandomFacade;
  ``fixed_params`` merge into every trial; ``optimize()`` returns
  ``n_evaluations`` and history columns ``cost`` / ``objective`` / ``time`` /
  ``trial``; multi-fidelity Scenario gets ``min_budget``/``max_budget`` from
  fidelity parameter bounds; unsupported options (``log_ei``, GP /
  ``random_forest_with_instances``) raise clear ``ValueError``.
- **SMACOptimizer isolation**: each instance uses a unique temp
  ``output_directory`` (no silent reuse of cwd ``smac3_output/``).
- **Multi-fidelity budgets**: fidelity params are budget-only (not CS samples);
  integer fidelities coerce SH rungs to ``int``; history reports evaluated budget.
- **bayesian_optimization**: fixed floats go to ``fixed_params`` (degenerate
  float HPs no longer crash ConfigSpace/SMAC).
- **NetworkEnvironment identity**: agent-first resolution for
  ``get_neighbors`` / ``get_distance`` / ``get_degree`` / ``get_clustering`` /
  ``add_edge`` / ``remove_edge``; missing ``node_id`` column no longer crashes
  (unplaced agent → empty/0); use ``as_node=True`` for graph-node ids.
- **SMAC on_error='raise'**: re-raise target/objective exceptions after SMAC
  returns (SMAC swallows crashes into CRASHED/inf trials); multi-process via
  pickle side-channel under the run directory.
- **SMACOptimizer ``n_workers>1``**: pickle-safe trial evaluator with a clean
  ``(config, seed)`` signature (no partial-arg SMAC warnings); explicitly
  close Dask client/cluster after ``optimize()`` so workers do not linger.
- **SMAC temp dirs**: create ``amber_smac_*`` only after constructor
  validation; remove after ``optimize()`` / failed construction unless
  ``AMBER_SMAC_KEEP_OUTPUT=1``.
- **Search exhaustion**: ``isinstance`` /
  ``ConfigurationSpaceExhaustedException`` only (plus message markers); no
  broad name-substring matching.
- **on_error='raise' side-channel**: if the exception is not picklable, persist
  a structured type/message/traceback payload and re-raise
  ``RemoteObjectiveError`` (never silent ``best_cost=inf``).
- **Docs / examples**: SMAC calibration scripts match the optimizer return
  shape; environment API uses ``grid_position`` / ``node_id``; ParallelRunner
  docs are spawn-safe (Sphinx fence fixed); OOP README/quickstart use
  ``step_oop`` + ``cpu(mode="oop")``; Sample/Experiment contracts document zip
  sampling and ``info`` as a dict; BaseAgent/BaseModel no longer presented as
  user bases; GPU CI described as hard NOT VERIFIED (not soft-skip).

- **Windows RunResults I/O**: exclusive payload writes use ``O_BINARY`` so LF
  is not expanded to CRLF (SHA-256 checksums stay stable on Windows CI).
- **GPU nightly**: no longer runs on every path-push (would fail red without
  a GPU runner); schedule / ``workflow_dispatch`` still hard-require CUDA.
- **ParallelRunner fail_fast**: terminates the full active-worker registry
  (no orphaned sibling processes / delayed side effects).
- **ParallelRunner worker registry**: register each process in ``active``
  immediately after ``start()``, before parent-side ``child_conn.close()``,
  so a close failure cannot leave a live worker outside cleanup.
- **Checkpoint writes**: random exclusive temp + ``O_NOFOLLOW`` / ``fsync`` /
  ``os.replace`` (no predictable ``*.tmp`` symlink escape).
- **Checkpoint dtypes**: frames stored as Arrow IPC (base64), not lossy
  record JSON.
- **max_in_flight**: never exceeds ``n_workers``; reject non-positive limits.
- **Manifest integrity**: ``sha256`` required (64 hex chars) on every entry.
- **Release wheels**: stamp ``GITHUB_SHA`` into ``_build_info.GIT_REVISION``
  and assert it in the built wheel.
- **Min-deps CI** aligned to declared floors; ``SECURITY.md`` supports 0.5.x.
- **ParallelRunner retry + fail_fast**: retries register in the live process
  registry immediately (not only a dual ``still_active`` list), so fail_fast
  cleanup terminates them.
- **Release wheel install assert**: resolve the built wheel to an absolute path
  before ``pip install`` under a temporary ``cwd`` (relative ``dist/…`` failed).
- **Checkpoint schema v2/v3/v4**: writers emit ``schema_version=4`` with
  ``polars_ipc_b64`` frames + revision-aware workload fingerprint; schemas
  1–3 still load (including historical schema-1 files that already stored
  IPC). IPC encode failures raise ``CheckpointSerializationError`` instead
  of silently storing ``repr(df)``.
- **Checkpoint resume integrity**: schema-4 fingerprints include AMBER
  version/revision, model source digest, and optional
  ``workload_revision`` / ``AMBER_APP_REVISION`` so code edits invalidate
  resume. Schema-3 fingerprints are validated with the original
  model+params algorithm so existing schema-3 files still resume.
  Identity-less schema-1/2 resume is refused by default
  (``allow_unverified_checkpoint=True`` for an explicit unsafe migration;
  ``_load_checkpoint`` remains available for inspection). Per-index params
  must still match. Never-run slots use ``status=cancelled`` (not
  ``error_type == "Cancelled"``) and are omitted from checkpoints so resume
  re-queues them; a user exception class named ``Cancelled`` remains a
  persisted ``failed`` outcome.

### Changed

- **Step-data lifecycle (breaking for silent loss)**: `run_step` now allocates
  the model-data row *before* `step()`, so values recorded via
  `record_model` inside `step()` are retained. Precedence on duplicate keys
  (later wins): `step()` → declarative `model_reporters` → `update()`.
  A failed step discards the partial row and does not append it; `t` is not
  advanced. Contract modes (`off` / `check` / `warn` / `raise`) share this
  behaviour. Docs updated to match (quickstart / tutorial no longer claim
  step recordings are discarded).
- **Optimization metrics are strict by default (breaking)**:
  `objective_function` no longer silently returns `0` for missing, empty,
  non-numeric, or non-finite metrics — it raises `KeyError` / `ValueError`.
  `iterations` must be `>= 1`.
- **SMAC error handling (breaking)**: `bayesian_optimization` and
  `SMACOptimizer` default to `on_error='raise'`. Pass `on_error='penalize'` to
  map evaluation failures to a large finite cost and keep structured failure
  records (`configuration`, `exception_type`, `message`, `traceback`). Broad
  `except Exception: pass` around `smac.optimize()` is removed; only the
  documented configuration-space-exhausted condition is treated as non-fatal.
- **RunResults persistence (breaking layout)**: `results.save` / `RunResults.load`
  now use a versioned `manifest.json` (schema v1) mapping logical keys to
  opaque files under `frames/` and `json/`. User keys never enter filesystem
  paths; checksums are verified on load; incomplete/corrupt saves fail
  clearly. Preferred format is `format="parquet"` with optional
  `allow_fallback=True`. Full contract certificates (violations, not just
  counts) are persisted. Legacy 0.4.x directories still load with a migration
  warning. Manifest commit uses exclusive random temps + `O_NOFOLLOW` /
  `fsync` / `os.replace` (no predictable `manifest.json.tmp` symlink escape).
- **Optional deps / lazy viz (breaking install surface)**: core package no
  longer depends on matplotlib, seaborn, or scikit-optimize. Plot helpers live
  under `ambr[viz]`; SMAC stays under `ambr[advanced]`. `import ambr` does not
  load matplotlib — `plot_grid` / `plot_timeseries` / `HAS_MATPLOTLIB` resolve
  via lazy `__getattr__`. `ambr.viz` no longer calls `matplotlib.use("Agg")`;
  set `MPLBACKEND=Agg` in CI and docs builds instead.
- **Virus example usability**: uses `run_step()` (not bare `step`/`update`),
  `model.rng` only, UI gated behind `__main__`, `--headless` three-step smoke,
  `anywidget` in `ambr[examples]`, and background-thread status reports
  failures instead of always showing "Completed".
- **Real release gates** (`.github/workflows/release.yml`): validate
  `vX.Y.Z == project.version` and prove the version is absent from PyPI;
  build the wheel once and test only that artifact (CPU matrix required;
  GitHub CUDA optional and **not** a publish gate); SHA-pinned Actions;
  least-privilege permissions (`id-token: write` only on publish); protected
  `pypi` environment for maintainer approval; SBOM + provenance attestation.
  GPU hardware evidence is uploaded only when `GPU_RUNNER` is set and the
  optional CUDA job runs. See `docs/release_gates.rst`.
- **GPU nightly**: runs only when `GPU_RUNNER` is set; otherwise the job is
  skipped (not a CUDA pass). Uploads hardware evidence when a runner exists.
- **GPU teardown**: `end_execution` always clears `model._execution` even if
  sync/synchronize fails; simulation exceptions are not masked by teardown
  errors.
- **Run provenance**: `results.info` now records AMBER/Python versions,
  fully-qualified model class, parameters/seed, start/end timestamps and
  status, run UUID, config hash, Polars/NumPy/CuPy/CUDA versions, device and
  execution lane, optional git/app revision (`AMBER_GIT_REVISION` /
  build-info only — never CWD `git rev-parse`).
- **ParallelRunner**: returns ordered `RunOutcome` records
  (`success`/`failed`/`timeout`) with error type/message/traceback; hard
  process terminate on timeout; JSON checkpoints with `trust_checkpoint`;
  `fail_fast`, `retry`, `max_in_flight`, checkpoint/resume.
- **Docs CI + maintenance**: `sphinx-build -W` in CI; fixed malformed RST
  tables; absolute GitHub/RTD URLs in the PyPI README; `SECURITY.md`,
  `CODEOWNERS`, Dependabot, `pip-audit`, issue templates; min/latest
  dependency lanes; Python **3.10–3.13** hard-gated (3.14 not advertised until
  release matrix covers it); dropped EOL **3.9**.

### Notes

- Supported Python: **3.10–3.13** (release wheel test matrix matches).
- **0.5.0 GPU:** local verification on NVIDIA RTX 3090 (Ubuntu x86_64,
  driver 560.35.05, CuPy 14.1.1) at ``ce79082`` —
  ``scripts/run_gpu_claims.py --quick`` 7/7 PASS; GPU pytest 25 passed,
  2 expected skips. **Not** verified by GitHub Actions. Publish does not
  wait on the optional CUDA job.
- Tag ``v0.5.0`` from ``main`` after this workflow/docs change; release
  workflow refuses re-publishing existing PyPI versions.

## v0.4.7 - 2026-08-05

Patch over 0.4.6: remove paper-campaign machine labels from user-facing docs
and rename the GPU verification script.

### Changed

- Renamed ``scripts/run_host_b_gpu_claims.py`` → ``scripts/run_gpu_claims.py``
  (0.4.6 wheels still contain the old path; upgrade to 0.4.7 for the new name).
- Docs / CI comments use generic **NVIDIA + CuPy / CUDA host** wording only
  (no internal Host A/B or provider-specific campaign labels).
- Benchmark helper scripts: neutralize ``vast.ai`` comments; generic CUDA
  rerun tags.

### Notes

- **Do not re-tag 0.4.6** — PyPI artifacts are immutable. Install with
  ``pip install -U 'ambr>=0.4.7'``.

## v0.4.6 - 2026-08-05

Claim honesty, doc/CI smokes, GPU claim verification, activation/viz helpers,
RunResults I/O, calibration docs, and 1.0 freeze prep — without removing
deprecated APIs yet (still scheduled for 1.0).

### Added

- **Doc-fence CI smoke** (`tests/test_doc_fences.py`): syntax-checks fenced
  Python in README and key docs; executes self-contained samples (large-N
  scaled down unless `AMBER_DOC_FENCE_FULL=1`). Intentional fragments are
  allowlisted.
- **GPU claim verification script** (`scripts/run_gpu_claims.py`): re-verify
  `.gpu().run()`, ArrayKernelModel (CuPy), ensemble, and GPU pytest modules on
  NVIDIA + CuPy (default CI has no CUDA).
- **README GPU requirements banner** and pointer to that script.
- **`tests/test_readme_examples.py`**: durable smokes for README OOP +
  vectorized wealth (view API) and `record_model` in `update()`.
- **OOP activation helpers** (`ambr.scheduling`): `activate`,
  `Activation` / Sequential|Random|Simultaneous aliases, `shuffled_ids`, and
  `Model.activate_agents(mode=...)` for tracked agents (not a schedule proof).
- **Viz helpers** (`ambr.viz`): `plot_timeseries`, `plot_grid`; optional
  extra `ambr[viz]` (matplotlib is already a core dependency).
- **GPU nightly / manual workflow** (`.github/workflows/gpu-nightly.yml`):
  soft-skips without CUDA; runs GPU quick claims when `nvidia-smi` works
  (self-hosted GPU runner via `vars.GPU_RUNNER`).
- **RunResults I/O**: `results.save(path)` / `RunResults.load(path)`
  (parquet + info.json); `keys_overview()` helper.
- **Docs**: `docs/reproducibility.rst` (CPU≠GPU bit-identical policy, seeds,
  contract/fast-path limits); RunResults cookbook; Experiment/ParallelRunner
  opt-in parallelism wording.
- **Example**: `examples/smac_batch_sir_smoke.py` (ensemble always; SMAC
  skipped honestly without `ambr[advanced]`).
- **1.0 freeze prep**: `ambr.deprecation_inventory` +
  `tests/test_deprecation_inventory.py`; docs
  `versioning`, `public_api`, `paper_and_package`, `roadmap_1_0`.

### Changed

- Public wealth / GPU samples use the **view API** (`where` / assign /
  `scatter_add`) and honest `GPU_AVAILABLE` branching (no read-only
  `agents.array` mutate; no commented-only `.gpu()` as the primary path).
- Tutorial / API docs: `Sample(n=...)`, `Experiment(model_type=..., sample=...)`,
  experiment results as Polars dict frames; contract wording stresses
  **operational monitor, not schedule proof**.
- Benchmarks README: single source of truth for headline numbers
  (`snapshot_correct_10run_10m` only; `summary_table.md` exploratory).
- **Experiment**: canonical `model_type=` / `sample=`; legacy
  `model_class=` / `parameters=` emit `DeprecationWarning` (remove in 1.0).
- **ParallelRunner** / **GPUEnsembleRunner** docs: single-run `.run()` is never
  parallel; ensemble “× vs loop” wording de-hyped as exploratory.

## v0.4.5 - 2026-07-29

Research-grade package hygiene: honest 10M headline evidence, pair-keyed GPU
SIR counter-tape tests, software citation metadata, and optional `ambr[gpu]`.

### Added

- **Tests:** `tests/test_sir_counter_tape.py` locks the SplitMix64 counter-tape
  reference used by production GPU SIR infection draws (pair-keyed
  `(global_seed, step, EVT_INFECTION, min(i,j), max(i,j))`), documents
  `sir_kernel_step(..., global_seed=...)`, and exercises FLAME NVRTC preload
  configuration without requiring pyflamegpu.
- **Tracked headline evidence:** `benchmarks/results/benchmark_results_snapshot_correct_10run_10m.json`
  and `summary_table_snapshot_correct_10run_10m.md` (README / Sphinx source of truth).
- **`CITATION.cff`** for repository citation metadata.
- Optional **`ambr[gpu]`** extra (CuPy) for the NVIDIA GPU lane.

### Changed

- **GPU SIR scale kernels** (`benchmarks/models/amber_gpu_scale_models.py`) and
  **vectorized SIR wiring** (`amber_models.py`): infection draws use pair-keyed
  SplitMix64 with explicit `global_seed` / step (order-invariant RVs for
  cross-backend attestation).
- **`benchmarks/run_all_frameworks.py`:** FLAME GPU 2 CUDA 13 NVRTC/nvJitLink
  preload via `ctypes` (glibc does not re-read `LD_LIBRARY_PATH` after start);
  Agents.jl subprocess timeout raised for long scale runs.
- **README performance section:** single committed source of truth
  (`benchmark_results_snapshot_correct_10run_10m.json`); Schelling ratio
  labeled setup-inclusive/exploratory; multi-framework cells not imputed.
- **Benchmarks docs:** optional dependency matrix; AMBER-only vs multi-framework
  paths; missing OOM/budget cells are not zeros;
  `summary_table.md` bannered exploratory/historical.
- **Installation / going_faster:** document `ambr[gpu]`; README How to cite
  references `CITATION.cff`; Sphinx index points at 0.4.5; calibration
  throughput wording de-hyped as exploratory.

### Notes

- Paper / AAMAS materials stay **outside** the library tree (e.g.
  `~/Documents/AMBER_AAMAS`); `.gitignore` blocks `paper-fix-work/` and
  `AMBER_AAMAS/` under the package repo.

## v0.4.4 - 2026-07-18

Honest execution lanes, operational contract wording, and opt-in private GPU
fast paths. Builds on the 0.4.3 placement API without overselling “one
unchanged `step` body” or schedule proofs.

### Added

- **Lane hooks:** `step_vectorized()` for vectorized CPU/GPU runs and
  `step_oop()` for CPU Agent-object runs. Legacy `step()` remains the
  fallback when a lane hook is not defined. GPU placement is
  **vectorized-only**; Python Agent objects use `cpu(mode="oop")`.
- **`approve_fast_path(evidence)` / `revoke_fast_path_approval()`:** private
  model-specific GPU loops run only with `contract="off"` **and** an explicit
  per-instance evidence label (caller-supplied provenance; not verified by
  AMBER). Without approval, `gpu().run()` uses the instrumented general path.
- Contract hazard **`uncertified_mutable_borrow`** for `agents.array(...)`
  (in-place mutations after a raw borrow are not fully reconstructible).
- Benchmarks: native lane models, evidence-labeled GPU rows, and a cautionary
  `benchmarks/try_polars_gpu.py` probe (not a product path).

### Changed

- **Contract semantics (docs + runtime posture):** the snapshot-view contract
  is an **operational monitor** at instrumented seams — not a proof that
  arbitrary NumPy/CuPy or private kernels preserve an intended activation
  schedule. `cert.clean` means no monitored error/warning, not completeness.
- GPU teardown tracks **dirty columns** more carefully for host sync.
- Docs / README: remove “same `step` body only” oversell; document lanes,
  `approve_fast_path`, and honest benchmark claims.

### Notes

- Private GPU loops and `ambr.gpu_kernels` remain **non-public** internals.
- Polars Lazy `engine="gpu"` is **not** AMBER’s agent GPU runtime.

## v0.4.3 - 2026-07-17

Native GPU path and Keras-style device placement on one `Model` /
view-API step (superseded wording refined in 0.4.4).

### Added

- **Keras-style placement:** `model.cpu(mode=...)` / `model.gpu(mode=...)`
  set device and optional run mode (default `vectorized`); `run(mode=...)`
  still overrides. Implementation in `ambr.execution`.
- **Device-resident columns** for the native view API under `Model.gpu()`:
  `device_columns`, GPU write path in sequences, `DeviceRNG`, `scatter_add`,
  and `DeviceColumn.mean()` so the same `where` / column write /
  `scatter_add` step runs on CPU or GPU.
- Tests: `tests/test_execution_api.py`; expanded `tests/test_gpu_backend.py`.

### Changed

- **AMBER (GPU) benchmarks** use the same vectorized model classes as
  AMBER (vectorized) via `model.gpu().run()` (no separate kernel models for
  the main harness). Vectorized models use `self.xp` + `agents.array(...)`
  where needed for dual CPU/GPU.
- Fused wealth throughput variant moved to `amber_fused_models.py` (not the
  documented view idiom).
- FLAME GPU 2 Schelling workload + docs note on the GPU chart page.

## v0.4.2 - 2026-07-11

Hygiene, CI quality, and docs release on top of 0.4.1.

### Added

- **GPU ensemble tests** (`tests/test_gpu_ensemble.py`) covering
  `GPUEnsembleRunner` / `BatchedWellMixedSIR` on the NumPy fallback path, plus
  a tiny optional `smac_batch_calibrate` smoke when SMAC is installed.
- Public exports for `GPUEnsembleRunner`, `BatchedWellMixedSIR`,
  `smac_batch_calibrate`.
- CI installs `ambr[perf]` (Numba) on Ubuntu + Python 3.12 so scatter JIT
  paths are exercised in the matrix.
- **Canonical Schelling example** `examples/schelling_vectorized.py` and
  guide `docs/environments_schelling.rst`.
- **Deprecations guide** `docs/deprecations.rst` (canonical vs legacy → 1.0).
- **Ruff + mypy CI job**; gradual mypy module set in `pyproject.toml`.
- **pre-commit** hooks: nbstripout + ruff (``pre-commit install``).

### Changed

- **Git history rewrite** (purge paper drafts, notebook bloat, build artifacts
  from history; re-clone or ``git reset --hard origin/dev``).
- **Branch protection** on ``main`` / ``dev``: require ``Ruff + mypy`` and
  Ubuntu 3.12 tests; no force-push.
- Docs / README: public arXiv **citation** for the paper; do **not** co-locate
  manuscript drafts (``.gitignore`` excludes ``paper/`` and build artifacts).
- Ruff-clean `src/ambr` (unused imports / small fixes); SIR batch status
  constant renamed `INFECTED`.
- **Repo hygiene:** clear outputs from example notebooks (~26 MB → ~50 KB);
  drop unused root ``architecture_diagram.png``; tighten ``.gitignore`` /
  ``MANIFEST.in``; point ``requirements*.txt`` at ``pyproject.toml`` extras;
  drop tracked ``benchmarks/results/*.json`` (regenerate locally; charts/md stay).

## v0.4.1 - 2026-07-11

Polish release on top of 0.4.0: clearer AgentPy-shaped UX, progressive speed
lanes (including Mac-friendly Numba), contract/write-path hardening, SMAC
install reliability, and Schelling/grid helpers.

### Added

- **UX / AgentPy lane:** `RunResults` (dict + `results.agents` attr access),
  `agents.random()`, quieter default (`show_progress=False`), and
  `docs/from_agentpy.rst` (side-by-side migration + product judgement).
- **Easier speed lanes:** `am.print_status()` / `am.recommend(n)`,
  `ArrayKernelModel` (single-run GPU/CPU arrays), `agents.update_where(...)`,
  and `docs/going_faster.rst` + `examples/gpu_quickstart.py`.
- **Numba CPU path:** optional `ambr[perf]` (`numba`); JIT `scatter_add` and
  subset column writes when installed (strong default for Mac / no-CUDA).
  Status/recommend report Numba; `am.numba_jit` re-exports the decorator.
- **Shared write helpers:** `ambr._id_index` (id→row cache) and
  `performance.apply_scatter_add` / `apply_scatter_write` (one path for the
  view API and OOP flush).
- **Grid occupancy helpers** on `GridEnvironment` for Schelling-style models:
  `get_random_empty_cell`, `get_agent_at_pos`, `add_agent` / `add_agent_from_id`,
  `remove_agent_from_pos`, `get_empty_cells_in_radius`, and `get_neighbors(..., radius=)`
  (Moore neighbourhood alias). Restores `examples/smac_calibration_advanced.py`.
- **MultiObjectiveSMAC CI smoke** (`tests/test_multiobjective_smac.py`, skipped
  without the `advanced` / smac extra).
- **SMAC install constraint:** `ambr[advanced]` pins `scikit-learn>=1.6.1,<1.9`
  so SMAC 2.4 can import (`sklearn.tree._tree.DTYPE` removed in sklearn 1.9;
  automl/SMAC3#1314). Clearer error if SMAC import fails.

### Changed

- **Contract monitor extraction.** Runtime snapshot-view bookkeeping moved from
  `Model` into `ambr.contract.ContractMonitor`. `Model` keeps a thin public
  surface (`contract_certificates`, `_contract_mode`) for callers and tests.
- **Unified write/contract seam.** Whole-column view writes
  (`agents.col = ...`) and tensor-lane commits report through
  `Model._set_frame(..., written_columns=...)`, so same-step double commits on
  the view path are visible to `contract="check"|"warn"|"raise"`. `scatter_add`
  still does not count as an ordinary multi-write (sanctioned reducer).
- **Cross-path detection.** Same-step writes that mix the buffered (OOP) path
  and the lane/view path on one column raise `cross_path_write`.
- **Atomic `agents.set`.** Multi-column `set(...)` / deprecated `update_data`
  apply in one frame update with one contract commit per column.
- **Safer class defaults.** `Model.model_reporters` / `agent_reporters` /
  `params` default to `None` (no shared mutable `{}` / `[]` on the base class).
- `update_agent_data` / `batch_update_agents` route through the buffered and
  view write seams (contract-observed) instead of raw `Population` mutators.
- `Environment.df` routes through a real `Model._set_frame` when available;
  deprecated `Agent.record` / `update_data` go through `__setattr__` so the
  instance cache and write queue stay aligned.
- Public package exports for `ContractMonitor`, `TensorLane`, `borrow_numeric`,
  `commit_columns`, GPU helpers, `RunResults`, `ArrayKernelModel`, and lane
  helpers (`status`, `print_status`, `recommend`).
- **Canonical-verb docs.** Quickstart / sequences API / README document the
  small select → write → scatter_add → borrow/commit surface; extra batch
  aliases are not the performance path. Examples prefer `agents.at[...].set`
  over deprecated `update_agent_data`.
- **Write-path performance.** Filtered `view.col = …` uses id→row scatter into
  column arrays when ids are unique; OOP flush uses the same position map;
  contiguous `0..N-1` id layout is cached per id-version. `MultiObjectiveSMAC`
  rebuilt on per-objective `SMACOptimizer` (no broken Abstract MO path).

### Deprecated

- `Model.update_agent_data` → `agent.<col> = value` or `agents.at[id].set(...)`
- `Model.batch_update_agents` → `agents.at[ids].set(...)`
- `Population.set_agent_value` / `batch_update` / `batch_update_by_ids` →
  view `set` / column assign (still functional until 1.0)
- Assigning `Population.data = ...` → view write path (setter warns; internal
  `replace_frame` is the quiet Model seam)

## v0.4.0 - 2026-06-27

The 0.4 release settles the public API on one canonical verb per task (legacy
spellings still work, emitting a `DeprecationWarning` and scheduled for removal
in 1.0; set `AMBER_SUPPRESS_DEPRECATIONS=1` to silence them in benchmark /
reproducibility runs), and adds the snapshot-view contract checker, a resident
tensor lane, a CuPy GPU backend, and SMAC 2.x-compatible optimization.

### Added

- **Snapshot-view contract.** `model.run(contract="check"|"warn"|"raise")` records
  a per-step `ContractCertificate` certifying that columnar fast-path updates
  preserve the intended update schedule (e.g. catching a same-step
  read-after-write). Inspect `results["contract"]`; mode `off` (default) adds
  zero overhead. (`ambr.contract`)
- **Tensor lane.** Zero-copy `agents.borrow(col)` / `agents.commit(**cols)` over
  the Polars frame for NumPy/array kernels, routed through the contract so
  borrow/commit stay observable. (`ambr.tensor_lane`)
- **GPU backend.** `ambr.gpu` array-module abstraction (`get_array_module`,
  `to_device`, `to_host`) with a NumPy fallback when CuPy is unavailable, plus
  `ambr.gpu_ensemble` (`GPUEnsembleRunner`, `BatchedWellMixedSIR`,
  `smac_batch_calibrate`) that batches a `(B simulations × N agents)` ensemble
  into one device pass for derivative-free calibration at scale.
- **Declarative reporting.** Class-level `model_reporters` / `agent_reporters`
  evaluated by the runner, plus `record_initial = True` to capture a `t=0` row.
- **Typed parameters.** Class-level `params = {"n": (int, 200)}` schema pre-coerces
  `self.p.n` at init; `AttrDict.get_int` / `get_float` / `get_bool`.
- **Collection & state façades** on `AgentList`: `by_id`, `numpy`, `set`,
  `borrow`, `commit`, `frame`; `add_agents(n, agent_class=...)` tracks the Python
  agent objects so OOP-style code can iterate `model.agents` / `agents.by_id(i)`.
- Cross-framework calibration and scaling benchmarks (Agents.jl, mesa-frames,
  FLAME GPU) and a tensor-lane flocking example.

### Changed

- **One canonical RNG.** `self.rng` (a NumPy `Generator`) is canonical and
  `self.random` is the stdlib one; both are seeded from `seed`. Seeded runs no
  longer leak into the process-global `np.random`.
- **Encapsulated write boundary.** All frame writes route through an internal
  `Model._set_frame`; `model.agents.frame` reads the current frame.
- `update()` is now a pure hook — overriding it no longer requires
  `super().update()`. Step advance and per-step data finalize moved into the
  runner.
- `SpaceEnvironment.get_neighbors` is vectorized (NumPy brute force with a scipy
  KD-tree fast path for large populations); `wrap=` collapses to `torus=`.
- Examples migrated to the canonical `rng`; benchmark models updated.

### Fixed

- `optimization`: explicit `rng` threading through `ParameterSpace.sample` and
  `random_search` (no global-`np.random` seed mutation), and SMAC 2.x
  compatibility for `SMACOptimizer` / `bayesian_optimization`.
- `NetworkEnvironment.__init__` no longer drops the `node_id` column when it adds
  `network_distance`.
- `SpaceEnvironment.move_agent` no longer raises a dtype error against
  object-typed position columns.

### Deprecated

- Legacy verbs kept working until 1.0, each emitting a `DeprecationWarning`
  pointing at the canonical form: `self.nprandom` → `self.rng`; `model.record` →
  `record_model` / `model_reporters`; `agents.select` → `agents.where`;
  `agents.record` / `agents.update_data` → `agents.set` / `agent.<col> = v`;
  `agents.agents` / `agents.agent_ids` → iterate `model.agents` / `agents.by_id`;
  `GridEnvironment(wrap=)` / `.wrap` → `torus=`.

## v0.3.13 - 2026-06-04

### Changed

- Ignore root-level LaTeX paper build outputs so local manuscript compilation
  does not dirty package release branches.
- Keep project metadata, runtime fallback version, documentation version, and
  changelogs aligned for the package release.

## v0.3.12 - 2026-06-04

### Changed

- Tighten the source distribution surface so local-only directories such as
  tests, benchmark fixtures, documentation builds, GitHub metadata, assistant
  metadata, and paper drafts stay out of package archives.
- Add release-workflow package-surface validation for the wheel and source
  distribution before creating the GitHub release.
- Keep project metadata, runtime fallback version, documentation version, and
  changelogs aligned for the package release.

## v0.3.11 - 2026-06-04

### Changed

- Cut a clean package release from an up-to-date `dev` branch into `main`.
- Keep release metadata, runtime fallback version, documentation version, and
  changelogs aligned for the wheel and source distribution.
- Explicitly ignore local assistant metadata along with paper drafts and paper
  archives so package releases stay focused on the AMBER library.

## v0.3.10 - 2026-06-04

### Changed

- Cut a main-anchored package release after synchronizing `dev`, `main`, and
  their remotes.
- Keep package metadata, runtime fallback version, documentation version, and
  release notes aligned for the distribution artifacts.
- Preserve local paper drafts and generated paper archives as ignored,
  non-package artifacts.

## v0.3.9 - 2026-06-04

### Changed

- Add a root split-SIR benchmark runner with deterministic shared inputs,
  explicit sync/async schedules, Agents.jl fixtures, checked result artifacts,
  and declared async SimPy budget skips.
- Add a root dynamic-graph coordination benchmark runner and checked result
  artifacts across AMBER, NumPy, Polars, a Python object loop, Mesa, AgentPy,
  and Agents.jl.
- Clarify public benchmark wording so the schedule-mixed headline SIR row is
  not presented as an equivalent-trajectory AMBER-over-Julia claim.

## v0.3.8 - 2026-06-04

### Changed

- Upgrade the all-framework benchmark runner to default to 10 full-run samples,
  preserve raw Agents.jl subprocess samples, and write raw sample counts, IQRs,
  and bootstrap median intervals into `benchmark_results_all.json`.
- Regenerate the all-framework headline benchmark artifacts so all 63
  framework/model/size rows carry 10 raw timing samples, including Agents.jl.

## v0.3.7 - 2026-06-04

### Fixed

- Move GitHub Actions workflows to current Node-24-ready action versions for
  release, checkout, setup-python, upload-artifact, and Codecov steps.
- Correct the Codecov upload input from `file` to `files`.

## v0.3.6 - 2026-06-04

### Changed

- Add a tag-driven GitHub release workflow that builds and validates wheel and
  source distributions before attaching them to the release.
- Extend CI coverage to the `dev` branch and Python 3.9, matching the declared
  package support floor.
- Add package metadata consistency checks so runtime, project, and documentation
  versions do not drift across releases.
- Tighten release-package hygiene around generated paper outputs and source
  distribution contents.

## v0.3.5 - 2026-06-04

### Changed

- Cut a package-only release with synchronized project metadata, runtime
  version, and Sphinx documentation version.
- Keep local paper drafts and generated paper archives outside the tracked
  package release surface.

## v0.3.4 - 2026-06-03

### Fixed

- Synchronize Sphinx documentation metadata with the package release version.
- Keep runtime, project metadata, and generated documentation versions aligned
  for patch releases.

## v0.3.3 - 2026-06-03

### Changed

- Move package metadata to `pyproject.toml` so AMBER builds through the
  standard PEP 517/518 Python packaging flow.
- Keep `setup.py` as a compatibility shim for older editable-install tooling.
- Add package URLs and keyword metadata for cleaner wheel and source
  distributions.

### Fixed

- Remove tracked coverage artifacts from the repository.
- Tighten source-distribution hygiene so local paper drafts, caches, and
  coverage files stay out of release artifacts.
- Correct the `Makefile` coverage target to use the `src/ambr` package path.

## v0.3.2 - 2026-06-03

### Fixed

- Execute exactly the requested number of model steps. `Model.run()` and
  `Model.run_step()` now run setup once before the first step instead of
  consuming the first update as a setup-only tick.
- Align benchmark helpers so wealth transfer, random walk, and SIR runs pass
  structural correctness checks before timing.
- Route Agents.jl benchmark parameters through the master runner instead of
  relying on hardcoded step counts.

### Changed

- Regenerate all-framework benchmark results with seeded timing, slowest-sample
  trimming, and documented SIR update-ordering caveats.
- Preserve raw per-run timing samples in the benchmark JSON for Python-hosted
  frameworks; Agents.jl rows are marked as aggregate-only subprocess timings.
- Update README benchmark tables and installation docs for the current Python
  support floor.
- Stop tracking draft paper files in the package repository.
