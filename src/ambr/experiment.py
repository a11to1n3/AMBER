import operator
from typing import Type, Dict, Any, List, Optional
import numpy as np
import polars as pl
from .base import declared_default
from .model import Model
from ._deprecation import warn_deprecated


def iteration_seeds(seed: int, iterations: int) -> List[int]:
    """Return the model seeds of the repeated runs of one parameter combination.

    ``iteration_seeds(seed, k)[i]`` is the seed that iteration ``i`` of
    ``Experiment(..., iterations=k)`` runs with when the combination holds
    ``seed``:

    * iteration 0 runs with ``seed`` itself;
    * iteration ``i >= 1`` runs with the first 32-bit word of
      ``numpy.random.SeedSequence(seed, spawn_key=(i,))``, which is the child
      ``numpy.random.SeedSequence(seed).spawn(i + 1)[i]``.

    The seeds of one list are distinct: if a word equals an earlier seed of
    the list, the next word of the same child takes its place. The list for
    ``k`` iterations is the start of the list for ``k + 1``. Every derived
    seed is below ``2**32``, so it seeds any generator that takes an integer.

    :func:`~ambr.grid_search`, :func:`~ambr.random_search` and
    :func:`~ambr.bayesian_optimization` use the same seeds for their
    ``iterations``. To run the same replicates in processes, pass the list to
    :meth:`ParallelRunner.run_with_seeds
    <ambr.performance.ParallelRunner.run_with_seeds>`.

    Args:
        seed: Non-negative integer seed of the parameter combination.
        iterations: Number of runs of the combination.

    Returns:
        One seed per iteration, as Python integers.

    Raises:
        TypeError: If ``seed`` or ``iterations`` is not an integer.
        ValueError: If ``seed`` or ``iterations`` is negative.

    Example::

        >>> iteration_seeds(7, 3)
        [7, 3618983171, 3831650445]
    """
    try:
        base = operator.index(seed)
    except TypeError:
        raise TypeError(
            "iteration seeds are derived from an integer seed, got "
            f"{type(seed).__name__}: {seed!r}"
        ) from None
    if base < 0:
        raise ValueError(f"seed must be non-negative, got {seed!r}")
    count = operator.index(iterations)
    if count < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations!r}")
    if count == 0:
        return []

    seeds = [base]
    used = {base}
    for i in range(1, count):
        child = np.random.SeedSequence(base, spawn_key=(i,))
        n_words = 1
        candidate = int(child.generate_state(n_words)[-1])
        while candidate in used:
            n_words += 1
            candidate = int(child.generate_state(n_words)[-1])
        seeds.append(candidate)
        used.add(candidate)
    return seeds


def _seed_literal(seed: int, wide: bool) -> pl.Expr:
    """A literal that holds a seed exactly.

    Int64, or Int128 when ``wide`` says that a seed of the combination is
    beyond the Int64 range, so the runs of a combination share one type.
    """
    if not wide:
        return pl.lit(seed, dtype=pl.Int64)
    return pl.lit(pl.Series([seed], dtype=pl.Int128)).first()

class IntRange:
    """Range of integer values for parameter sampling.

    Semantics follow Python's ``range()``: ``start`` is inclusive,
    ``end`` is exclusive (i.e. ``IntRange(1, 10)`` yields values
    ``1..9``).
    """

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end

    def __contains__(self, value: int) -> bool:
        return self.start <= value < self.end

    def __iter__(self):
        return iter(range(self.start, self.end))

    def __len__(self) -> int:
        return self.end - self.start

    def __repr__(self) -> str:
        return f"IntRange({self.start}, {self.end})"

class Sample:
    """Container for parameter combinations.

    **Not a Cartesian product and not independent random sampling.**
    For each index ``i`` in ``0 .. n-1``:

    * scalar values are copied into every combination;
    * list values are taken as ``list[i % len(list)]`` (lists stay
      **index-aligned / zipped**, not crossed);
    * :class:`IntRange` values are spread deterministically across
      ``[start, end)`` (midpoint when ``n == 1``).

    For a full grid use :func:`~ambr.grid_search`; for independent random
    draws use :func:`~ambr.random_search`.

    A ``seed`` entry is the model seed of each combination. With
    ``Experiment(..., iterations=k)`` and ``k > 1`` it is the seed of
    iteration 0, and the other iterations run with seeds derived from it
    (:func:`iteration_seeds`).
    """

    def __init__(self, parameters: Dict[str, Any], n: int):
        """Initialize a new parameter sample.

        Args:
            parameters: Dictionary of parameters and their ranges
            n: Number of samples to generate
        """
        self.parameters = parameters
        self.n = n
        self.combinations = self._generate_combinations()

    def _generate_combinations(self) -> List[Dict[str, Any]]:
        """Generate parameter combinations (zip/cycle semantics; see class doc)."""
        if self.n == 0:
            return []

        combinations = []
        ranges = []
        lists = []
        fixed = {}

        # Separate different parameter types
        for key, value in self.parameters.items():
            if isinstance(value, IntRange):
                ranges.append((key, value))
            elif isinstance(value, list):
                lists.append((key, value))
            else:
                fixed[key] = value

        # Generate n combinations
        for i in range(self.n):
            combo = fixed.copy()

            # Handle IntRange parameters (end is exclusive)
            for key, range_obj in ranges:
                n_values = range_obj.end - range_obj.start  # e.g. 10..20 → 10 values
                if self.n == 1:
                    # If only one sample, use middle value
                    value = (range_obj.start + range_obj.end - 1) // 2
                else:
                    # Distribute evenly across [start, end-1]
                    step = (n_values - 1) / (self.n - 1)
                    value = int(range_obj.start + round(i * step))
                combo[key] = value

            # Handle list parameters (cycle through values)
            for key, value_list in lists:
                combo[key] = value_list[i % len(value_list)]

            combinations.append(combo)

        return combinations

class Experiment:
    """Run many parameter combinations of one model class.

    Usage::

        Experiment(model_type=MyModel, sample=Sample({...}, n=10), iterations=1)

    ``model_class=`` and ``parameters=`` are older names of the two arguments::

        Experiment(model_class=MyModel, parameters=sample, iterations=1)

    Returns a dict with ``parameters`` / ``agents`` / ``model`` as Polars
    frames and ``info`` as a **Python dict** (not a frame) — **not** a
    pandas object and **not** automatic multi-process parallelism. For CPU
    process pools use :class:`~ambr.performance.ParallelRunner`; for many
    short GPU replicates use :class:`~ambr.gpu_ensemble.GPUEnsembleRunner`.

    **Repeated runs.** ``iterations=k`` runs every parameter combination
    ``k`` times, and the ``model`` and ``agents`` frames number the runs in
    the ``iteration`` column. When the combination holds a ``seed``, or
    gives none and the model class declares a default ``seed`` in
    ``params``, the ``k`` runs differ from each other and are the same every
    time the experiment runs:

    * iteration 0 runs with the given seed, so it equals a single run of the
      model with that seed;
    * iteration ``i >= 1`` runs with a seed derived from the given seed and
      ``i`` (:func:`iteration_seeds`). The model reads it as ``self.p.seed``.

    The ``run_seed`` column of the ``model`` and ``agents`` frames holds the
    seed each run used, and ``info['run_seeds']`` lists the seeds of each
    combination in iteration order. The ``seed`` column of all three frames
    holds the given seed. A single model run with a ``run_seed`` as its
    ``seed`` repeats that run.

    A combination without a ``seed`` of a class that declares none, or with
    ``seed=None``, runs every iteration from fresh entropy: the runs differ, and no run can be
    repeated. With ``iterations=1`` the run uses the given seed, and the
    frames have no ``iteration`` or ``run_seed`` column.
    """

    def __init__(
        self,
        model_type: Optional[Type[Model]] = None,
        sample: Optional[Sample] = None,
        iterations: int = 1,
        record: bool = True,
        *,
        model_class: Optional[Type[Model]] = None,
        parameters: Optional[Sample] = None,
    ):
        """Initialize a new experiment.

        Args:
            model_type: Class of model to run (canonical).
            sample: :class:`Sample` of parameter combinations (canonical).
            iterations: Number of runs per parameter combination. Runs
                after the first use seeds derived from the combination's
                ``seed`` (see the class description).
            record: Reserved for future use (results always include frames).
            model_class: Deprecated alias for ``model_type``.
            parameters: Deprecated alias for ``sample``.
        """
        if model_class is not None:
            warn_deprecated(
                "Experiment(model_class=...)",
                "Experiment(model_type=...)",
            )
            if model_type is None:
                model_type = model_class
        if parameters is not None:
            warn_deprecated(
                "Experiment(parameters=...)",
                "Experiment(sample=...)",
            )
            if sample is None:
                sample = parameters
        if model_type is None:
            raise TypeError("Experiment requires model_type= (model class)")
        if sample is None:
            raise TypeError("Experiment requires sample= (a Sample instance)")
        if not isinstance(sample, Sample):
            raise TypeError(
                f"sample must be a Sample instance, got {type(sample).__name__}"
            )
        self.model_type = model_type
        self.sample = sample
        self.iterations = iterations
        self.record = record

    def _run_seeds(self, params: Dict[str, Any]) -> Optional[List[int]]:
        """Seeds of the iterations of one combination, or None if none are derived.

        The seed of iteration 0 is the combination's seed or, when it gives
        none, the default seed that the model class declares in ``params``.
        """
        if 'seed' in params:
            seed = params['seed']
        else:
            seed = declared_default(self.model_type, 'seed')
        if self.iterations <= 1 or seed is None:
            return None
        return iteration_seeds(seed, self.iterations)

    def run(self) -> Dict[str, Any]:
        """Run the experiment.

        Returns:
            Dictionary with ``info``, ``parameters``, ``agents``, ``model``
            (Polars DataFrames for the table keys). With ``iterations > 1``
            the ``agents`` and ``model`` frames have an ``iteration`` column
            and, for combinations that hold a ``seed``, a ``run_seed``
            column; ``info`` then has ``run_seeds``.
        """
        all_results = []
        all_agents_data = []
        all_model_data = []
        all_run_seeds = []

        # Run simulations for each parameter combination
        for params in self.sample.combinations:
            run_seeds = self._run_seeds(params)
            all_run_seeds.append(run_seeds)
            wide_seeds = run_seeds is not None and max(run_seeds) >= 2**63
            for i in range(self.iterations):
                # Add iteration number to parameters
                run_params = params.copy()
                if self.iterations > 1:
                    run_params['iteration'] = i
                    # Iteration 0 keeps the given seed object.
                    if run_seeds is not None and i > 0:
                        run_params['seed'] = run_seeds[i]

                # Disable progress reporting for experiments
                run_params['show_progress'] = False

                # Run simulation
                model = self.model_type(run_params)
                results = model.run()
                all_results.append(results)

                # Columns that say which run a row belongs to: the given
                # parameters (``seed`` is the given seed), then the number
                # of the run and the seed it used.
                param_labels = [pl.lit(params[k]).alias(k) for k in params.keys()]
                run_labels = []
                if self.iterations > 1:
                    run_labels.append(pl.lit(i).alias('iteration'))
                    if run_seeds is not None:
                        run_labels.append(
                            _seed_literal(run_seeds[i], wide_seeds).alias('run_seed')
                        )

                # Add parameter information to agent data
                if len(results['agents']) > 0:
                    all_agents_data.append(
                        results['agents']
                        .with_columns(param_labels)
                        .with_columns(run_labels)
                    )

                # Add parameter information to model data
                all_model_data.append(
                    results['model']
                    .with_columns(param_labels)
                    .with_columns(run_labels)
                )

        info = {
            'model_type': self.model_type.__name__,
            'sample_size': len(self.sample.combinations),
            'iterations': self.iterations
        }
        # Python lists, not a column of ``parameters``: that frame stays flat
        # (it can be written to CSV) and seeds of any size fit.
        if any(seeds is not None for seeds in all_run_seeds):
            info['run_seeds'] = all_run_seeds

        # Combine results
        combined = {
            'info': info,
            'parameters': pl.DataFrame(self.sample.combinations),
            'agents': (
                pl.concat(all_agents_data, how="diagonal_relaxed")
                if all_agents_data
                else pl.DataFrame()
            ),
            'model': (
                pl.concat(all_model_data, how="diagonal_relaxed")
                if all_model_data
                else pl.DataFrame()
            ),
        }

        return combined
