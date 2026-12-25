"""
AMBER: Agent-Based Modeling Environment and Research Framework

A comprehensive Python framework for building, running, and analyzing agent-based models.
AMBER provides tools for creating complex simulations with agents, environments, and
sophisticated experimental workflows.

Key features:
- Flexible agent and model architecture
- Built-in environments (grid, space, network)
- Experiment management and parameter sweeping
- Optimization tools for model calibration
- High-performance data handling with Polars

Example:
    >>> import ambr as am
    >>>
    >>> class WealthModel(am.Model):
    ...     def setup(self):
    ...         n = int(self.p.get("n", 50))
    ...         self.add_agents(n, wealth=1)
    ...     def step_vectorized(self):
    ...         donors = self.agents.where(self.agents.wealth > 0)
    ...         donors.wealth -= 1
    ...         self.agents.at[
    ...             self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
    ...         ].scatter_add(wealth=1)
    ...     def update(self):
    ...         self.record_model("total", int(self.agents.wealth.sum()))
    >>>
    >>> results = WealthModel(
    ...     {"n": 50, "steps": 20, "seed": 1, "show_progress": False}
    ... ).cpu(mode="vectorized").run()
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _metadata_version

from .agent import Agent
from .model import Model
from .execution import EXECUTION_DEVICES, EXECUTION_MODES, ExecutionConfig
from .population import Population, BatchUpdateContext
from .contract import (
    ContractCertificate,
    ContractViolation,
    ContractViolationError,
    ContractMonitor,
    CONTRACT_MODES,
)
from .base import BaseModel, BaseAgent
from .sequences import AgentList
from .environments import GridEnvironment, SpaceEnvironment, NetworkEnvironment
from .network import Network
from .experiment import Experiment, Sample, IntRange, iteration_seeds
from .optimization import (
    ParameterSpace,
    objective_function,
    grid_search,
    random_search,
    bayesian_optimization,
    SMACOptimizer,
    MultiObjectiveSMAC,
    SMACParameterSpace
)
from .performance import (
    SpatialIndex,
    ParallelRunner,
    RunOutcome,
    vectorized_move,
    vectorized_wealth_transfer,
    vectorized_random_velocities,
    check_performance_deps,
    HAS_SCIPY,
    HAS_NUMBA,
    jit as numba_jit,
)
from .tensor_lane import TensorLane, borrow_numeric, commit_columns
from .gpu import GPU_AVAILABLE, get_array_module, to_device, to_host, require_gpu, synchronize, scatter_add
from .gpu_ensemble import (
    GPUEnsembleRunner,
    BatchedWellMixedSIR,
    BatchedNetworkSIR,
    BatchedSpatialSEIR,
    BatchedWealth,
    BatchedOpinion,
    BatchedSchelling,
    SBICalibrationResult,
    batch_simulate,
    sbi_batch_calibrate,
    smac_batch_calibrate,
)
from .results import RunResults
from .memory import Memory
from .compare import (
    ColumnDifference,
    ModeComparison,
    ModeComparisonReport,
    StepDifference,
    compare_modes,
)
from .lanes import ArrayKernelModel, status, print_status, recommend
from .scheduling import (
    ACTIVATION_MODES,
    Activation,
    RandomActivation,
    SequentialActivation,
    SimultaneousActivation,
    activate,
    normalize_activation,
    shuffled_ids,
)

# Viz helpers are lazy — see ``__getattr__`` — so ``import ambr`` does not
# pull matplotlib / force a backend.

try:
    __version__ = _metadata_version('ambr')
except _PackageNotFoundError:
    __version__ = '0.13.0'

_VIZ_EXPORTS = frozenset({"plot_grid", "plot_timeseries", "HAS_MATPLOTLIB"})
_VIEWER_EXPORTS = frozenset({"animate", "Recording"})


def __getattr__(name: str):
    """Lazily resolve optional visualization helpers.

    ``plot_grid``, ``plot_timeseries``, and ``HAS_MATPLOTLIB`` load
    :mod:`ambr.viz` (and matplotlib) on first access only. Install with
    ``pip install 'ambr[viz]'``. ``animate`` and ``Recording`` load
    :mod:`ambr.viewer`, the three.js player, which needs no extra packages.
    """
    if name in _VIZ_EXPORTS:
        from . import viz

        return getattr(viz, name)
    if name in _VIEWER_EXPORTS:
        from . import viewer

        return getattr(viewer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_VIZ_EXPORTS) | set(_VIEWER_EXPORTS))


__author__ = 'a11to1n3'
__email__ = 'anh-duy.pham@uni-osnabrueck.de'
__url__ = 'https://github.com/a11to1n3/AMBER'

__all__ = [
    'Agent',
    'Model',
    'EXECUTION_DEVICES',
    'EXECUTION_MODES',
    'ExecutionConfig',
    'Population',
    'BatchUpdateContext',
    'ContractCertificate',
    'ContractViolation',
    'ContractViolationError',
    'ContractMonitor',
    'CONTRACT_MODES',
    # Step-by-step comparison of execution modes
    'compare_modes',
    'ModeComparisonReport',
    'ModeComparison',
    'StepDifference',
    'ColumnDifference',
    'BaseModel',
    'BaseAgent',
    'AgentList',
    'Memory',
    'GridEnvironment',
    'SpaceEnvironment',
    'NetworkEnvironment',
    'Network',
    'Experiment',
    'Sample',
    'IntRange',
    'iteration_seeds',
    'ParameterSpace',
    'objective_function',
    'grid_search',
    'random_search',
    'bayesian_optimization',
    'SMACOptimizer',
    'MultiObjectiveSMAC',
    'SMACParameterSpace',
    # Performance utilities
    'SpatialIndex',
    'ParallelRunner',
    'RunOutcome',
    'vectorized_move',
    'vectorized_wealth_transfer',
    'vectorized_random_velocities',
    'check_performance_deps',
    'HAS_SCIPY',
    'HAS_NUMBA',
    'numba_jit',
    # Tensor lane / GPU (0.4)
    'TensorLane',
    'borrow_numeric',
    'commit_columns',
    'GPU_AVAILABLE',
    'get_array_module',
    'to_device',
    'to_host',
    'require_gpu',
    'synchronize',
    'scatter_add',
    'GPUEnsembleRunner',
    'BatchedWellMixedSIR',
    'BatchedNetworkSIR',
    'BatchedSpatialSEIR',
    'BatchedWealth',
    'BatchedOpinion',
    'BatchedSchelling',
    'SBICalibrationResult',
    'batch_simulate',
    'sbi_batch_calibrate',
    'smac_batch_calibrate',
    'RunResults',
    # Progressive speed lanes
    'ArrayKernelModel',
    'status',
    'print_status',
    'recommend',
    # OOP activation (optional Mesa-inspired helpers)
    'ACTIVATION_MODES',
    'Activation',
    'SequentialActivation',
    'RandomActivation',
    'SimultaneousActivation',
    'activate',
    'normalize_activation',
    'shuffled_ids',
    # Lightweight plotting helpers
    'HAS_MATPLOTLIB',
    'plot_timeseries',
    'plot_grid',
    # Browser viewer (three.js, lazy)
    'animate',
    'Recording',
]
