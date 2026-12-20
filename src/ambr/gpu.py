"""Optional GPU backend support for AMBER (CuPy / CUDA only).

AMBER's array kernels can run on the GPU when **CuPy + NVIDIA CUDA** are
available. Apple Metal/MPS is **not** used — on Mac, prefer the vectorized
CPU path with Numba (see :mod:`ambr.lanes` / :mod:`ambr.performance`).

Design notes
------------
* Device-resident buffers (like the tensor lane, but on GPU): host↔device
  transfer is the bottleneck (PCIe), so state stays on device across steps.
* CuPy is NumPy-compatible: write kernels against ``xp = get_array_module()``.
* This module never hard-requires CuPy; branch on :data:`GPU_AVAILABLE`.
"""

import numpy as _np

try:
    import cupy as _cp

    _cp.cuda.runtime.getDeviceCount()  # raises if no usable device/driver
    GPU_AVAILABLE = True
except Exception:  # pragma: no cover - depends on host CUDA
    _cp = None
    GPU_AVAILABLE = False


def device_name() -> str:
    """Human-readable name of the active CUDA device, or 'cpu'."""
    if not GPU_AVAILABLE:
        return "cpu"
    return _cp.cuda.runtime.getDeviceProperties(0)["name"].decode()


def get_array_module(prefer_gpu: bool = True):
    """Return the array module to write backend-agnostic kernels against.

    ``xp = get_array_module()`` yields ``cupy`` when a GPU is available, else
    ``numpy`` -- so the same kernel code runs on either backend.
    """
    return _cp if (prefer_gpu and GPU_AVAILABLE) else _np


def to_device(array):
    """Move a host array onto the GPU (no-op when no GPU is available)."""
    return _cp.asarray(array) if GPU_AVAILABLE else _np.asarray(array)


def _is_cupy_array(array) -> bool:
    return GPU_AVAILABLE and isinstance(array, _cp.ndarray)


def to_host(array):
    """Move a device array back to host as a NumPy array."""
    if _is_cupy_array(array):
        return _cp.asnumpy(array)
    return _np.asarray(array)


def host_value(value):
    """Copy a CuPy array to host for host-side column writes.

    Returns a NumPy array, or a NumPy scalar of the same dtype for a 0-d
    array (``np.float32`` stays ``np.float32``), which is what the same code
    produces under ``cpu()``. A 0-d NumPy array also becomes its NumPy
    scalar, so it is written as one value per row. Any other value is
    returned unchanged. Without this, host write paths that accept lists and
    NumPy arrays treat a device array as one scalar value.
    """
    if GPU_AVAILABLE and isinstance(value, _cp.ndarray):
        host = _cp.asnumpy(value)
        return host[()] if host.ndim == 0 else host
    if isinstance(value, _np.ndarray) and value.ndim == 0:
        return value[()]
    return value


def synchronize() -> None:
    """Block until all queued GPU work has finished (for honest timing)."""
    if GPU_AVAILABLE:
        _cp.cuda.Stream.null.synchronize()


def _choice_pool(xp, a, size):
    """Return ``(pool, n)``: the array to choose from and its number of items.

    As in NumPy, an integer stands for ``range(a)``. Its pool is ``None``,
    because the drawn positions are the result. A pool without items is an
    error unless ``size`` asks for none; ``n`` is then 0.
    """
    if isinstance(a, (int, _np.integer)):
        pool, n = None, int(a)
    else:
        pool = xp.asarray(a)
        if pool.ndim:
            n = len(pool)
        elif pool.dtype.kind in "iu":
            pool, n = None, int(pool)
        else:
            raise ValueError("choice requires an array or an integer")
    if n <= 0:
        if size is None or 0 not in _size_tuple(size):
            raise ValueError("choice requires a non-empty array or a positive integer")
        n = 0
    return pool, n


def _choose_none(xp, pool, size):
    """What ``choice`` returns for no items from a pool without items."""
    idx = xp.zeros(_size_tuple(size), dtype=xp.int64)
    return idx if pool is None else pool[idx]


def _check_parameters(message, test, *values):
    """Raise ``ValueError(message)`` unless ``test`` holds for all host values.

    Device arrays are not checked: that would wait for the GPU in every call.
    """
    if not any(map(_is_cupy_array, values)):
        if not _np.all(test(*(_np.asarray(value) for value in values))):
            raise ValueError(message)


def _draw_parameters(size, *values):
    """Return the shape of a draw, as NumPy has it, and its device parameters."""
    # CuPy's generator takes Python numbers and device arrays, no NumPy scalars.
    # As in NumPy, arrays are read as float64: ``right - left`` of two small
    # integers can exceed their type.
    values = [v.item() if isinstance(v, _np.generic) else v if _np.isscalar(v)
              else _cp.asarray(v, dtype=_np.float64) for v in values]
    shapes = [_np.shape(v) for v in values]
    if size is None:
        shape = _np.broadcast_shapes(*shapes) or None  # None draws one value
    else:
        shape = _size_tuple(size)
        if _np.broadcast_shapes(shape, *shapes) != shape:
            raise ValueError(f"size {size} does not fit parameters of shapes {shapes}")
    return (shape, *values)


class DeviceRNG:
    """CuPy RNG with the draws of NumPy's ``Generator`` that CuPy lacks.

    CuPy's ``Generator`` has no ``normal``, ``shuffle``, ``choice`` and
    others, so the methods below are built from the draws it does have. They
    take the arguments of NumPy's methods and follow the same distributions.
    Their values differ from NumPy's for the same seed, as all draws of this
    generator do. Parameters may be numbers, NumPy arrays or device arrays.
    """

    def __init__(self, rng):
        self._rng = rng
        # A weak reference to the GPU run that draws from this generator.
        self._run = None

    def _check_not_a_column(self, x):
        """Raise ValueError when ``x`` is the memory of an agent column.

        ``agents.array(name)`` returns the column itself. Shuffling it in
        place would change the agents, and shuffling the ids would mix them
        up. In a CPU run the array is read-only, and NumPy refuses too. NumPy
        before 1.23 does not check this and changes the agents.
        """
        run = self._run() if self._run is not None else None
        for name, column in run.device_columns.items() if run is not None else ():
            if _cp.may_share_memory(x, column):
                raise ValueError(
                    f"the array is the column {name!r} of the agents, which is not changed in "
                    "place; self.rng.permutation(x) returns a shuffled copy"
                )

    # --- items -------------------------------------------------------------

    def choice(self, a, size=None, replace=True, p=None):
        """Sample from ``a``, or from ``range(a)`` when ``a`` is an integer.

        ``p`` gives the probability of each item. Sampling without
        replacement shuffles the positions of the whole pool; with ``p`` the
        items are drawn one after another, each with a probability
        proportional to its weight among the items that are left.
        """
        pool, n = _choice_pool(_cp, a, size)
        if not n:
            return _choose_none(_cp, pool, size)
        if p is not None:
            p = self._probabilities(p, n)
        if size is None:
            if p is None:
                idx = self._rng.integers(0, n)
            else:
                idx = self._weighted_positions(p, (1,))[0]
            return idx if pool is None else pool[idx]
        if replace:
            if p is None:
                idx = self._rng.integers(0, n, size=size)
            else:
                idx = self._weighted_positions(p, _size_tuple(size))
            return idx if pool is None else pool[idx]
        shape = _size_tuple(size)
        count = int(_np.prod(shape, dtype=_np.int64))
        if count > n:
            raise ValueError(f"cannot sample {count} unique items from {n}")
        if p is None:
            idx = self.permutation(n)[:count]
        else:
            if count > int((p > 0).sum()):
                raise ValueError(f"fewer than {count} items have a positive probability")
            # The items in the order of independent exponential times with
            # rates p are a weighted sample without replacement.
            with _np.errstate(divide="ignore"):
                times = -_cp.log(self._open_uniform((n,))) / p
            idx = _cp.argsort(times)[:count]
        idx = idx.reshape(shape)
        return idx if pool is None else pool[idx]

    @staticmethod
    def _probabilities(p, n):
        p = _cp.asarray(p)
        if p.shape != (n,):
            raise ValueError(f"p has shape {p.shape}, but there are {n} items")
        precision = p.dtype if p.dtype.kind == "f" else _np.float64
        p = p.astype(_np.float64)
        if not bool((p >= 0).all()):
            raise ValueError("probabilities must be non-negative numbers")
        total = float(p.sum())
        if abs(total - 1.0) > _np.sqrt(_np.finfo(precision).eps):
            raise ValueError(f"probabilities sum to {total}, not to 1")
        return p

    def _weighted_positions(self, p, shape):
        steps = _cp.cumsum(p)
        # Dividing by the last sum makes it exactly 1, and every draw is below 1.
        return _cp.searchsorted(steps / steps[-1], self._rng.random(shape), side="right")

    def permutation(self, x, axis=0):
        """Return a copy of ``x`` shuffled along ``axis``.

        An integer stands for ``range(x)``.
        """
        if isinstance(x, (int, _np.integer)):
            return _cp.argsort(self._rng.random(int(x)))
        x = _cp.asarray(x)
        return _cp.take(x, _cp.argsort(self._rng.random(x.shape[axis])), axis=axis)

    def shuffle(self, x, axis=0):
        """Shuffle ``x`` in place along ``axis``.

        ``x`` is a device array, a NumPy array or a list. The array of an
        agent column raises ValueError, as it does in a CPU run with NumPy
        1.23 or newer. To shuffle a column of the agents, write back a
        shuffled copy:
        ``agents.x = rng.permutation(agents.array("x"))``.
        """
        if isinstance(x, _cp.ndarray):
            self._check_not_a_column(x)
            x[...] = self.permutation(x, axis=axis)
        elif isinstance(x, _np.ndarray):
            order = to_host(self.permutation(x.shape[axis]))
            x[...] = _np.take(x, order, axis=axis)
        elif isinstance(x, list):
            if axis != 0:
                raise ValueError("a list has only axis 0")
            x[:] = [x[i] for i in to_host(self.permutation(len(x))).tolist()]
        else:
            raise TypeError(f"shuffle works in place on an array or a list, not on {type(x).__name__}")

    def permuted(self, x, axis=None, out=None):
        """Return ``x`` with each slice along ``axis`` shuffled on its own.

        Without ``axis`` all items are shuffled together.
        """
        x = _cp.asarray(x)
        if axis is None:
            result = self.permutation(x.ravel()).reshape(x.shape)
        else:
            order = _cp.argsort(self._rng.random(x.shape), axis=axis)
            result = _cp.take_along_axis(x, order, axis=axis)
        if out is None:
            return result
        if isinstance(out, _cp.ndarray):
            self._check_not_a_column(out)
            out[...] = result
        else:
            out[...] = to_host(result)
        return out

    # --- distributions -----------------------------------------------------

    def _open_uniform(self, shape):
        """Uniform draws in (0, 1), so that their logarithm is finite."""
        return _cp.maximum(self._rng.random(shape), 2.0 ** -54)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """Normal draws with mean ``loc`` and standard deviation ``scale``."""
        _check_parameters("scale must not be negative", lambda scale: scale >= 0, scale)
        shape, loc, scale = _draw_parameters(size, loc, scale)
        return loc + scale * self._rng.standard_normal(shape)

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        """Draws whose logarithm has mean ``mean`` and standard deviation ``sigma``."""
        _check_parameters("sigma must not be negative", lambda sigma: sigma >= 0, sigma)
        shape, mean, sigma = _draw_parameters(size, mean, sigma)
        return _cp.exp(mean + sigma * self._rng.standard_normal(shape))

    def laplace(self, loc=0.0, scale=1.0, size=None):
        """Laplace draws around ``loc``."""
        _check_parameters("scale must not be negative", lambda scale: scale >= 0, scale)
        shape, loc, scale = _draw_parameters(size, loc, scale)
        u = self._open_uniform(shape)
        return loc + scale * _cp.where(u < 0.5, _cp.log(2 * u), -_cp.log(2 - 2 * u))

    def logistic(self, loc=0.0, scale=1.0, size=None):
        """Logistic draws around ``loc``."""
        _check_parameters("scale must not be negative", lambda scale: scale >= 0, scale)
        shape, loc, scale = _draw_parameters(size, loc, scale)
        u = self._open_uniform(shape)
        return loc + scale * (_cp.log(u) - _cp.log1p(-u))

    def gumbel(self, loc=0.0, scale=1.0, size=None):
        """Gumbel draws with mode ``loc``."""
        _check_parameters("scale must not be negative", lambda scale: scale >= 0, scale)
        shape, loc, scale = _draw_parameters(size, loc, scale)
        return loc - scale * _cp.log(-_cp.log(self._open_uniform(shape)))

    def rayleigh(self, scale=1.0, size=None):
        """Rayleigh draws with mode ``scale``."""
        _check_parameters("scale must not be negative", lambda scale: scale >= 0, scale)
        shape, scale = _draw_parameters(size, scale)
        return scale * _cp.sqrt(-2 * _cp.log(self._open_uniform(shape)))

    def weibull(self, a, size=None):
        """Weibull draws with shape ``a`` and scale 1."""
        _check_parameters("a must be positive", lambda a: a > 0, a)
        shape, a = _draw_parameters(size, a)
        return (-_cp.log(self._open_uniform(shape))) ** (1.0 / a)

    def pareto(self, a, size=None):
        """Pareto II (Lomax) draws with shape ``a``.

        As in NumPy, they start at 0: ``m * (1 + rng.pareto(a, size))`` is the
        classical Pareto distribution with minimum ``m``.
        """
        _check_parameters("a must be positive", lambda a: a > 0, a)
        shape, a = _draw_parameters(size, a)
        return _cp.expm1(-_cp.log(self._open_uniform(shape)) / a)

    def standard_cauchy(self, size=None):
        """Cauchy draws with mode 0 and scale 1."""
        return _cp.tan(_np.pi * (self._open_uniform(size) - 0.5))

    def standard_t(self, df, size=None):
        """Draws from Student's t distribution with ``df`` degrees of freedom."""
        _check_parameters("df must be positive", lambda df: df > 0, df)
        shape, df = _draw_parameters(size, df)
        return self._rng.standard_normal(shape) / _cp.sqrt(self._rng.chisquare(df, shape) / df)

    def triangular(self, left, mode, right, size=None):
        """Triangular draws in ``[left, right]`` that peak at ``mode``."""
        _check_parameters(
            "triangular needs left <= mode <= right and left < right",
            lambda left, mode, right: (left <= mode) & (mode <= right) & (left < right),
            left, mode, right,
        )
        shape, left, mode, right = _draw_parameters(size, left, mode, right)
        width, u = right - left, self._rng.random(shape)
        return _cp.where(
            u * width <= mode - left,
            left + _cp.sqrt(u * width * (mode - left)),
            right - _cp.sqrt((1 - u) * width * (right - mode)),
        )

    def negative_binomial(self, n, p, size=None):
        """Number of failures before ``n`` successes of probability ``p``.

        ``n`` may be fractional. With mean ``m`` and dispersion ``k``, use
        ``n = k`` and ``p = k / (k + m)``.
        """
        _check_parameters("n must be positive", lambda n: n > 0, n)
        _check_parameters("p must be in (0, 1]", lambda p: (p > 0) & (p <= 1), p)
        shape, n, p = _draw_parameters(size, n, p)
        return self._rng.poisson(self._rng.standard_gamma(n, shape) * ((1 - p) / p), shape)

    def __getattr__(self, name):
        rng = self.__dict__.get("_rng")
        if hasattr(rng, name) or not hasattr(_np.random.Generator, name):
            return getattr(rng, name)
        raise AttributeError(
            f"self.rng has no {name!r} in a GPU run. Draw these values in setup(), which runs "
            "on the CPU, or create a NumPy generator there with "
            "self.host_rng = numpy.random.default_rng(self.rng.integers(2**32)), call "
            f"self.host_rng.{name}(...) in step() and move the values with self.xp.asarray(...)."
        )

    @staticmethod
    def _state_buffer(bit_generator):
        # CuPy's state() returns a pointer into its cuRAND byte buffer.
        # Guard the layout so an unsupported generator leaves replay inconclusive.
        buffer = getattr(bit_generator, "_state", None)
        if (not isinstance(buffer, _cp.ndarray) or buffer.dtype != _np.int8
                or buffer.ndim != 1 or bit_generator.state() != buffer.data.ptr):
            raise TypeError("unsupported CuPy RNG state")
        return buffer

    def _snapshot_state(self):
        rng = self._rng
        bit_generator = rng.bit_generator
        with bit_generator.lock:
            buffer = self._state_buffer(bit_generator)
            cache = rng._binomial_state
            _cp.cuda.runtime.deviceSynchronize()
            return rng, bit_generator, buffer.get(), None if cache is None else cache.get()

    def _restore_state(self, snapshot):
        rng, bit_generator, state, cache = snapshot
        with bit_generator.lock:
            buffer = self._state_buffer(bit_generator)
            _cp.cuda.runtime.deviceSynchronize()
            buffer.set(state)
            rng._binomial_state = None if cache is None else _cp.asarray(cache)
            rng.bit_generator = bit_generator
            self._rng = rng


def make_device_rng(seed=None) -> DeviceRNG:
    """Create a GPU random generator with NumPy-shaped helpers."""
    require_gpu()
    return DeviceRNG(_cp.random.default_rng(seed))


# --- Keyed (counter-based) draws --------------------------------------------
#
# A keyed draw is a pure function of (seed, step, event, key, partner, draw),
# computed with SplitMix64 exactly as the SIR infection kernel and
# tests/test_sir_counter_tape.py specify (spec 2: the seed is mixed before the
# step is folded in).  Nothing in it depends on the CUDA device, the launch
# configuration or the order in which threads run, so one seed yields the same
# values on every GPU and on the NumPy reference below.

_MASK64 = (1 << 64) - 1
_SETUP_STEP = -1
_SPLITMIX_GOLDEN = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_TWO_POW_M53 = 1.0 / (1 << 53)
_FLOAT32_BELOW_ONE = _np.nextafter(_np.float32(1), _np.float32(0))

#: Event tag of draws made before the first :meth:`KeyedDeviceRNG.begin_step`.
EVT_INIT = 8
#: Event tag of :meth:`KeyedDeviceRNG.permutation`.
EVT_PRIORITY = 7


def _mix64(z: int) -> int:
    z = (z + _SPLITMIX_GOLDEN) & _MASK64
    z = ((z ^ (z >> 30)) * _SPLITMIX_M1) & _MASK64
    z = ((z ^ (z >> 27)) * _SPLITMIX_M2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _keyed_prefix(seed: int, step: int, event: int) -> int:
    x = _mix64(int(seed) & _MASK64)
    x = _mix64(x ^ (int(step) & _MASK64))
    return _mix64(x ^ (int(event) & _MASK64))


def keyed_rng64(seed, step, event, key, partner=0, draw=0) -> int:
    """64-bit keyed draw for one key (pure-Python reference)."""
    x = _keyed_prefix(seed, step, event)
    for v in (key, partner, draw):
        x = _mix64(x ^ (int(v) & _MASK64))
    return _mix64(x)


def keyed_u01(seed, step, event, key, partner=0, draw=0) -> float:
    """Keyed U[0, 1) draw from the top 53 bits of :func:`keyed_rng64`."""
    return (keyed_rng64(seed, step, event, key, partner, draw) >> 11) * _TWO_POW_M53


def _mix64_np(z):
    z = z + _np.uint64(_SPLITMIX_GOLDEN)
    z = (z ^ (z >> _np.uint64(30))) * _np.uint64(_SPLITMIX_M1)
    z = (z ^ (z >> _np.uint64(27))) * _np.uint64(_SPLITMIX_M2)
    return z ^ (z >> _np.uint64(31))


def _keyed64_np(size: int, keys, prefix: int, partner: int, draw: int):
    """NumPy reference of the device kernel: uint64 draws for indices 0..size-1."""
    k = _np.arange(size, dtype=_np.uint64) if keys is None else keys.view(_np.uint64)
    with _np.errstate(over="ignore"):
        x = _mix64_np(_np.uint64(prefix) ^ k)
        x = _mix64_np(x ^ _np.uint64(partner & _MASK64))
        x = _mix64_np(x ^ _np.uint64(draw & _MASK64))
        return _mix64_np(x)


_KEYED_PREAMBLE = r"""
__device__ __forceinline__ unsigned long long ambr_mix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ unsigned long long ambr_keyed64(
        unsigned long long key, unsigned long long prefix,
        unsigned long long partner, unsigned long long draw) {
    unsigned long long x = ambr_mix64(prefix ^ key);
    x = ambr_mix64(x ^ partner);
    x = ambr_mix64(x ^ draw);
    return ambr_mix64(x);
}
"""
_KEYED_INPUTS = "raw int64 keys, bool has_keys, uint64 prefix, uint64 partner, uint64 draw"
_KEYED_KEY = (
    "unsigned long long k = has_keys ? (unsigned long long)keys[i] "
    ": (unsigned long long)i; "
    "unsigned long long r = ambr_keyed64(k, prefix, partner, draw); "
)
_KEYED_U = "double u = (double)(r >> 11) * (1.0 / 9007199254740992.0); "
_keyed_kernels: dict = {}


def _keyed_kernel(kind: str, clamp_float32: bool):
    cache_key = (kind, clamp_float32)
    kernel = _keyed_kernels.get(cache_key)
    if kernel is not None:
        return kernel
    clamp = "if (out >= 1.0f) out = nextafterf(1.0f, 0.0f);" if clamp_float32 else ""
    if kind == "u01":
        kernel = _cp.ElementwiseKernel(
            _KEYED_INPUTS, "T out", _KEYED_KEY + _KEYED_U + "out = (T)u; " + clamp,
            "ambr_keyed_u01", preamble=_KEYED_PREAMBLE,
        )
    elif kind == "uniform":
        # __dmul_rn/__dadd_rn forbid fused multiply-add, so the device value
        # equals NumPy's low + span * u bit for bit.
        kernel = _cp.ElementwiseKernel(
            _KEYED_INPUTS + ", float64 low, float64 span", "T out",
            _KEYED_KEY + _KEYED_U + "out = (T)__dadd_rn(low, __dmul_rn(span, u)); " + clamp,
            "ambr_keyed_uniform", preamble=_KEYED_PREAMBLE,
        )
    elif kind == "int":
        kernel = _cp.ElementwiseKernel(
            _KEYED_INPUTS + ", uint64 low, uint64 span", "uint64 out",
            _KEYED_KEY + "out = low + (span ? r % span : r);",
            "ambr_keyed_int", preamble=_KEYED_PREAMBLE,
        )
    else:  # pragma: no cover - internal misuse
        raise ValueError(kind)
    _keyed_kernels[cache_key] = kernel
    return kernel


def _size_tuple(size):
    if isinstance(size, (int, _np.integer)):
        return (int(size),)
    return tuple(int(s) for s in size)


def _keyed_draw_dtype(dtype):
    dtype = _np.dtype(dtype)
    if dtype.kind == "f" and dtype.type not in (_np.float32, _np.float64):
        raise TypeError(f"keyed draws support float32 or float64, got {dtype.type.__name__}")
    return dtype


class KeyedDeviceRNG(DeviceRNG):
    """Counter-based random generator whose draws do not depend on the GPU.

    Element ``i`` of a bulk draw is keyed by ``(seed, step, event, key_i,
    partner, stream)``, where ``key_i`` is the agent identity bound by
    :meth:`set_agent_keys` (or ``i`` when no identity is bound) and ``stream``
    advances for each bulk call, keyed scalar call, and run of unkeyed scalar
    draws. Unkeyed scalar draws within a run use successive positions in
    their reserved stream. Integer and choice draws reduce the 64-bit value
    modulo the range, as the counter tape does.

    The supported floating dtypes are ``float32`` and ``float64``. If a
    ``float32`` result from :meth:`random` or :meth:`uniform` over a
    positive-width interval ending at 1 would round to 1, the generator
    returns the largest ``float32`` below 1.

    With ``xp=numpy`` the same draws are computed on the host; tests use that
    as the reference for the CUDA kernels.
    """

    #: :meth:`set_agent_keys` accepts device arrays without a host copy.
    device_keys = True

    def __init__(self, seed, xp=None):
        self._rng = None
        self.global_seed = int(seed) & _MASK64
        self._xp = _cp if xp is None else xp
        self.step = _SETUP_STEP
        self._event = EVT_INIT
        self._stream = 0
        self._scalar_stream = None
        self._cursor = 0
        self._keys = None

    # DeviceRNG builds these draws from CuPy's generator. They have no keyed
    # version, and reading one ends in __getattr__ below.
    shuffle = permuted = normal = lognormal = laplace = logistic = gumbel = property(
        doc=":meta private:")
    rayleigh = weibull = pareto = standard_cauchy = standard_t = triangular = shuffle
    negative_binomial = shuffle

    def __getattr__(self, name):
        raise AttributeError(f"KeyedDeviceRNG has no attribute {name!r}")

    # --- step and key control ----------------------------------------------

    def begin_step(self, step: int, event: int = 0) -> None:
        """Start a logical step in ``[0, 2**64 - 1)`` under the given event tag."""
        step, event = int(step), int(event)
        if not 0 <= step < _MASK64:
            raise ValueError("step must be in [0, 2**64 - 1)")
        self.step = step
        self._event = event
        self._stream = 0
        self._scalar_stream = None
        self._cursor = 0
        self._keys = None

    def set_agent_keys(self, agent_ids, event=None) -> None:
        """Bind one agent ID per draw position until the next binding or step.

        Draws raise ``ValueError`` if the number of bound IDs differs from the
        number of values drawn, including a single value for a scalar draw.
        Pass ``None`` to clear the binding and use positional keys.
        """
        self._keys = (
            None if agent_ids is None else self._xp.asarray(agent_ids, dtype=self._xp.int64).ravel()
        )
        self._scalar_stream = None
        self._cursor = 0
        if event is not None:
            self._event = int(event)

    # --- internals ---------------------------------------------------------

    def _on_device(self) -> bool:
        return GPU_AVAILABLE and self._xp is _cp

    def _prefix(self, event=None) -> int:
        return _keyed_prefix(
            self.global_seed, self.step, self._event if event is None else event
        )

    @staticmethod
    def _require_key_count(keys, size: int) -> None:
        if keys is not None and keys.size != size:
            raise ValueError(f"expected {size} agent keys for draw size {size}, got {keys.size}")

    def _next_scalar_counter(self) -> tuple[int, int]:
        if self._keys is not None:
            self._require_key_count(self._keys, 1)
            key, stream = int(self._keys[0]), self._stream
            self._advance(1)
            return key, stream
        if self._scalar_stream is None:
            self._scalar_stream = self._stream
            self._stream += 1
        key = self._cursor
        self._cursor += 1
        return key, self._scalar_stream

    def _launch(self, kind, shape, dtype, *, event=None, keys=None, partner=0, extra=(),
                clamp_float32=False):
        """Draw ``shape`` keyed values of ``kind`` from the current stream."""
        keys = self._keys if keys is None and event is None else keys
        prefix = self._prefix(event)
        draw = self._stream
        n = 1
        for s in shape:
            n *= s
        self._require_key_count(keys, n)
        if self._on_device():
            out = _cp.empty(shape, dtype=dtype)
            keys_arg = _cp.zeros(1, dtype=_cp.int64) if keys is None else keys
            _keyed_kernel(kind, clamp_float32)(
                keys_arg, keys is not None, _np.uint64(prefix), _np.uint64(partner),
                _np.uint64(draw), *extra, out,
            )
            return out
        r = _keyed64_np(n, keys, prefix, partner, draw)
        if kind == "int":
            low, span = extra
            out = low + (r % span if span else r)
        else:
            u = (r >> _np.uint64(11)).astype(_np.float64) * _TWO_POW_M53
            if kind == "uniform":
                low, span = extra
                u = low + span * u
            out = u
        out = out.astype(dtype, copy=False)
        if clamp_float32:
            _np.minimum(out, _FLOAT32_BELOW_ONE, out=out)
        return out.reshape(shape)

    def _advance(self, n: int) -> None:
        self._cursor += n
        self._stream += 1
        self._scalar_stream = None

    # --- generator surface -------------------------------------------------

    def random(self, size=None, dtype=None):
        dtype = _keyed_draw_dtype(dtype)
        clamp_float32 = dtype.type is _np.float32
        if size is None:
            key, stream = self._next_scalar_counter()
            out = dtype.type(keyed_u01(self.global_seed, self.step, self._event, key, 0, stream))
            return min(out, _FLOAT32_BELOW_ONE) if clamp_float32 else out
        shape = _size_tuple(size)
        out = self._launch("u01", shape, dtype, clamp_float32=clamp_float32)
        self._advance(out.size)
        return out

    def uniform(self, low=0.0, high=1.0, size=None, dtype=None):
        dtype = _keyed_draw_dtype(dtype)
        span = float(high - low)
        clamp_float32 = dtype.type is _np.float32 and high == 1.0 and span > 0.0
        if size is None:
            u = self.random()
            out = dtype.type(float(low) + span * float(u))
            return min(out, _FLOAT32_BELOW_ONE) if clamp_float32 else out
        shape = _size_tuple(size)
        out = self._launch(
            "uniform", shape, dtype, extra=(float(low), span), clamp_float32=clamp_float32,
        )
        self._advance(out.size)
        return out

    def integers(self, low, high=None, size=None, dtype=None, endpoint=False):
        """Draw integers with bounds representable in the requested dtype."""
        dtype = _np.dtype(_np.int64 if dtype is None else dtype)
        if dtype.kind not in "iub":
            raise TypeError(f"integers requires an integer or boolean dtype, got {dtype}")
        if high is None:
            low, high = 0, low
        low, high = int(low), int(high) + int(bool(endpoint))
        if high <= low:
            raise ValueError("high must be greater than low")
        if dtype.kind == "b":
            minimum, maximum = 0, 1
        else:
            limits = _np.iinfo(dtype)
            minimum, maximum = limits.min, limits.max
        if low < minimum or high - 1 > maximum:
            raise ValueError(f"bounds [{low}, {high}) out of bounds for {dtype}")
        span = high - low
        if size is None:
            key, stream = self._next_scalar_counter()
            r = keyed_rng64(self.global_seed, self.step, self._event, key, 0, stream)
            return dtype.type(low + r % span)
        shape = _size_tuple(size)
        # Zero encodes a full-width span. Unsigned addition preserves the
        # two's-complement bits across the entire signed and unsigned ranges.
        out = self._launch(
            "int", shape, _np.uint64,
            extra=(_np.uint64(low & _MASK64), _np.uint64(span & _MASK64)),
        )
        self._advance(out.size)
        if dtype.kind == "i":
            out = out.view(_np.int64)
        return out.astype(dtype, copy=False)

    def choice(self, a, size=None, replace=True, p=None):
        """Sample from ``a`` using one key per draw or candidate.

        An integer ``a`` stands for ``range(a)``. Sampling without replacement
        ranks the entire pool, so it needs one key per candidate when agent
        keys are bound.
        """
        if p is not None:
            raise NotImplementedError("weighted choice is not supported for keyed draws")
        pool, n = _choice_pool(self._xp, a, size)
        if not n:
            return _choose_none(self._xp, pool, size)
        if size is None:
            idx = self.integers(0, n)
            return idx if pool is None else pool[idx]
        shape = _size_tuple(size)
        count = int(_np.prod(shape, dtype=_np.int64))
        if not count:
            idx = self._xp.zeros(shape, dtype=self._xp.int64)
            return idx if pool is None else pool[idx]
        if not replace:
            if count > n:
                raise ValueError(f"cannot sample {count} unique items from {n}")
            idx = self._xp.argsort(self.random(n), kind="stable")[:count]
        else:
            idx = self.integers(0, n, size=shape)
        idx = idx.reshape(shape)
        return idx if pool is None else pool[idx]

    def permutation(self, x):
        """Permutation keyed by position under :data:`EVT_PRIORITY`."""
        m = int(x) if isinstance(x, (int, _np.integer)) else int(len(x))
        u = self._launch("u01", (m,), _np.float64, event=EVT_PRIORITY)
        self._advance(0)
        order = self._xp.argsort(u, kind="stable")
        if isinstance(x, (int, _np.integer)):
            return order
        return self._xp.asarray(x)[order]

    # --- replay hooks used by Model ----------------------------------------

    def _snapshot_state(self):
        keys = self._keys
        if keys is not None:
            keys = to_host(keys) if self._on_device() else keys.copy()
        return (self.step, self._event, self._stream, self._scalar_stream, self._cursor, keys)

    def _restore_state(self, snapshot):
        step, event, stream, scalar_stream, cursor, keys = snapshot
        restored_keys = None if keys is None else self._xp.array(keys, copy=True)
        self.step, self._event, self._stream = step, event, stream
        self._scalar_stream, self._cursor, self._keys = scalar_stream, cursor, restored_keys


def make_keyed_device_rng(seed=None, xp=None) -> KeyedDeviceRNG:
    """Create a :class:`KeyedDeviceRNG`; ``seed=None`` draws a fresh 64-bit seed."""
    if xp is None:
        require_gpu()
    if seed is None:
        import secrets

        seed = secrets.randbits(64)
    return KeyedDeviceRNG(seed, xp=xp)


def scatter_add(base, indices, values):
    """Scatter-add *values* into *base* at *indices* (1-D NumPy or CuPy arrays).

    NumPy arrays use :func:`~ambr.performance.apply_scatter_add` (Numba when
    installed); CuPy arrays use :func:`cupy.add.at`. Returns the array that
    holds the result (may be a new buffer after a NumPy dtype upcast).
    """
    if GPU_AVAILABLE and isinstance(base, _cp.ndarray):
        indices, values = _cp.asarray(indices, dtype=_cp.int64), _cp.asarray(values)
        signed_or_small = base.dtype.name in ("int8", "int16", "uint8", "uint16", "int64")
        if not signed_or_small or values.dtype.kind not in "iub":
            _cp.add.at(base, indices, values)
            return base
        # CuPy adds no smaller integers, and Int64 only from version 14.1 on.
        # Unsigned sums have the bits of signed ones.
        total = base if base.dtype == _np.int64 else base.astype(_np.int64)
        _cp.add.at(total.view(_np.uint64), indices, values.astype(_np.int64).view(_np.uint64))
        if total is not base:
            base[...] = total.astype(base.dtype)
        return base
    from .performance import apply_scatter_add

    return apply_scatter_add(_np.asarray(base), _np.asarray(indices), _np.asarray(values))


_SIGN_BIT = _np.uint64(1 << 63)


def _order_keys(xp, array):
    """Unsigned 64-bit integers in the order of the values, with NaN as the largest."""
    if array.dtype.kind == "f":
        array = array.astype(_np.float64)
        bits = xp.where(xp.isnan(array), _np.nan, array).view(_np.uint64)
        return xp.where(bits >= _SIGN_BIT, ~bits, bits | _SIGN_BIT)
    if array.dtype.kind == "u":
        return array.astype(_np.uint64)
    return array.astype(_np.int64).view(_np.uint64) ^ _SIGN_BIT


def _ordered_values(xp, keys, dtype):
    """The values of :func:`_order_keys`, as ``dtype``."""
    if dtype.kind == "f":
        bits = xp.where(keys >= _SIGN_BIT, keys ^ _SIGN_BIT, ~keys)
        return bits.view(_np.float64).astype(dtype)
    return (keys if dtype.kind == "u" else (keys ^ _SIGN_BIT).view(_np.int64)).astype(dtype)


def scatter_max(base, indices, values):
    """Raise *base* at *indices* to at least *values*, in place (1-D arrays).

    CuPy arrays get what ``numpy.maximum.at`` gives. CuPy's ``maximum.at``
    rounds Float64 values to single precision, skips NaN and takes neither
    small integers nor, before version 14.1, Int64; on UInt64 it is exact.
    """
    if not (GPU_AVAILABLE and isinstance(base, _cp.ndarray)):
        _np.maximum.at(base, indices, values)
        return
    keys = _order_keys(_cp, base)
    _cp.maximum.at(keys, _cp.asarray(indices, dtype=_cp.int64), _order_keys(_cp, values))
    base[...] = _ordered_values(_cp, keys, base.dtype)


def require_gpu() -> None:
    """Raise a clear error if CuPy/CUDA is not available."""
    if not GPU_AVAILABLE:
        raise RuntimeError(
            "GPU requested but CuPy/CUDA is not available. "
            "Install a CuPy wheel matching your CUDA toolkit, e.g.\n"
            "  pip install cupy-cuda12x\n"
            "Then verify with: import ambr; ambr.print_status()"
        )
