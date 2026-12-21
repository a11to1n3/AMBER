"""CI smoke: execute **self-contained** Python fences from selected docs.

This suite is a **regression smoke**, not a proof that every tutorial or
example script is end-to-end runnable:

* Only the paths in ``DOC_PATHS`` are scanned (not all of ``docs/``).
* Fences on ``FRAGMENT_ALLOWLIST`` are syntax-checked only (multi-cell
  continuations, incomplete recipes).
* ``HEAVY_ALLOWLIST`` fences are syntax-only unless ``AMBER_DOC_FENCE_FULL=1``.
* Full calibration scripts under ``examples/smac_*.py`` and multi-cell
  tutorial programs are **not** executed here — run those scripts (or
  ``scripts/run_gpu_claims.py`` for GPU) separately.

Intentional API fragments (method bodies, incomplete context) are allowlisted.
Large-N samples are scaled down in CI so the matrix stays fast.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Paths scanned for fenced Python (relative to repo root).
DOC_PATHS = [
    "README.md",
    "docs/quickstart.rst",
    "docs/tutorial.rst",
    "docs/installation.rst",
    "docs/going_faster.rst",
    "docs/sbi_calibration.rst",
    "docs/data_pipelines.rst",
    "docs/hybrid_llm.rst",
    "docs/from_agentpy.rst",
    "docs/from_mesa.rst",
    "docs/mesa_adapter.rst",
    "docs/environments_schelling.rst",
    "docs/reproducibility.rst",
    "docs/viewer.rst",
    "docs/index.rst",
    "docs/api/agent.rst",
    "docs/api/base.rst",
    "docs/api/compare.rst",
    "docs/api/contract.rst",
    "docs/api/environments.rst",
    "docs/api/network.rst",
    "docs/api/experiment.rst",
    "docs/api/gpu.rst",
    "docs/api/gpu_ensemble.rst",
    "docs/api/lanes.rst",
    "docs/api/memory.rst",
    "docs/api/model.rst",
    "docs/api/optimization.rst",
    "docs/api/performance.rst",
    "docs/api/population.rst",
    "docs/api/results.rst",
    "docs/api/scheduling.rst",
    "docs/api/sequences.rst",
    "docs/api/tensor_lane.rst",
    "docs/api/viewer.rst",
    "docs/api/viz.rst",
]

# Fence ids that are intentional fragments or multi-cell continuations.
# Format: "relative/path:index" (0-based fence index within the file).
FRAGMENT_ALLOWLIST = {
    # Tutorial-style continuation / SMAC stub comments only.
    "docs/api/optimization.rst:2",  # random_search needs prior MyModel+space
    "docs/api/optimization.rst:3",  # bayesian needs advanced extra + prior
    "docs/data_pipelines.rst:1",  # optional duckdb dependency
    "docs/data_pipelines.rst:2",  # optional geopandas dependency
    "docs/hybrid_llm.rst:1",  # optional openai SDK snippet
    # Method-only / predicate demos without a Model shell.
    "docs/quickstart.rst:2",
    "docs/quickstart.rst:3",
    "docs/going_faster.rst:0",  # step body fragment in RST
    "docs/api/agent.rst:2",
    "docs/api/base.rst:0",  # class sketch without run()
    "docs/api/base.rst:1",  # Agent sketch without model shell
    "docs/api/sequences.rst:0",
    "docs/api/sequences.rst:1",
    # Tutorial multi-cell continuations (need prior class definitions).
    "docs/tutorial.rst:1",  # runs WealthModel from prior fence
    "docs/tutorial.rst:3",  # continues SpatialWealthModel
    "docs/tutorial.rst:5",  # plots AnalyticalWealthModel + plt
    "docs/tutorial.rst:7",  # random_search needs prior model+space
    "docs/tutorial.rst:9",  # experiment_results from prior fence
    # ParallelRunner fence is executed via spawn-safe module import (see
    # _run_code); not allowlisted.
}

# Fences that are complete but too heavy for every CI matrix cell.
# Still syntax-checked; execution is opt-in via AMBER_DOC_FENCE_FULL=1.
HEAVY_ALLOWLIST: set[str] = set()


def _extract_md(text: str) -> list[str]:
    return [
        m.group(1)
        for m in re.finditer(r"```(?:python|py)\n(.*?)```", text, re.S | re.I)
    ]


def _extract_rst(text: str) -> list[str]:
    pattern = re.compile(
        r"\.\.\s*code-block::\s*python\s*\n((?:\n|(?:[ \t].*\n)|(?:[ \t]*\n))*)",
        re.I,
    )
    items: list[str] = []
    for m in pattern.finditer(text):
        block = m.group(1)
        lines = block.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            continue
        indents = [len(l) - len(l.lstrip(" ")) for l in lines if l.strip()]
        ind = min(indents) if indents else 0
        code = "\n".join(l[ind:] if len(l) >= ind else l for l in lines).rstrip() + "\n"
        items.append(code)
    return items


def _collect_fences() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for rel in DOC_PATHS:
        path = ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        codes = _extract_md(text) if path.suffix == ".md" else _extract_rst(text)
        for i, code in enumerate(codes):
            out.append((f"{rel}:{i}", code))
    return out


def _is_self_contained(code: str) -> bool:
    """Heuristic: has imports and either defines a runnable model or status/print."""
    # Explicit multi-cell / continuation markers must never run alone.
    if re.search(
        r"(?i)continues? (the )?(previous|prior|part)|paste both blocks|"
        r"must be defined in the previous",
        code,
    ):
        return False
    has_import = bool(re.search(r"^\s*(import|from)\s", code, re.M))
    if not has_import:
        return False
    if "class " in code and (
        ".run(" in code or "grid_search(" in code or "Experiment(" in code
        or "compare_modes(" in code
    ):
        return True
    if "print_status" in code or "recommend(" in code:
        return True
    if "GPUEnsembleRunner" in code or "grid_search(" in code:
        return True
    if "print(" in code and "ambr" in code and "class " not in code:
        # version / status snippets — only if they don't reference undefined models
        if re.search(r"\b[A-Z][A-Za-z0-9_]*Model\b", code):
            return False
        return True
    return False


def _scale_for_ci(code: str) -> str:
    """Shrink large agent counts / step counts for CI wall-clock."""
    if os.environ.get("AMBER_DOC_FENCE_FULL", "").strip() in ("1", "true", "yes"):
        return code
    scaled = code
    # Common large-N literals in docs
    scaled = re.sub(r"\b1_000_000\b", "2_000", scaled)
    scaled = re.sub(r"\b100_000\b", "2_000", scaled)
    scaled = re.sub(r"\b50_000\b", "2_000", scaled)
    scaled = re.sub(r"\b10_000\b", "1_000", scaled)
    # Cap steps in dict literals when very large
    scaled = re.sub(
        r"(['\"]steps['\"]\s*:\s*)(\d{3,})",
        lambda m: m.group(1) + str(min(int(m.group(2)), 20)),
        scaled,
    )
    return scaled


def _run_code(code: str, timeout: float = 90.0) -> None:
    # Windows CI uses a legacy console code page; force UTF-8 for source + I/O
    # so doc fences with en-dashes / box-drawing prints do not crash.
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "AMBER_SUPPRESS_DEPRECATIONS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    body = "# -*- coding: utf-8 -*-\n" + code

    # ParallelRunner uses spawn: the model class must be importable by name.
    # Running a one-shot temp script as __main__ fails child import. For fences
    # that use ParallelRunner, write a real module on PYTHONPATH and call main().
    if "ParallelRunner" in code:
        tmpdir = tempfile.mkdtemp(prefix="amber_doc_fence_")
        try:
            mod_path = Path(tmpdir) / "amber_doc_parallel_demo.py"
            mod_path.write_text(body, encoding="utf-8")
            env["PYTHONPATH"] = tmpdir + os.pathsep + env["PYTHONPATH"]
            runner = (
                "import amber_doc_parallel_demo as m\n"
                "if hasattr(m, 'main'):\n"
                "    m.main()\n"
                "else:\n"
                "    raise SystemExit('ParallelRunner fence must define main()')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", runner],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                cwd=str(ROOT),
            )
        finally:
            import shutil

            shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        fd, path = tempfile.mkstemp(suffix=".py")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(body.encode("utf-8"))
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                cwd=str(ROOT),
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    if proc.returncode != 0:
        raise AssertionError(
            f"exit={proc.returncode}\n"
            f"stdout:\n{(proc.stdout or '')[-1500:]}\n"
            f"stderr:\n{(proc.stderr or '')[-2000:]}"
        )


FENCES = _collect_fences()

_PRINT_CALL = re.compile(r"(?<![\w.])print\s*\(", re.M)
_DF_MARKERS = (
    ".head(",
    ".tail(",
    ".select(",
    ".group_by(",
    ".groupby(",
    "['model']",
    '["model"]',
    "['agents']",
    '["agents"]',
    ".model",
    ".agents",
)
_DF_ASSIGN = re.compile(
    r"^(\w+)\s*=\s*(?:.|\n)*?(?:\.head\(|\.tail\(|\.select\(|\.group_by\(|"
    r"\.groupby\(|results\[|res\[|\.model|\.agents)",
    re.M,
)


def _split_top_level_args(inner: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = None
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _print_args(code: str) -> list[str]:
    """Return each top-level argument of every ``print(...)`` call."""
    args: list[str] = []
    for match in _PRINT_CALL.finditer(code):
        start = match.end()
        depth = 1
        i = start
        while i < len(code) and depth:
            ch = code[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth == 0:
            args.extend(_split_top_level_args(code[start : i - 1]))
    return args


def _assigned_dataframe_names(code: str) -> set[str]:
    return {m.group(1) for m in _DF_ASSIGN.finditer(code)}


@pytest.mark.unit
def test_doc_fences_print_dataframes_via_to_dicts():
    """Windows CP1252 cannot encode Polars box-drawing ``print(df)``."""
    offenders: list[str] = []
    for fence_id, code in FENCES:
        df_names = _assigned_dataframe_names(code)
        for arg in _print_args(code):
            compact = re.sub(r"\s+", "", arg)
            if compact.startswith(("'", '"')) and compact.endswith(("'", '"')):
                continue
            if ".to_dicts()" in compact or ".to_dict(" in compact:
                continue
            if compact.endswith((".shape", ".columns", ".height", ".width", ".schema", ".dtypes")):
                continue
            if re.match(r"^(?:sum|len|int|float|bool|round)\(", compact):
                continue
            if arg in ("results.info", "res.info") or arg.endswith("['info']") or arg.endswith('["info"]'):
                continue
            if arg.startswith("results.info") or arg.startswith("res.info"):
                continue
            looks_df = any(marker in compact for marker in _DF_MARKERS)
            looks_df = looks_df or arg in df_names
            if looks_df:
                offenders.append(f"{fence_id}: print({arg})")
    assert not offenders, (
        "Doc fences must print DataFrames via .to_dicts() (ASCII-safe):\n"
        + "\n".join(offenders)
    )


@pytest.mark.unit
@pytest.mark.parametrize("fence_id,code", FENCES, ids=[f[0] for f in FENCES])
def test_doc_fence_syntax(fence_id: str, code: str):
    """Every fence must be valid Python syntax."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        pytest.fail(f"{fence_id}: SyntaxError: {e}")


@pytest.mark.unit
@pytest.mark.parametrize(
    "fence_id,code",
    [
        (fid, code)
        for fid, code in FENCES
        if fid not in FRAGMENT_ALLOWLIST and _is_self_contained(code)
    ],
    ids=[
        fid
        for fid, code in FENCES
        if fid not in FRAGMENT_ALLOWLIST and _is_self_contained(code)
    ],
)
def test_doc_fence_runs(fence_id: str, code: str):
    """Self-contained fences must execute (scaled down unless FULL=1)."""
    if fence_id in HEAVY_ALLOWLIST and os.environ.get("AMBER_DOC_FENCE_FULL", "").strip() not in (
        "1",
        "true",
        "yes",
    ):
        # Still run scaled version for heavy fences
        pass
    scaled = _scale_for_ci(code)
    # Optional advanced deps: bayesian/smac may be missing on minimal installs
    if "bayesian_optimization" in scaled or "smac_batch_calibrate" in scaled:
        pytest.importorskip("smac")
    if re.search(r"\b(?:import sbi|from sbi|sbi_batch_calibrate)\b", scaled):
        pytest.importorskip("sbi")
    if "networkx" in scaled or "nx." in scaled:
        pytest.importorskip("networkx")
    if re.search(r"^import agentpy\b", scaled, re.M):
        pytest.importorskip("agentpy")
    if "ambr.mesa" in scaled or re.search(r"\bimport mesa\b|\bfrom mesa\b", scaled):
        pytest.importorskip("mesa")
    _run_code(scaled)


@pytest.mark.unit
def test_fragment_allowlist_is_current():
    """Allowlist entries must refer to fences that still exist."""
    known = {fid for fid, _ in FENCES}
    stale = sorted(FRAGMENT_ALLOWLIST - known)
    # Allow paths we don't scan (sequences) without failing hard — only check scanned
    stale_scanned = [s for s in stale if s.split(":")[0] in DOC_PATHS]
    assert not stale_scanned, f"Stale FRAGMENT_ALLOWLIST entries: {stale_scanned}"
