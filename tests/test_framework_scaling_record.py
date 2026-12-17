"""The framework scaling figure and the text around it quote the 0.9.2 record."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
RECORD = json.loads((RESULTS / "framework_scaling_0_9_2.json").read_text())
EARLIER = json.loads((RESULTS / "framework_scaling_fix11.json").read_text())
PEERS = ("Mesa", "AgentPy", "Melodie", "SimPy", "mesa-frames", "Agents.jl", "FLAME GPU 2")
PYTHON_PEERS = ("AgentPy", "Melodie", "Mesa", "SimPy")
WORKLOADS = ("wealth", "walk", "sir", "schelling")


def _medians(report):
    return {(c["workload"], c["implementation"], c["agents"]): median(c["samples"])
            for c in report["timing_cells"] if c["status"] == "complete"}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _section() -> str:
    readme = (ROOT / "benchmarks/README.md").read_text(encoding="utf-8")
    start = readme.index("### Matched-rule framework scaling")
    return _flat(readme[start:readme.index("### AMBER 0.6.0 automatic batching")])


def test_the_figures_point_at_the_record():
    svg = "benchmarks/results/framework_scaling_0_9_2.svg"
    assert (ROOT / svg).is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"https://raw.githubusercontent.com/a11to1n3/AMBER/main/{svg}" in readme
    assert "framework_scaling_fix11.svg" not in readme
    docs = (ROOT / "docs/benchmarks.rst").read_text(encoding="utf-8")
    assert f".. figure:: ../{svg}" in docs


def test_every_port_passed_its_gate_before_timing():
    gates = RECORD["gates"]
    assert gates["AMBER modes"] == "ALL_MODE_AGREEMENT_CHECKS_PASSED 1007"
    assert {peer: gates[peer] for peer in PEERS} == {
        peer: {"cases": 1007, "passed": 1007} for peer in PEERS}
    assert RECORD["package"] == "ambr==0.9.2"
    assert RECORD["setup_freeze_diffs_bytes"] == {"amber-pip-freeze.diff": 0, "peers-pip-freeze.diff": 0}
    assert all(job["exit_code"] == 0 for job in RECORD["jobs"])


def test_the_cell_counts_are_the_record():
    cells = RECORD["timing_cells"]
    status = Counter(c["status"] for c in cells)
    assert len(cells) == 200 and RECORD["completed_timing_cells"] == status["complete"]
    assert dict(status) == {"complete": 172, "budget_exceeded": 22, "skipped_after_stop": 6}
    assert all(len(c["samples"]) == RECORD["retained_runs"] == 5
               for c in cells if c["status"] == "complete")
    section = _section()
    assert ("A 600-second guard stopped 22 of 200 cells. Six larger cells were skipped after a stop. "
            "The other 172 cells have a median, a minimum, and a maximum.") in section
    status = Counter(c["status"] for c in EARLIER["timing_cells"])
    assert (status["budget_exceeded"], status["skipped_after_stop"]) == (19, 5)
    assert "A 600-second guard stopped 19 of 200 cells, and five larger cells were skipped" in section


def test_the_quoted_comparisons_follow_from_the_record():
    times = _medians(RECORD)
    sizes = sorted({n for (_, _, n) in times})
    for workload in WORKLOADS:
        for n in sizes:
            fastest = min((t, impl) for (w, impl, m), t in times.items() if (w, m) == (workload, n))[1]
            assert fastest == ("Agents.jl" if n <= 10_000 else "AMBER GPU"), (workload, n)
    both = [(w, n) for (w, impl, n) in times
            if impl == "Agents.jl" and (w, "AMBER vectorized CPU", n) in times]
    faster = [k for k in both if times[(k[0], "Agents.jl", k[1])] < times[(k[0], "AMBER vectorized CPU", k[1])]]
    gpu = {w: times[(w, "Mesa", 1_000_000)] / times[(w, "AMBER GPU", 1_000_000)]
           for w in ("wealth", "walk", "schelling")}
    assert ("sir", "Mesa", 1_000_000) not in times
    loop = [times[(w, "AMBER oop CPU", n)] / times[(w, "Mesa", n)]
            for (w, impl, n) in times if impl == "Mesa" and (w, "AMBER oop CPU", n) in times]
    earlier = _medians(EARLIER)
    hosts = [times[k] / earlier[k] for k in times if k[1] in PYTHON_PEERS and k in earlier]
    section = _section()
    for quoted in (
        f"It was faster than AMBER's vectorized CPU mode in {len(faster)} of the {len(both)} cases",
        f"it ran {gpu['wealth']:,.0f} times faster than Mesa on wealth transfer, "
        f"{gpu['walk']:,.0f} times on the random walk, and {gpu['schelling']:,.0f} times on Schelling",
        f"AMBER's loop CPU mode took {min(loop):.2f} to {max(loop):.2f} times as long as Mesa",
        f"took {min(hosts):.1f} to {max(hosts):.1f} times as long in the 0.9.2 record",
        "With 1,000 and 10,000 agents, Agents.jl was the fastest on all four workloads.",
        "From 100,000 agents, AMBER on the GPU was the fastest on all four workloads.",
    ):
        assert quoted in section, quoted
    claim = ("Agents.jl was the fastest with 1,000 and 10,000 agents; from 100,000 agents "
             "AMBER on the GPU was the fastest on all four workloads.")
    assert claim in _flat((ROOT / "README.md").read_text(encoding="utf-8"))
    assert claim in _flat((ROOT / "docs/benchmarks.rst").read_text(encoding="utf-8"))


def test_the_text_names_the_record_host_and_versions():
    section = _section()
    machine = RECORD["machine"]
    assert machine["cpu"] == "AMD EPYC 7K62 48-Core Processor"
    assert machine["gpu"].startswith("NVIDIA GeForce RTX 5090, 595.112.07,")
    assert "400.00 W" in machine["gpu"]
    assert "NVIDIA RTX 5090 (driver 595.112.07, power limit 400 W) and an AMD EPYC 7K62" in section
    versions = {peer: RECORD["peer_versions"][peer] for peer in PEERS}
    assert versions == {"Mesa": ["3.5.1"], "AgentPy": ["0.1.5"], "Melodie": ["1.1.1"],
                        "SimPy": ["4.1.2"], "mesa-frames": ["0.1.0a0"], "Agents.jl": ["7.0.3"],
                        "FLAME GPU 2": ["2.0.0rc4+cuda130"]}
    for text in ("AgentPy 0.1.5", "Agents.jl 7.0.3", "pyflamegpu 2.0.0rc4", "Melodie 1.1.1",
                 "Mesa 3.5.1", "mesa-frames 0.1.0a0", "SimPy 4.1.2", RECORD["wheel_sha256"],
                 *RECORD["git_heads"].values()):
        assert text in section, text
