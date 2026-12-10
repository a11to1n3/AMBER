"""Plot the Mesa-style agent-code benchmark (``run_mesa_style.py``)."""

import argparse
from io import StringIO
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter


DATA = Path(__file__).resolve().parent / "results" / "mesa_style.json"
WORKLOADS = (
    ("decay", "Own-field rule"),
    ("exchange", "Random-partner exchange"),
)
SERIES = (
    ("amber-gpu", "AMBER GPU", "#00659C", "o", "-"),
    ("amber", "AMBER", "#00659C", "s", "--"),
    ("amber-loop", "AMBER, auto_batch=False", "#00659C", "^", ":"),
    ("mesa", "Mesa", "#287697", "P", "--"),
)
LABELS = {1_000: "1k", 10_000: "10k", 100_000: "100k", 1_000_000: "1M", 10_000_000: "10M"}


def plot(report):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.hashsalt": "ambr-mesa-style",
    })
    populations = report["protocol"]["agents"]
    cells = {(row["workload"], row["lane"], row["n"]): row for row in report["cells"]}
    lanes = {row["lane"] for row in report["cells"]}
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(7.5, 3.2), layout="constrained")
    for panel, (axis, (workload, label)) in enumerate(zip(axes, WORKLOADS)):
        axis.text(0, 1.03, f"({chr(97 + panel)}) {label}", transform=axis.transAxes,
                  fontweight="bold", ha="left", va="bottom")
        for key, name, color, marker, line in SERIES:
            if key not in lanes:
                continue
            xs, centers, lower, upper = [], [], [], []
            for population in populations:
                row = cells.get((workload, key, population))
                if row is None or row["status"] != "complete":
                    break
                xs.append(population)
                centers.append(row["median_s"])
                lower.append(row["median_s"] - row["minimum_s"])
                upper.append(row["maximum_s"] - row["median_s"])
            if not xs:
                continue
            amber = key.startswith("amber")
            axis.errorbar(xs, centers, yerr=[lower, upper], label=name, color=color, marker=marker,
                          markersize=4.4 if amber else 3.7,
                          markerfacecolor=color if amber else "white", markeredgewidth=0.85,
                          linestyle=line, linewidth=1.65 if amber else 0.95,
                          elinewidth=0.65, capsize=1.15, zorder=4 if amber else 3)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(min(populations) * 0.76, max(populations) * 1.3)
        axis.set_ylim(0.001, 1_000)
        axis.xaxis.set_major_locator(FixedLocator(populations))
        axis.set_xticklabels([LABELS.get(n, f"{n:,}") for n in populations])
        axis.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10, 100, 1_000]))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.yaxis.set_minor_locator(NullLocator())
        axis.grid(which="major", color="#DDDDDD", linewidth=0.45)
        axis.tick_params(length=3, width=0.65)
        axis.set_xlabel("Agents")
        if panel == 0:
            axis.set_ylabel("End-to-end time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False,
                  fontsize=8, handlelength=2.3, columnspacing=1.25)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.data.with_suffix(".svg")
    figure = plot(json.loads(args.data.read_text()))
    with StringIO() as svg:
        figure.savefig(svg, format="svg", metadata={"Date": None})
        output.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n")
    plt.close(figure)


if __name__ == "__main__":
    main()
