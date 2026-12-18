#!/usr/bin/env python3
"""Write the notebooks of the case studies from their scripts.

examples/wealth_tails.ipynb and examples/epidemic_size.ipynb copy the
model code of examples/wealth_tails.py and examples/epidemic_size.py;
tests/test_case_studies.py checks that the copies match. After changing a
script, run::

    python docs/science/make_notebooks.py

The script needs nbformat (pip install nbformat).
"""

import ast
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
COLAB = "https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/{}"
DOCS = "https://ambr.readthedocs.io/en/latest/science/{}.html"


def source_of(path, *names):
    text = path.read_text()
    tree = ast.parse(text)
    lines = text.splitlines()
    out = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None) or (
                getattr(node.targets[0], "elts", None) and "S, I, R")
        if name in names:
            out.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    assert len(out) == len(names), (names, len(out))
    return "\n\n\n".join(out)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    # Fixed cell ids, so that writing a notebook again changes nothing.
    for index, cell in enumerate(cells):
        cell.id = f"{Path(name).stem}-{index}"
    nb.cells = cells
    nbf.write(nb, EXAMPLES / name)
    print("wrote", EXAMPLES / name)


# -- Wealth tails ------------------------------------------------------------------

wealth = EXAMPLES / "wealth_tails.py"
write("wealth_tails.ipynb", [
    md(f"""
# Why do wealth distributions grow fat tails?

[Open in Colab]({COLAB.format("wealth_tails.ipynb")}) ·
[Case study page]({DOCS.format("wealth_tails")})

In many countries a small share of the people own a large share of all
wealth, and among the richest, the number of people richer than $w$ falls
off like a power of $w$ (Pareto's law). Kinetic exchange models ask how little is needed to produce this:
agents meet in pairs and trade, and nothing else happens.

This notebook builds the model in AMBER, checks it against three known
results, and then measures **how long an economy whose agents save different
fractions of their wealth takes to settle, and at what inequality**.
"""),
    code("""
%pip install -q "ambr>=0.9.2"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

Each round, every agent is paired with a random partner. An agent with
saving rate $\\lambda$ keeps $\\lambda w$ of its wealth $w$ and puts the rest
in a pot; the pot is split at a uniformly random point $\\varepsilon$ between
the two. Wealth is conserved and starts at 1 for everyone.

The model updates every agent at once with array operations (`self.xp` is
NumPy on the CPU and CuPy on the GPU), and keeps several independent
economies in one agent table, so one run gives many samples.
"""),
    code(source_of(wealth, "WealthExchange", "shuffle_rows", "gini", "top_share")),
    md("""
## Check 1: with no saving, wealth is exponential

Random exchange of a conserved quantity gives the Boltzmann-Gibbs law
$P(w) = e^{-w}$, like energy in a gas, and a Gini coefficient of exactly 1/2
(Drăgulescu and Yakovenko 2000).
"""),
    code("""
results = WealthExchange({"n": 100_000, "saving": "none", "steps": 300, "records": 0,
                          "seed": 1, "show_progress": False}).run()
wealth = results.agents["wealth"].to_numpy()
print(f"Gini coefficient: {gini(wealth)[0]:.3f} (theory 0.5)")

grid = np.linspace(0, 6, 200)
plt.hist(wealth, bins=np.linspace(0, 6, 31), density=True, alpha=0.4, label="simulation")
plt.plot(grid, np.exp(-grid), label="$e^{-w}$")
plt.xlabel("wealth"); plt.legend(); plt.show()
"""),
    md("""
## Check 2: equal saving gives a gamma law

When everyone saves the same fraction $\\lambda$ (Chakraborti and Chakrabarti
2000), the law is close to a gamma distribution of shape
$n = 1 + 3\\lambda / (1 - \\lambda)$ (Patriarca, Chakraborti and Kaski 2004),
whose Gini coefficient is $\\Gamma(n + 1/2) / (\\Gamma(n + 1)\\sqrt{\\pi})$. Saving makes
the economy *more* equal.
"""),
    code(source_of(wealth, "gamma_shape", "gamma_gini")),
    code("""
for lam in (0.2, 0.5, 0.8):
    run = WealthExchange({"n": 100_000, "saving": "fixed", "lam": lam, "steps": 300,
                          "records": 0, "seed": 1, "show_progress": False}).run()
    simulated = gini(run.agents["wealth"].to_numpy())[0]
    print(f"lambda = {lam}: Gini {simulated:.3f}, gamma law {gamma_gini(gamma_shape(lam)):.3f}")
"""),
    md("""
## Different saving rates: a Pareto tail

Now give each agent its own saving rate, uniform between 0 and 1. Chatterjee,
Chakrabarti and Manna (2004) found that the richest agents then follow a
Pareto law with exponent 1. The reason is the equation for an agent's mean
wealth $m$: it keeps $\\lambda m$ and gets back half the pot on average, so
per round

$$m \\leftarrow m + \\tfrac{1}{2}\\left(c - (1 - \\lambda) m\\right),$$

where $c$ is the mean of $(1 - \\lambda) w$ over all agents. The agent
settles at $m = c / (1 - \\lambda)$ (reviewed by Chatterjee and Chakrabarti
2007), and since $1 - \\lambda$ is uniform, the share of agents whose settled
mean wealth exceeds $w$ is $c / w$ for $w \\ge c$: a Pareto law with
exponent 1.
"""),
    code("""
results = WealthExchange({"n": 200_000, "saving": "random", "steps": 1_000, "records": 0,
                          "seed": 2, "show_progress": False}).run()
wealth = results.agents["wealth"].to_numpy()
saving = results.agents["saving"].to_numpy()
c = ((1 - saving) * wealth).mean()

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
inverse = 1 / (1 - saving)
bins = np.geomspace(1, inverse.max(), 20)
which = np.digitize(inverse, bins)
keep = [b for b in np.unique(which) if (which == b).sum() >= 20]
left.loglog([inverse[which == b].mean() for b in keep],
            [wealth[which == b].mean() for b in keep], "o", label="simulation")
left.loglog(bins, c * bins, "--", label="$c / (1 - \\\\lambda)$")
left.set_xlabel("$1 / (1 - \\\\lambda)$"); left.set_ylabel("mean wealth"); left.legend()

ranked = np.sort(wealth)
right.loglog(ranked, 1 - np.arange(ranked.size) / ranked.size, label="simulation")
right.loglog(ranked[ranked > 1], c / ranked[ranked > 1], "--", label="$c / w$")
right.set_xlabel("wealth $w$"); right.set_ylabel("share richer than $w$"); right.legend()
plt.show()
"""),
    md("""
The thriftiest agents sit below the dashed line: an agent with saving rate
$\\lambda$ needs a few times $2 / (1 - \\lambda)$ rounds to reach its level, and
1,000 rounds are not enough for those with $1 / (1 - \\lambda)$ above a few
hundred. In the meantime its wealth grows by about $c/2$ per round.

## How long settling takes

That delay matters, because $1 / (1 - \\lambda)$ has no finite mean when
$\\lambda$ is uniform: there are always thriftier agents still absorbing
wealth. The mean-field equation can be iterated for an endless economy
(`continuum` gives quadrature points), and `settled_top1` gives the share of
the richest 1% once every agent of a finite economy has reached its level.
The simulation runs 100 economies of 200 agents at once, and one economy of
20,000 agents.
"""),
    code(source_of(wealth, "mean_field", "continuum", "settled_top1")),
    code("""
steps = 10_000
marks = np.unique(np.round(np.geomspace(1, steps, 30))).astype(int)
x, weights = continuum()
endless = mean_field(x, steps, weights, marks)

for size, count in ((200, 100), (20_000, 1)):
    results = WealthExchange({"n": size, "economies": count, "saving": "random",
                              "steps": steps, "records": 30, "seed": 3,
                              "show_progress": False}).run()
    log = results.model.drop_nulls("top1")
    line, = plt.semilogx(log["t"], log["top1"], label=f"{count} economies of {size:,}")
    saving = results.agents["saving"].to_numpy().reshape(count, size)
    settled = np.mean([settled_top1(1 - s) for s in saving])
    plt.plot([steps * 1.6], [settled], "<", color=line.get_color())
plt.semilogx(list(endless), [v["top1"] for v in endless.values()], "k--",
             label="mean field, endless economy")
plt.xlabel("rounds of trade"); plt.ylabel("share of the richest 1%"); plt.legend()
plt.show()
"""),
    md("""
The share of the richest 1% keeps rising, and the mean field predicts it.
In an endless economy it never stops: $c$, the wealth of an agent who saves
nothing, falls roughly like $1/\\ln t$. A finite economy settles once its
thriftiest agents have caught up. Its thriftiest agent has $1 - \\lambda$ of
about $1/N$, so this takes many times $N$ rounds: the economies of 200 agents
reach their settled level (the triangle) within 10,000 rounds, while the
economy of 20,000 agents is still well below its own. The level at which an
economy settles grows with its number of agents, so the inequality at which a
simulation "settles" depends on how many agents were simulated.

## Going bigger

The case study page runs the same model with 10,000,000 agents for 10,000
rounds and economies of up to 1,000,000 agents for 100,000 rounds. On a
machine with an NVIDIA GPU and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = WealthExchange({"n": 10_000_000, "saving": "random", "steps": 100, "records": 5,
                          "seed": 4, "show_progress": False})
    print(big.gpu().run().model.drop_nulls("top1"))
else:
    print("No GPU here: run `python examples/wealth_tails.py --gpu` on a machine with one.")
"""),
])


# -- Epidemic size -----------------------------------------------------------------

epidemic = EXAMPLES / "epidemic_size.py"
write("epidemic_size.ipynb", [
    md(f"""
# How big does an epidemic get?

[Open in Colab]({COLAB.format("epidemic_size.ipynb")}) ·
[Case study page]({DOCS.format("epidemic_size")})

One infected person arrives in a town. This notebook asks whether an
outbreak follows, how many people it reaches, and how that depends on the
size of the town and on how differently people behave.

It simulates thousands of towns at once in one AMBER model,
checks the classical answers of stochastic epidemic theory, and then shows
how variation in people's activity lowers both the final size and the herd
immunity threshold.
"""),
    code("""
%pip install -q "ambr>=0.9.2"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

Each infected person is infectious for one generation and then recovers. In
each generation a susceptible person with activity $a$ escapes infection with
probability $\\exp(-\\beta a A / N)$, where $A$ is the summed activity of the
infectious people in the town and $N$ its size. With equal activities this
is the Reed-Frost chain-binomial model. Every agent carries the number of its
town, so the infection pressure of all towns is one `bincount`.
"""),
    code(source_of(epidemic, "S, I, R", "EpidemicTowns", "final_sizes")),
    md("""
## Fizzle or flare

With $R_0 = 2$, start one case in each of 2,000 towns of 2,000 people.
"""),
    code("""
towns, size = 2_000, 2_000
results = EpidemicTowns({"towns": towns, "town_size": size, "r0": 2.0, "steps": 200,
                         "seed": 1, "show_progress": False}).run()
sizes = final_sizes(results, towns)
plt.hist(sizes / size, bins=np.linspace(0, 1, 51), log=True)
plt.xlabel("share of the town ever infected"); plt.ylabel("towns"); plt.show()
"""),
    md("""
With $R_0 = 2$, outbreaks either die out after a handful of cases or infect
about 80% of the town. Theory says why. A large outbreak infects a
fraction $z$ solving $z = 1 - e^{-R_0 z}$. Early on, each case infects a
Poisson number of others with mean $R_0$, and the chance that this
branching process dies out, $q$, solves $q = e^{R_0 (q - 1)}$: the same
equation with $q = 1 - z$. So **the probability of a large outbreak equals
its size**, $z$. The probability that the outbreak dies out after $k$ cases
in all is the Borel probability $e^{-R_0 k} (R_0 k)^{k-1} / k!$; summed over
all $k$, these give $1 - z$.
"""),
    code(source_of(epidemic, "final_size", "borel", "bisect")),
    code("""
z = final_size(2.0)
large = sizes > z * size / 2
print(f"z = {z:.3f}")
print(f"share of towns with a large outbreak: {large.mean():.3f}")
print(f"share infected in a large outbreak:   {sizes[large].mean() / size:.3f}")
for k in range(1, 5):
    print(f"towns with {k} case(s) in all: {(sizes == k).mean():.4f}  Borel {borel(k, 2.0):.4f}")
"""),
    md("""
## People differ

Now give each person an activity drawn from a gamma law with mean 1 and
shape $k$ (variation $\\mathrm{CV}^2 = 1/k$). Active people both catch and
pass on the infection more, so they are infected first, and the people left
are the less active ones. With $R_0$ held fixed, the final size falls, and so
does the herd immunity threshold, the share infected when the reproduction
number falls to 1: from $1 - 1/R_0$ to $1 - R_0^{-k/(k+2)}$ (Montalbán,
Corder and Gomes 2022).

The model records `r_next`, the effective reproduction number: the largest
eigenvalue of the next-generation matrix over the people still susceptible.
"""),
    code(source_of(epidemic, "herd_immunity", "herd_crossing")),
    code("""
size = 500_000
for shape in (0.0, 2.0, 1.0, 0.5):
    results = EpidemicTowns({"towns": 1, "town_size": size, "r0": 2.0, "shape": shape,
                             "seeds": 50, "steps": 200, "seed": 4,
                             "show_progress": False}).run()
    log = results.model.drop_nulls("r_next")
    herd = herd_crossing(log["touched"].to_numpy(), log["r_next"].to_numpy())
    final = final_sizes(results, 1)[0] / size
    print(f"k = {shape or 'inf'}: final {final:.3f} (theory {final_size(2.0, shape):.3f}), "
          f"herd immunity {herd:.3f} (theory {herd_immunity(2.0, shape):.3f})")
"""),
    md("""
## Going bigger

The case study page runs 10,000,000 agents per model: up to 100,000 towns at
once, and single towns of 10,000,000 people. On a machine with an NVIDIA GPU
and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = EpidemicTowns({"towns": 1, "town_size": 10_000_000, "r0": 2.0, "shape": 1.0,
                         "seeds": 1_000, "steps": 200, "seed": 4, "show_progress": False})
    print(final_sizes(big.gpu().run(), 1)[0] / 10_000_000)
else:
    print("No GPU here: run `python examples/epidemic_size.py --gpu` on a machine with one.")
"""),
])
