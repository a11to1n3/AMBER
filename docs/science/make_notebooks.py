#!/usr/bin/env python3
"""Write the notebooks of the case studies from their scripts.

The notebooks copy the model code of the scripts of the same name in
``examples``; tests/test_case_studies.py checks that the copies match. After changing a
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
            # A line such as ``S, I, R = 0, 1, 2`` has the name "S, I, R".
            target = node.targets[0]
            name = ", ".join(part.id for part in getattr(target, "elts", [target]))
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
%pip install -q "ambr>=0.10.0"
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
%pip install -q "ambr>=0.10.0"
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


# -- Lynx cycles -------------------------------------------------------------------

lynx = EXAMPLES / "lynx_cycles.py"
write("lynx_cycles.ipynb", [
    md(f"""
# Can chance alone drive the lynx cycle?

[Open in Colab]({COLAB.format("lynx_cycles.ipynb")}) ·
[Case study page]({DOCS.format("lynx_cycles")})

The number of lynx trapped in the Mackenzie River district of Canada rose and
fell about every ten years from 1821 to 1934. The simplest equations for a
predator, a prey and limited room settle down instead. McKane and Newman
(2005) showed that the same rules, played out by individuals, keep cycling by
chance.

This notebook simulates their model in AMBER, checks the size of the cycles
against theory, and then compares **how large the cycles are, and how long they
keep their rhythm**, with the lynx. It runs in a few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
from ambr.gpu import to_host
"""),
    md("""
## The lynx

One number per year, as in the data set `lynx` of R (Elton and Nicholson 1942).
"""),
    code(source_of(lynx, "LYNX")),
    code("""
plt.figure(figsize=(9, 3))
plt.semilogy(np.arange(1821, 1935), LYNX, "o-", ms=3)
plt.xlabel("year"); plt.ylabel("lynx trapped"); plt.show()
"""),
    md("""
## The model

A patch has $n$ places, each empty or taken by one prey or one predator. In
every step the places meet in random pairs. A prey next to an empty place may
fill it with offspring, and a predator may eat the prey it meets and put its
own offspring in its place. Then predators die at random. Every place is one
agent, and one model holds many separate patches.
"""),
    code(source_of(lynx, "EMPTY, PREY, PREDATOR", "RATES", "PredatorPrey", "series")),
    md("""
## The equations settle, a patch does not

`average_step` is one step of the model in a patch without end, where chance
averages out.
"""),
    code(source_of(lynx, "average_step", "balance")),
    code("""
n, steps = 3_200, 3_000
model = PredatorPrey({"n": n, "patches": 20, "steps": steps, "predators": 0.2, "prey": 0.2,
                      "seed": 1, "show_progress": False})
model.run()
share = series(model)[0] / n

shares, line = np.array([0.2, 0.2]), [0.2]
for _ in range(steps):
    shares = average_step(shares)
    line.append(shares[0])

time = np.arange(0, steps + 1, 10) / 10
plt.figure(figsize=(9, 3))
plt.plot(time, share[:, 0], label="one patch")
plt.plot(time, share.mean(axis=1), lw=3, alpha=0.6, label="mean of 20 patches")
plt.plot(time, line[::10], "k--", lw=1, label="averaged equations")
plt.xlabel("time"); plt.ylabel("share of predators"); plt.legend(); plt.show()
"""),
    md("""
## How large are the cycles?

Every step pushes a patch a little away from the balance, and the balance pulls
it back in a spiral. `spread` adds up these pushes for large patches: the
standard deviation of the number of predators falls like $1/\\sqrt{n}$.
"""),
    code(source_of(lynx, "slope", "step_noise", "spread")),
    code("""
for n in (400, 800, 3_200):
    model = PredatorPrey({"n": n, "patches": 60_000 // n, "steps": 4_000, "seed": 2,
                          "show_progress": False})
    model.run()
    predators, prey = series(model)[:, 100:]
    alive = np.minimum(predators, prey).min(axis=0) > 0
    kept = predators[:, alive]
    theory = math.sqrt(spread()[0, 0] / n) / balance()[0]
    print(f"{n:>5,} places: standard deviation / mean {kept.std() / kept.mean():.3f} "
          f"(theory {theory:.3f}), {np.sum(~alive)} of {alive.size} patches lost a species")
"""),
    md("""
## The test on the lynx

One cycle of the lynx took 9.6 years on average. One cycle of the equations takes
21.2 units of time, so a simulated "year" is 2.2 units, or 22 steps, and each
simulated record is cut to 114 years.

A cycle driven by chance slowly forgets when its peaks are due. To see how fast,
`rhythm` compares each record with itself one to five cycles later.
"""),
    code(source_of(lynx, "PERIOD", "autocorrelation", "rhythm")),
    code("""
model = PredatorPrey({"n": 1_600, "patches": 100, "every": 22, "steps": 22 * 164, "seed": 3,
                      "show_progress": False})
model.run()
records = series(model)[0, -114:]
real = LYNX[:, None]

print(f"standard deviation of log10: lynx {np.log10(LYNX).std():.3f}, "
      f"model {np.median(np.log10(records).std(axis=0)):.3f}")
print("correlation after 1 to 5 cycles")
print("  lynx         ", rhythm(real)[:, 0].round(2))
print("  model, median", np.median(rhythm(records), axis=1).round(2))
print("  records below the lynx", (rhythm(records) < rhythm(real)).mean(axis=1).round(2))

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
years = np.arange(1821, 1935)
left.plot(years, np.log10(LYNX) - np.log10(LYNX).mean(), "k", label="lynx")
left.plot(years, np.log10(records[:, 0]) - np.log10(records[:, 0]).mean(), label="model")
left.set_xlabel("year"); left.set_ylabel("log10, from its mean"); left.legend()
low, middle, high = np.quantile(autocorrelation(records), [0.05, 0.5, 0.95], axis=1)
right.fill_between(np.arange(58), low, high, alpha=0.3, label="middle 90% of the records")
right.plot(middle, label="median"); right.plot(autocorrelation(real), "k", label="lynx")
right.set_xlabel("years between"); right.set_ylabel("correlation with itself")
right.legend(); plt.show()
"""),
    md("""
The swings of the lynx are many times larger than the simulated ones, and their
rhythm lasts longer. Chance explains in this model why a cycle goes on, not why
the lynx catch varied 179-fold.

Would other rates do better? The theory answers without a simulation. In 1904
alone, 6,991 lynx were trapped, so take patches with that many predators and
try random rates of birth, death and hunting:
"""),
    code(source_of(lynx, "other_rates")),
    code("""
regularity, share, swing = other_rates(5_000)
sizes = swing / np.sqrt(LYNX.max() / share) / math.log(10)
print(f"{sizes.size:,} sets of rates with a cycle: standard deviation of log10 at most "
      f"{sizes.max():.3f}, lynx {np.log10(LYNX).std():.3f}")
"""),
    md("""
The case study page adds the rhythm of the cycles against theory and patches of up
to 100,000 places. With an NVIDIA GPU and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = PredatorPrey({"n": 100_000, "patches": 16, "steps": 2_000, "seed": 4,
                        "show_progress": False})
    big.gpu().run()
    kept = series(big)[0, 100:]
    print(kept.std() / kept.mean(), "theory", math.sqrt(spread()[0, 0] / 100_000) / balance()[0])
else:
    print("No GPU here: run `python examples/lynx_cycles.py --gpu` on a machine with one.")
"""),
])


# -- Market moods ------------------------------------------------------------------

market = EXAMPLES / "market_moods.py"
write("market_moods.ipynb", [
    md(f"""
# Why do wild days on the stock market come in clusters?

[Open in Colab]({COLAB.format("market_moods.ipynb")}) ·
[Case study page]({DOCS.format("market_moods")})

Large daily gains and losses are far more common than a bell curve allows, and
a wild day is followed by more wild days for months. One explanation needs no
news at all: traders copy the mood of other traders, so nervous and calm times
arise by themselves (Kirman 1993; Alfarano, Lux and Wagner 2005).

This notebook simulates such a market in AMBER with four numbers fitted to 100
years of daily returns. It then asks **whether the wild days cluster as in the
real market, and whether copying still matters in a market of many traders**. It
runs in a few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import io
import math
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
from ambr.gpu import to_host
"""),
    md("""
## The real market

Daily returns of the U.S. stock market above the interest rate since July 1926,
from the data library of Kenneth R. French.
"""),
    code(source_of(market, "DATA_URL", "load_returns", "autocorrelation")),
    code("""
try:
    date, returns = load_returns()
    returns = returns - returns.mean()
    print(f"{returns.size:,} days from {date[0]} to {date[-1]}")
except (OSError, zipfile.BadZipFile) as error:
    returns = None
    print("The data library did not answer:", error)

if returns is not None:
    size = np.abs(returns) / returns.std()
    for k in (3, 5):
        print(f"days beyond {k} standard deviations: {(size > k).mean():.3%} "
              f"(bell curve {math.erfc(k / math.sqrt(2)):.5%})")
    print("correlation of the sizes of two moves 1, 20 and 100 days apart:",
          autocorrelation(size, (1, 20, 100)).round(2))
    plt.figure(figsize=(9, 3))
    plt.plot(date // 10_000 + (date // 100 % 100 - 1) / 12, 100 * returns, lw=0.3)
    plt.xlabel("year"); plt.ylabel("daily return (%)"); plt.show()
"""),
    md("""
## The model

Each trader is calm or nervous. In every round a trader may take over the mood
of another trader met at random, and once in a while changes mood without being
asked. Calm traders keep the price in place and nervous ones push it around, so
the spread of a day's return is in proportion to the number of nervous traders
per calm trader.
"""),
    code(source_of(market, "CALM, NERVOUS", "TO_NERVOUS, TO_CALM, SPREAD, MEMORY", "Market",
                   "rules")),
    md("""
Four numbers are fitted: the pull to each mood, the spread of the returns, and how
many days the market remembers its mood. `rules` turns all but the spread into
chances per round. The case study page explains the fit. Here are 100 years of one
market of 1,000 traders:
"""),
    code("""
days = 25_000
model = Market({"markets": 4, "steps": days, "seed": 1, "show_progress": False, **rules(1_000)})
model.run()
simulated, nervous = np.stack(model.returns), np.stack(model.shares)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
years = np.arange(days) / 252
top.plot(years, 100 * simulated[:, 0], lw=0.3); top.set_ylabel("daily return (%)")
bottom.plot(years, nervous[:, 0], lw=0.6); bottom.set_ylabel("share of nervous traders")
bottom.set_xlabel("year of the simulation"); plt.show()
"""),
    md("""
No news reaches this market, and still it has calm years and wild months. Compare
it with the real one: how often large moves happen, on the left, and how long they
stay together, on the right. The left side was fitted, so it has to agree. The right
side is the test: the model keeps wild days together too tightly for months, and
forgets them sooner than the real record in the end.
"""),
    code("""
def curve(values, at):
    size = np.sort(np.abs(values) / values.std())
    return 1 - np.searchsorted(size, at) / size.size


at = np.geomspace(0.3, 20, 40)
lags = np.unique(np.geomspace(1, 400, 30).astype(int))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.loglog(at, curve(simulated.ravel(), at), label="model")
left.loglog(at, [math.erfc(x / math.sqrt(2)) for x in at], "--", label="bell curve")
for k, column in enumerate(simulated.T):
    right.semilogx(lags, autocorrelation(np.abs(column), lags), "C0", lw=0.8,
                   label="four simulated markets" if k == 0 else None)
if returns is not None:
    left.loglog(at, curve(returns, at), "k.", label="U.S. market")
    right.semilogx(lags, autocorrelation(np.abs(returns), lags), "k.", label="U.S. market")
left.set_ylim(1e-5, 1.5)
left.set_xlabel("size of the move (standard deviations)"); left.set_ylabel("share of days with more")
right.set_xlabel("days between two moves"); right.set_ylabel("correlation of their sizes")
left.legend(); right.legend(); plt.show()
"""),
    md("""
## Does copying matter in a large market?

Now let each trader copy as many others a day as above, and make the market
larger. The chance that two given traders meet falls, and with it the swings of
the mood: the standard deviation of the nervous share shrinks toward zero, and
the returns turn into a bell curve. The last row is a single market over 2,000 days,
so its numbers vary from seed to seed.
"""),
    code(source_of(market, "beta_sd")),
    code("""
for traders in (1_000, 10_000, 100_000):
    params = {**rules(1_000), "traders": traders}
    model = Market({"markets": 1_000_000 // traders // 10, "steps": 3_000, "seed": 2,
                    "show_progress": False, **params})
    model.run()
    returns_, shares = np.stack(model.returns)[1_000:], np.stack(model.shares)[1_000:]
    pull = traders / 1_000
    print(f"{traders:>7,} traders: nervous share varies by {shares.std():.3f} "
          f"(theory {beta_sd(TO_NERVOUS * pull, TO_CALM * pull):.3f}), "
          f"days beyond 4 standard deviations "
          f"{(np.abs(returns_) > 4 * returns_.std()).mean():.3%}")
"""),
    md("""
The mood keeps its swings and its pace only if traders in a larger market copy more
others, in proportion to its size. So this model fits the real market only if millions of
traders move like about a thousand who copy each other, for example because they
follow a small group of opinion leaders (Alfarano and Milaković 2009).

The case study page runs 400 markets as long as the real record, and markets of
up to 1,000,000 traders. With an NVIDIA GPU and CuPy, the same class runs on the
GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = Market({"markets": 400, "steps": 3_000, "seed": 3, "show_progress": False,
                  **rules(1_000)})
    big.gpu().run()
    shares = to_host(big.xp.stack(big.shares))[1_000:]  # after a warm-up
    print(shares.std(), "theory", beta_sd(TO_NERVOUS, TO_CALM))
else:
    print("No GPU here: run `python examples/market_moods.py --gpu` on a machine with one.")
"""),
])


# -- Measles -----------------------------------------------------------------------

measles = EXAMPLES / "measles_schools.py"
write("measles_schools.ipynb", [
    md(f"""
# Where would measles spread?

[Open in Colab]({COLAB.format("measles_schools.ipynb")}) ·
[Case study page]({DOCS.format("measles_schools")})

In the school year 2016-17, 3.1% of the pupils in the school records of Washington
State had an exemption from the measles vaccine. Spread evenly, they are few enough
for outbreaks to stay small if one case infects 15 others in a population without
immunity. But they were not spread evenly. This notebook puts the pupils of a county
into one AMBER agent table, school by school, and asks **what one case of measles
starts there**. Without a GPU it needs several minutes.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import ambr as am
"""),
    md("""
## The schools

One row per school (Washington State Department of Health): pupils, pupils with an
exemption from the measles vaccine, and pupils with neither a complete record of
vaccinations nor an exemption. The records do not say which vaccine the last group
lacks, and this notebook counts them as vaccinated against measles.
"""),
    code(source_of(measles, "S, I, R, V", "EFFICACY", "susceptible_share", "by_county")),
    code("""
DATA = Path("docs/science/data/wa_schools_2016_17.csv")
DATA_URL = "https://raw.githubusercontent.com/a11to1n3/AMBER/main/" + str(DATA)
schools = pl.read_csv(DATA if DATA.exists() else DATA_URL).sort("county", maintain_order=True)

counties = by_county(schools).with_columns(exempt_share=pl.col("exempt") / pl.col("pupils"))
print(counties.sort("pupils", descending=True).head(8))
print("state:", schools["exempt"].sum() / schools["pupils"].sum())
"""),
    md("""
Estimates of how many others one case of measles infects in a population without
immunity are often given as 12 to 18; this notebook takes 15. With two doses the vaccine
is 97% effective.
One case then infects on average $R = 15 s$ others, where $s$ is the share of
susceptible pupils.
"""),
    code("""
thurston, clark = (schools.filter(pl.col("county") == name) for name in ("Thurston", "Clark"))
for name, table in (("state", schools), ("Thurston County", thurston), ("Clark County", clark)):
    share = susceptible_share(table["pupils"].sum(), table["exempt"].sum())
    print(f"{name}: {share:.1%} susceptible, R = {15 * share:.2f}")

share = thurston["exempt"] / thurston["pupils"]
plt.hist(share, bins=30, weights=thurston["pupils"])
plt.xlabel("share of exempt pupils in the school"); plt.ylabel("pupils of Thurston County")
plt.show()
"""),
    md("""
## The model

An infected pupil infects others for one generation. Half of the contacts are in
the own school, and the other half anywhere in the county. With
`placement="even"` the same susceptible pupils are dealt out at random over the
schools of the county.
"""),
    code(source_of(measles, "MeaslesSchools", "outbreak_sizes")),
    md("""
## One case in Thurston County, 200 times

Every copy of the county is separate, so one run gives 200 outbreaks. From the county
average one case infects slightly less than one other.
"""),
    code("""
def run(table, copies, **params):
    model = MeaslesSchools({"schools": table, "copies": copies, "steps": 300, "seed": 1,
                            "show_progress": False, **params})
    return outbreak_sizes(model.run(), table, copies)[:, 0]


def report(name, found):
    error = found.std() / np.sqrt(found.size)
    print(f"{name:<8} mean {found.mean():5.0f} cases (standard error {error:.0f}), "
          f"20 or more in {(found >= 20).mean():.0%}")


sizes = {"even": run(thurston, 200, placement="even"), "schools": run(thurston, 200)}
for name, found in sizes.items():
    report(name, found)

bins = np.geomspace(1, 2_000, 25)
plt.hist([sizes["even"], sizes["schools"]], bins, label=["spread evenly", "in their real schools"])
plt.xscale("log"); plt.yscale("log")
plt.xlabel("cases"); plt.ylabel("outbreaks"); plt.legend(); plt.show()
"""),
    md("""
Most outbreaks stay small either way. The mean differs because in the real schools
some become large: the susceptible pupils share schools, so a case meets more of them
than the county average says.

## The same vaccinations, given in two ways

In Clark County, $R$ is above 1 even from the county average. Vaccinate 500 of its
4,104 exempt pupils before the case arrives: anywhere, or always in the school with
the largest share of exempt pupils.
"""),
    code(source_of(measles, "vaccinate")),
    code("""
report("none", run(clark, 100))
for how in ("random", "lowest"):
    report(how, run(vaccinate(clark, 500, how, np.random.default_rng(2)), 100))
"""),
    md("""
With 100 outbreaks these means are rough, as their standard errors show. A measles
outbreak in Clark County in 2018-19 ended at 71 cases after tests, quarantine and
vaccinations, and most of its infections happened in households and churches. The model
has none of these, so it does not estimate how that outbreak could have gone.

The case study page runs all 39 counties, 1,000 outbreaks in each, other values for the
number and the place of contacts, and compares the model with theory. With an NVIDIA GPU and CuPy, the same class runs on the
GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    state = MeaslesSchools({"schools": schools, "copies": 10, "steps": 300, "seed": 3,
                            "show_progress": False})
    found = outbreak_sizes(state.gpu().run(), schools, 10)
    print(f"{found.sum(axis=1).mean():,.0f} cases in the state from one case in every county")
else:
    print("No GPU here: run `python examples/measles_schools.py --gpu` on a machine with one.")
"""),
])


# -- Long ties ---------------------------------------------------------------------

ties = EXAMPLES / "long_ties.py"
write("long_ties.ipynb", [
    md(f"""
# Do long-distance ties help a new habit spread?

[Open in Colab]({COLAB.format("long_ties.ipynb")}) ·
[Case study page]({DOCS.format("long_ties")})

A rumour needs one contact to pass on, and long-distance ties carry it far. A new
habit often needs encouragement from two people one knows, and then long ties seem
useless, because two long ties rarely lead to the same person
(Centola and Macy 2007). Eckles, Mossel, Rahimian and Sen (2024) showed that a
small chance to adopt after a single contact turns this around.

This notebook simulates both kinds of networks in AMBER and measures **how small
that chance can be before the long ties lose**. It runs in a few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

$n$ people stand in a ring, and everyone knows both neighbours. In the *short*
network everyone also knows the people two steps away. In the *long* network
these ties go to random people instead. Someone with two adopting contacts
adopts in the next step, and someone with exactly one adopts with probability
$q$ in every step.
"""),
    code(source_of(ties, "NoisyContagion", "adoption_times", "short_time")),
    md("""
## One habit, three towns

With short ties the habit moves around the ring at a steady pace. With long ties
it starts slowly and then grows everywhere at once.
"""),
    code("""
def run(steps, **params):
    model = NoisyContagion({"steps": steps, "seed": 1, "show_progress": False, **params})
    return adoption_times(model.run(), params["n"])


n = 5_000
share = np.arange(1, n + 1) / n
plt.plot(run(n, n=n, network="short", q=0.02)[0], share, "k", label="short ties")
for q in (0.02, 0.002):
    plt.plot(run(int(60 / q), n=n, network="long", q=q)[0], share, label=f"long ties, q = {q}")
plt.xlabel("steps"); plt.ylabel("share who adopted"); plt.legend(); plt.show()
"""),
    md("""
## Where the long ties start to lose

Measure the time until everyone has adopted for several $q$ and compare it with
the short network, where the time is $(n - 2) / (2 (1 + q))$ steps.
"""),
    code("""
for n in (300, 1_000, 3_000):
    guess = math.log(n) / n
    ratios = []
    for factor in (0.5, 1.0, 2.0):
        q = factor * guess
        times = run(int(4 * (math.log(n) + 5) / q), n=n, towns=20, network="long", q=q)
        ratios.append(times[:, -1].mean() / short_time(n, q))
    print(f"n = {n:>5,}: time over long ties / time over short ties at q = 0.5, 1 and 2 "
          f"x log(n)/n:", np.round(ratios, 2))
"""),
    md("""
The two networks are about equally fast at $q = \\log(n) / n$. In a town of 3,000
people a single contact has to persuade in only about 3 of 1,000 steps for the
long ties to win, and the larger the town, the smaller the chance that is needed.

The case study page derives this law, runs towns of up to 10,000,000 people, and
treats a stricter version in which a single long tie never persuades. With an
NVIDIA GPU and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = NoisyContagion({"n": 1_000_000, "network": "long", "q": 0.02, "steps": 3_000,
                          "seed": 2, "show_progress": False})
    print(adoption_times(big.gpu().run(), 1_000_000)[0, -1], "steps for 1,000,000 people")
else:
    print("No GPU here: run `python examples/long_ties.py --gpu` on a machine with one.")
"""),
])


# -- School flu --------------------------------------------------------------------

flu = EXAMPLES / "school_flu.py"
write("school_flu.ipynb", [
    md(f"""
# Did a third of the boys escape the school flu of 1978?

[Open in Colab]({COLAB.format("school_flu.ipynb")}) ·
[Case study page]({DOCS.format("school_flu")})

In January 1978, 512 of the 763 boys of an English boarding school fell ill with
influenza within two weeks. The daily numbers of boys in bed are a classic example in
textbooks of epidemiology. Yet a disease that spreads this fast should have reached
nearly everyone.

This notebook simulates the school boy by boy in AMBER and **fits two explanations to
the data**: some boys were immune beforehand, or some caught the flu without falling
ill. It runs in a few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import gc
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The data

Boys in bed and convalescent on 22 January to 4 February 1978, read from the figure in
the *British Medical Journal* (1978).
"""),
    code(source_of(flu, "IN_BED", "CONVALESCENT", "ILL", "BOYS", "HOUSES", "DAYS", "EARLIEST")),
    md("""
## The textbook model

Everyone can catch the flu, and the boys in bed are the infectious ones. The best fit
follows the curve well and is wrong about the number of boys who fell ill.
"""),
    code(source_of(flu, "textbook")),
    code("""
fit_of_textbook = textbook()
plt.plot(IN_BED, "o", label="in bed")
plt.plot(fit_of_textbook["in_bed"], label="textbook model")
plt.xlabel("days after 22 January 1978"); plt.ylabel("boys"); plt.legend(); plt.show()
print(f"fell ill: {fit_of_textbook['ill']:.0f} in the textbook model, {ILL} in the school")
"""),
    md("""
## The school, boy by boy

One model holds many copies of the school, each with its own parameters. A boy who
catches the flu is infectious after a while, goes to bed, gets up as a convalescent,
and is well again.
"""),
    code(source_of(flu, "SchoolFlu", "run_schools")),
    md("""
## Fitting

Nobody knows the parameters. The fit draws them at random from wide ranges, simulates a
school for each set, keeps the schools closest to the data, and repeats this with
parameters close to the kept ones.
"""),
    code(source_of(flu, "COMMON", "EXPLANATIONS", "distance", "Prior", "fit")),
    code("""
fitted = {}
for explanation in ("immune", "silent"):
    prior, points, weights, gaps, log = fit(explanation, seed=1, device="cpu", keep=200,
                                            batch=500, rounds=2)
    table = prior.table(points)
    share = np.average(table[explanation], weights=weights)
    fitted[explanation] = points[np.argsort(gaps)[:30]], prior
    print(f"{explanation}: {share:.0%} of the boys, the closest school differs by {gaps.min():.0f} boys")
"""),
    md("""
Both explanations give about the same share, and the schools closest to the data look the
same. They differ in something that nobody counted: how many boys were infected.
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for axis, (explanation, (points, prior)) in zip(axes, fitted.items()):
    in_bed, _, ill, infected = run_schools(prior.table(points), seed=2)
    large = ill > 250
    axis.plot(in_bed[large].T, color="tab:blue", alpha=0.3)
    axis.plot(IN_BED, "ko")
    axis.set_title(f"{explanation}: {np.median(infected[large]):.0f} boys infected")
    axis.set_xlabel("days after 22 January 1978")
axes[0].set_ylabel("boys in bed"); plt.show()
"""),
    md("""
Blood samples help to decide. Another boarding school, Christ's Hospital, had an outbreak of the
same virus type in the next month, and the samples taken there show that 27 of 29 boys had
been infected, and 6 of these had not felt ill (Davies, Grilli and Smith 1984).

The case study page fits five explanations with two to three million simulated schools each
and checks the fit on made-up schools. With an NVIDIA GPU and CuPy, the same class runs
on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    points, prior = fitted["silent"]
    many = prior.table(np.repeat(points, 100, axis=0))
    print(len(many["R"]), "schools, boys who fell ill:", run_schools(many, seed=3, device="gpu")[2][:10])
else:
    print("No GPU here: run `python examples/school_flu.py --gpu` on a machine with one.")
"""),
])


# -- Cooperation -------------------------------------------------------------------

cooperation = EXAMPLES / "cooperation.py"
write("cooperation.ipynb", [
    md(f"""
# When do neighbours cooperate?

[Open in Colab]({COLAB.format("cooperation.ipynb")}) ·
[Case study page]({DOCS.format("cooperation")})

Cooperating helps the neighbours and costs oneself. Nowak and May (1992) let people on a
grid copy their most successful neighbour and found that cooperation survives in
changing patterns. Huberman and Glance (1993) replied that the patterns come from the
clock of the computer, and that cooperation is gone if people act one after the other.

This notebook repeats both simulations in AMBER and finds out **who was right**. It
runs in about a minute without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

Everyone meets the eight neighbours and oneself. A cooperator gets 1 from each
cooperator and a defector gets $T > 1$, the temptation to defect. Whoever acts then copies
the strategy with the highest score around. `at_once` is the share of the people who act at the same moment.
"""),
    code(source_of(cooperation, "Grid", "around")),
    code("""
def grid(temptation, rounds, at_once=1.0, size=141, **params):
    model = Grid({"temptation": temptation, "size": size, "at_once": at_once, "steps": round(rounds / at_once),
                  "seed": 1, "show_progress": False, **params}).cpu(mode="vectorized")
    model.run()
    return model


def show(axis, model, title):
    size = model.p.size
    axis.imshow(model.agents_df["cooperates"].to_numpy().reshape(size, size), cmap="Blues_r")
    axis.set_title(title); axis.set_xticks([]); axis.set_yticks([])


fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
show(axes[0], grid([1.9], 60, defectors=0.0), "one defector, all act at once")
show(axes[1], grid([1.9], 200), "random start, all at once")
show(axes[2], grid([1.9], 200, at_once=0.5), "random start, half at once")
plt.show()
"""),
    md("""
Cooperators are white. With $T = 1.9$, cooperation survives as long as everyone acts at
the same moment, and is gone if only half of the people do. This agrees with Huberman and
Glance, who started from a single defector.

## Other temptations

Between 1 and 2.25 only 15 ranges of $T$ can give different results, because the scores are whole numbers and multiples of $T$. The next cell runs one
$T$ from each range.
"""),
    code(source_of(cooperation, "RATIOS", "TEMPTATIONS")),
    code("""
for at_once in (1.0, 0.5, 0.1):
    share = np.array(grid(TEMPTATIONS, 200, at_once=at_once).share)[-50:].mean(axis=0)
    plt.plot(TEMPTATIONS, share, "o-", label=f"{at_once:.0%} act at once")
plt.xlabel("temptation T"); plt.ylabel("share of cooperators"); plt.legend(); plt.show()
"""),
    md("""
Below $T = 1.8$ cooperation survives from this start with 10% defectors, also if only one in ten people acts at once, as Nowak, Bonhoeffer and May (1994) answered. Between 1.8 and 2, where the
best-known patterns appear, it needs the clock.

## Copying by chance

On real networks people differ in their number of neighbours. Allen and others (2017)
proved for which benefit a single cooperator spreads better than by chance, if people
copy a random neighbour and successful ones a little more often.
"""),
    code(source_of(cooperation, "networks", "critical_benefit")),
    code("""
for name, network in networks().items():
    benefit, _ = critical_benefit(network)
    print(f"{name:<12} {len(network)} people with {network.sum(axis=1).mean():.1f} neighbours: "
          + (f"benefit above {benefit:.1f} times the cost" if math.isfinite(benefit) else "never"))
"""),
    md("""
The case study page checks these numbers with a million copies of each network. With
an NVIDIA GPU and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = Grid({"temptation": [1.7, 1.9], "size": 2_000, "steps": 200, "seed": 1, "show_progress": False})
    big.gpu().run()
    print("8,000,000 people, share of cooperators:", big.share[-1])
else:
    print("No GPU here: run `python examples/cooperation.py --gpu` on a machine with one.")
"""),
])


# -- Opinion groups ----------------------------------------------------------------

opinions = EXAMPLES / "opinion_groups.py"
write("opinion_groups.ipynb", [
    md(f"""
# How do opinions split into groups?

[Open in Colab]({COLAB.format("opinion_groups.ipynb")}) ·
[Case study page]({DOCS.format("opinion_groups")})

Two people who meet move to the middle of their opinions, but only if they do not
differ too much. Everyone compromises, and yet the population can end in groups that no
longer talk to each other (Deffuant and others 2000).

This notebook simulates the model in AMBER, compares it with the equations for an
endless population, and shows **what a simulation with too few people misses**. It runs
in a few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import math

import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

An opinion is a number between 0 and 1. Two people compromise if their opinions differ
by less than the tolerance.
"""),
    code(source_of(opinions, "Opinions", "groups")),
    code("""
def simulate(n, tolerance, time, **params):
    model = Opinions({"n": n, "tolerance": tolerance, "dt": 0.1, "steps": round(time / 0.1),
                      "seed": 1, "show_progress": False, **params})
    return model.run().agents["opinion"].to_numpy()


fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for axis, tolerance in zip(axes, (0.4, 0.25, 0.15)):
    picture = [np.histogram(simulate(20_000, tolerance, time), 100, (0, 1))[0]
               for time in range(1, 61, 4)]
    axis.imshow(np.log10(1 + np.array(picture)), aspect="auto", extent=(0, 1, 60, 0))
    axis.set_title(f"tolerance {tolerance}"); axis.set_xlabel("opinion")
axes[0].set_ylabel("meetings per person"); plt.show()
"""),
    md("""
## The groups that small simulations miss

The equation of Ben-Naim, Krapivsky and Redner (2003) describes the model for an endless
number of people. It finds large groups and, at the extremes and between them, tiny ones.
"""),
    code(source_of(opinions, "endless")),
    code("""
tolerance = 0.25
print("endless:   ", [(round(middle, 3), f"{share:.2%}") for middle, share, _ in
                       endless(tolerance, 180, cells_per_tolerance=100)])
for n in (1_000, 100_000):
    found = groups(simulate(n, tolerance, 180), tolerance)
    print(f"{n:>7,} people:", [(round(middle, 3), f"{share:.2%}") for middle, share, _ in found])
"""),
    md("""
Both extremes keep a group of about one in 6,500 people. A
simulation with 1,000 people mostly ends without any of them.

## Changing one's mind at random

If people now and then take up any opinion at random, the groups become blurred, and
above a certain rate they dissolve. If the opinions form a circle, theory puts this rate at 0.576
times the tolerance at most.
"""),
    code("""
for restless in (0.1, 0.4, 0.8):
    opinion = simulate(20_000, 0.15, 300, restless=restless * 0.15)
    plt.hist(opinion, 60, range=(0, 1), histtype="step", label=f"rate {restless} x tolerance")
plt.xlabel("opinion"); plt.ylabel("people"); plt.legend(); plt.show()
"""),
    md("""
The gentle bumps that remain at the highest rate come from the two ends of the range,
where people can only move inwards.

The case study page runs 10,000,000 people for 41 tolerances. With an NVIDIA GPU and
CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = Opinions({"n": 10_000_000, "tolerance": 0.25, "dt": 0.1, "steps": 1_800, "seed": 1,
                    "show_progress": False})
    print(groups(big.gpu().run().agents["opinion"].to_numpy(), 0.25))
else:
    print("No GPU here: run `python examples/opinion_groups.py --gpu` on a machine with one.")
"""),
])


# -- Flocking ----------------------------------------------------------------------

flocking = EXAMPLES / "flocking.py"
write("flocking.ipynb", [
    md(f"""
# Does a flock form gradually or all at once?

[Open in Colab]({COLAB.format("flocking.ipynb")}) ·
[Case study page]({DOCS.format("flocking")})

Birds turn to the mean heading of the birds around them, with an error. Vicsek and others
(1995) found that order grows gradually as the errors shrink. Grégoire and Chaté (2004)
found a sudden jump. The answer depends on the kind of error and on the number of birds.

This notebook simulates small flocks in AMBER with **two kinds of errors**. It runs in a
few minutes without a GPU.
"""),
    code("""
%pip install -q "ambr>=0.10.0"
"""),
    code("""
import matplotlib.pyplot as plt
import numpy as np

import ambr as am
"""),
    md("""
## The model

A bird with an error in *steering* knows the mean heading and misses it. A bird with an
error in *perception* misjudges all headings it sees in the same direction. `noise` is the
size of the error, from 0 to 1, with one flock for each value.
"""),
    code(source_of(flocking, "Flock")),
    code("""
def order(noise, steps=1_500, **params):
    model = Flock({"noise": list(noise), "steps": steps, "seed": 1, "show_progress": False,
                   **params}).cpu(mode="vectorized")
    model.run()
    return np.array(model.order)[steps // 3:].mean(axis=0), model


_, model = order([0.2], size=32, steps=300)
birds = model.agents_df
plt.figure(figsize=(4, 4))
plt.quiver(birds["x"], birds["y"], np.cos(birds["heading"].to_numpy()), np.sin(birds["heading"].to_numpy()),
           scale=50, width=0.003)
plt.title("2,048 birds, errors of 0.2"); plt.xticks([]); plt.yticks([]); plt.show()
"""),
    md("""
## Gradual or sudden

The order of a flock is 1 if all birds have the same heading and close to 0 if every bird goes its own way.
"""),
    code("""
for error, noise in (("steering", np.linspace(0.3, 0.65, 12)), ("perception", np.linspace(0.5, 0.7, 12))):
    plt.plot(noise, order(noise, size=16, error=error)[0], "o-", label=f"errors in {error}")
plt.xlabel("size of the errors"); plt.ylabel("order of the flock"); plt.legend(); plt.show()
"""),
    md("""
Even with 512 birds, the order falls much more steeply with errors in perception. With errors
in steering the change looks gradual here, but the order of much larger flocks jumps as well.
Close to the jump, such a flock changes back and forth between order and disorder. The case
study page shows this, together with the dense band of birds that one flock formed.

With an NVIDIA GPU and CuPy, the same class runs on the GPU:
"""),
    code("""
if am.GPU_AVAILABLE:
    big = Flock({"size": 256, "noise": [0.46], "steps": 5_000, "seed": 1, "show_progress": False})
    big.gpu().run()
    print("131,072 birds, order:", float(big.order[-1][0]))
else:
    print("No GPU here: run `python examples/flocking.py --gpu` on a machine with one.")
"""),
])
