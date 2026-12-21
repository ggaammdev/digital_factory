"""The evaluation report, `docs/evaluation.md`, written from the stored runs alone.

`python -m digital_factory.v1.evaluation report` reads the `result.json` of every
run folder under `runs/`, as the harness wrote them, and nothing else: not the
plant files, not the spend ledger (which also holds paid runs that aren't
reported) and not the clock. Every number, date, commit, seed, tick count,
model and config name in the report comes from those files, and so does
every sentence that compares two deciders, so the report changes when the
runs do. The same runs give the same bytes: runs are read in folder-name
order and every number has a fixed format.

A run is one of three kinds: a benchmark rule's (its `who` starts with
`rule-`), the agent's in shadow mode (it has a driver or a comparison), or
the agent's in closed-loop control (any other run).
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.v1.evaluation.harness import RESULT_FILE, RUNS_DIR
from digital_factory.v1.plant.config import names, plural
from digital_factory.v1.policies.rules import POLICIES

REPORT_PATH = Path("docs/evaluation.md")
COMMAND = "python -m digital_factory.v1.evaluation"
SHOWN_DISAGREEMENTS = 3  # the largest disagreements shown per shadow run

RULE, AGENT, SHADOW = "rule", "agent", "shadow"
KIND_ORDER = (AGENT, RULE, SHADOW)

RULE_WORDS = {
    "idle": "never acts; the plant still pays its running cost every tick. It is the floor "
    "any controller should beat.",
    "max_production": "keeps every machine as full as the cash allows and ignores demand.",
    "match_forecast": "starts what the forecast says will sell once the units are ready, "
    "and keeps the cost of a repair in reserve.",
}


class NoRuns(ValueError):
    """The runs folder holds no finished run to report."""


@dataclass(frozen=True)
class Run:
    """One stored run: its folder's name and what its `result.json` holds."""

    folder: str
    result: Mapping[str, Any]

    @property
    def kind(self) -> str:
        if self.result.get("driver") is not None or self.result.get("comparison") is not None:
            return SHADOW
        return RULE if self.who.startswith("rule-") else AGENT

    @property
    def config(self) -> str:
        return self.result["config"]

    @property
    def who(self) -> str:
        return self.result["who"]

    @property
    def seed(self) -> int:
        return self.result["seed"]

    @property
    def metrics(self) -> Mapping[str, Any]:
        return self.result["metrics"]

    @property
    def fallback_ticks(self) -> int:
        return self.result.get("fallback_ticks") or 0  # results stored before 4.2 lack it

    @property
    def rule(self) -> str:
        """The rule's name for a rule run, else ''."""
        return self.who.removeprefix("rule-") if self.kind == RULE else ""


@dataclass(frozen=True)
class Runs:
    """What a runs folder holds: the finished runs and the folders with no `result.json`."""

    runs: tuple[Run, ...]
    unfinished: tuple[str, ...]


@dataclass(frozen=True)
class Group:
    """One decider's runs on one plant config, in folder-name order."""

    runs: tuple[Run, ...]

    @property
    def first(self) -> Run:
        return self.runs[0]

    @property
    def seeds(self) -> list[int]:
        return sorted({run.seed for run in self.runs})

    def by_seed(self) -> dict[int, Run]:
        return {run.seed: run for run in self.runs}

    def on(self, seeds: Iterable[int]) -> "Group | None":
        """The runs on `seeds` only, or None if there are none."""
        wanted = set(seeds)
        runs = tuple(run for run in self.runs if run.seed in wanted)
        return Group(runs) if runs else None

    @property
    def label(self) -> str:
        """The decider, for a table."""
        if self.first.kind == RULE:
            return f"`{self.first.rule}`"
        return f"Agent ({self.first.result['model']})"

    def mean_of(self, value: Callable[[Run], float | None]) -> float | None:
        return mean_or_none(value(run) for run in self.runs)

    def incomplete(self) -> list[Run]:
        return [run for run in self.runs if not run.result.get("complete")]


@dataclass(frozen=True)
class Measure:
    """A column of the plant tables: a run's value and how a mean of it is shown."""

    label: str
    value: Callable[[Run], float | None]
    shown: Callable[[float | None], str]


def load_runs(runs_dir: Path = RUNS_DIR) -> Runs:
    """Every run folder in `runs_dir`, by name: the finished runs and the others."""
    runs: list[Run] = []
    unfinished: list[str] = []
    folders = [path for path in runs_dir.iterdir() if path.is_dir()] if runs_dir.is_dir() else []
    for folder in sorted(folders, key=lambda path: path.name):
        result = folder / RESULT_FILE
        if result.exists():
            runs.append(Run(folder.name, json.loads(result.read_text(encoding="utf-8"))))
        else:
            unfinished.append(folder.name)
    return Runs(tuple(runs), tuple(unfinished))


def write_report(runs_dir: Path = RUNS_DIR, out: Path = REPORT_PATH) -> Runs:
    """Write the report on the runs in `runs_dir` to `out`; return the runs it read.

    Raises NoRuns if there is no finished run.
    """
    found = load_runs(runs_dir)
    if not found.runs:
        raise NoRuns(f"No {RESULT_FILE} in any folder of {runs_dir}: run the evaluation first.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(found), encoding="utf-8", newline="\n")
    return found


def render(found: Runs) -> str:
    """The report, in Markdown, on these runs."""
    runs = found.runs
    configs = plant_configs(runs)
    plant_numbers = list(range(2, 2 + len(configs)))
    sections = [("What was measured", measured(found))]
    sections += [(f"The {config} plant", plant(config, runs)) for config in configs]
    shadows = groups(runs, SHADOW)
    if shadows:
        sections.append(("Shadow mode", shadow(shadows, runs, plant_numbers)))
    sections += [
        ("Cost", cost(runs)),
        ("Limits", limits(runs)),
        ("How to reproduce", reproduce(runs)),
    ]
    lines = intro(runs) + summary(runs, configs, shadow_section=len(sections) - 3)
    for number, (title, body) in enumerate(sections, 1):
        lines += ["", f"## {number}. {title}", "", *body]
    text = "\n".join(lines).strip() + "\n"
    while "\n\n\n" in text:  # a section's last blank line and the next heading's
        text = text.replace("\n\n\n", "\n\n")
    return text


# Formats -------------------------------------------------------------------


def mean_or_none(values: Iterable[float | None]) -> float | None:
    """The mean of the values that aren't None, or None if none is left."""
    known = [value for value in values if value is not None]
    return mean(known) if known else None


def money(amount: float | None) -> str:
    """'$1,234.56' or '-$1,234.56'; '-' for None."""
    if amount is None:
        return "-"
    cents = round(amount, 2)
    return f"-${-cents:,.2f}" if cents < 0 else f"${abs(cents):,.2f}"


def fixed(number: float | None, digits: int = 1) -> str:
    return "-" if number is None else f"{number:,.{digits}f}"


def pct(number: float | None) -> str:
    return "-" if number is None else f"{number:.1f}%"


def seed_ranges(seeds: Iterable[int]) -> str:
    """Seeds as the harness's --seeds takes them: '0-19', '0-2,7', '5'."""
    parts: list[str] = []
    ordered = sorted(set(seeds))
    start = previous = ordered[0]
    for seed in [*ordered[1:], None]:
        if seed is not None and seed == previous + 1:
            previous = seed
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        if seed is not None:
            start = previous = seed
    return ",".join(parts)


def span(values: Iterable[float | None], shown: Callable[[float | None], str]) -> str:
    """The lowest and highest of the values, as `shown` gives them: '$12.00 to $40.50', or
    one value if they look the same. None values are left out."""
    ordered = sorted(value for value in values if value is not None)
    low, high = (shown(ordered[0]), shown(ordered[-1])) if ordered else (shown(None), "")
    return low if high in ("", low) else f"{low} to {high}"


def seeds_named(seeds: Sequence[int]) -> str:
    """'seed 0' or 'seeds 0-2'."""
    return f"seed{'' if len(seeds) == 1 else 's'} {seed_ranges(seeds)}"


def seed_words(seeds: Sequence[int]) -> str:
    """'seed 2', 'seeds 0 and 1'."""
    return f"seed{'' if len(seeds) == 1 else 's'} {names(str(seed) for seed in seeds)}"


def cell(text: str) -> str:
    """Text for a table cell: on one line, with its pipes escaped."""
    return " ".join(text.splitlines()).replace("|", "\\|")


def table(header: Sequence[str], rows: Iterable[Sequence[str]], align: str) -> list[str]:
    """A Markdown table; `align` has an 'l' or 'r' per column."""
    marks = {"l": "---", "r": "---:"}
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(marks[a] for a in align) + "|"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return lines


def config_path(config: str) -> str:
    """The config file of a config's name, from the repository root."""
    return f"configs/{config}.toml"


def code(name: str) -> str:
    return f"`{name}`"


# Grouping ------------------------------------------------------------------


def groups(runs: Iterable[Run], kind: str, config: str | None = None) -> list[Group]:
    """The runs of `kind` (on `config`, if given), a group per config and decider."""
    found: dict[tuple[str, str], list[Run]] = {}
    for run in runs:
        if run.kind == kind and config in (None, run.config):
            found.setdefault((run.config, run.who), []).append(run)
    return [Group(tuple(its_runs)) for _, its_runs in sorted(found.items())]


def plant_configs(runs: Iterable[Run]) -> list[str]:
    """The configs with closed-loop or rule runs, the plant with fewer machines and products
    first."""
    shapes: dict[str, tuple[int, int, str]] = {}
    for run in runs:
        if run.kind != SHADOW:
            shape = (len(run.metrics["machines"]), len(run.metrics["products"]), run.config)
            shapes.setdefault(run.config, shape)
    return [config for *_, config in sorted(shapes.values())]


def config_order(runs: Sequence[Run]) -> list[str]:
    """Every config: those with plant sections in their order, then the others by name."""
    first = plant_configs(runs)
    return first + sorted({run.config for run in runs} - set(first))


def by_profit(rules: Iterable[Group]) -> list[Group]:
    """Rule groups, the highest mean profit first, then by name."""
    return sorted(rules, key=lambda group: (-(group.mean_of(profit) or 0.0), group.first.who))


def profit(run: Run) -> float:
    return run.metrics["profit"]


def downtime(run: Run) -> int:
    return sum(machine["downtime_ticks"] for machine in run.metrics["machines"].values())


def changeovers(run: Run) -> int:
    return sum(machine["changeovers"] for machine in run.metrics["machines"].values())


MEASURES = (
    Measure("Met demand", lambda run: run.metrics["met_demand_pct"], pct),
    Measure("Line utilization", lambda run: run.metrics["line_utilization_pct"], pct),
    Measure("Average stock", lambda run: run.metrics["average_stock"], fixed),
    Measure("Repairs", lambda run: run.metrics["repairs"], fixed),
)
MACHINE_MEASURES = (
    Measure("Downtime ticks", downtime, fixed),
    Measure("Changeovers", changeovers, fixed),
)
# The measures where a rule's higher mean is reported in words, beside the tables.
OUTPUT_MEASURES = (Measure("Profit", profit, money), *MEASURES[:2])


# The opening ---------------------------------------------------------------


def intro(runs: Sequence[Run]) -> list[str]:
    models = sorted({run.result["model"] for run in runs if run.kind != RULE})
    claude = f"Claude ({names(map(code, models))})" if models else "Claude"
    return [
        "# Evaluation report",
        "",
        f"This report measures Digital Factory's control logic, {claude} deciding every tick, "
        "on the emulated plant, against benchmark rules that stand in for a plant's existing "
        "control logic.",
        "",
        f"It is written by `{COMMAND} report` from the `{RESULT_FILE}` files of the "
        f"{len(runs)} runs the evaluation harness stored, and from nothing else: every number in "
        "it comes from those files. Run on the same runs, the command writes the same file.",
    ]


def summary(runs: Sequence[Run], configs: Sequence[str], shadow_section: int) -> list[str]:
    """The headline results, a line per plant, for shadow mode and for the cost."""
    lines = [
        f"- **The {config} plant**: {headline(agent, groups(runs, RULE, config))}"
        for config in configs
        for agent in groups(runs, AGENT, config)
    ]
    for group in groups(runs, SHADOW):
        same = [run.result["comparison"]["same_pct"] for run in group.runs]
        lines.append(
            f"- **Shadow mode** on the {group.first.config} plant, beside "
            f"`{group.first.result['driver']}`: the agent and the rule started the same units "
            f"on {span(same, pct)} of the ticks (see section {shadow_section})."
        )
    paid = [run for run in runs if run.kind != RULE]
    if paid:
        per_decision = [
            r.result["cost"] / r.result["ticks_completed"]
            for r in paid
            if r.result["ticks_completed"]
        ]
        lines.append(
            f"- **Cost**: {money(sum(run.result['cost'] for run in paid))} for the "
            f"{len(paid)} runs on Claude, {span(per_decision, exact_cost)} per decision."
        )
    return ["", "In short:", "", *lines] if lines else []


def headline(agent: Group, rules: Sequence[Group]) -> str:
    """The agent's mean profit, the best rule's on the same seeds, and on how many seeds the
    agent made more than every rule."""
    text = f"the agent's mean profit on {seeds_named(agent.seeds)} was "
    text += money(agent.mean_of(profit))
    same = [found for rule in rules if (found := rule.on(agent.seeds)) is not None]
    if not same:
        return text + "."
    best = by_profit(same)[0]
    text += f", against {money(best.mean_of(profit))} for the best rule on them, {best.label}"
    found = [group.by_seed() for group in same]
    ahead = [
        seed
        for seed, run in agent.by_seed().items()
        if all(profit(run) > profit(f[seed]) for f in found if seed in f)
    ]
    n = len(agent.seeds)
    on = f"{len(ahead)} of its {n} seeds" if ahead else "none of its seeds"
    if len(ahead) == n:
        on = f"each of its {n} seeds" if n > 1 else seed_words(ahead)
    return text + f". The agent made more profit than every rule on {on}."


def measured(found: Runs) -> list[str]:
    runs = found.runs
    files = names(f"{c} (`{config_path(c)}`)" for c in config_order(runs))
    lines = [f"{when(runs)} {provenance(runs)}", "", f"Plant configs: {files}.", ""]
    lines += table(
        ("Plant config", "Decider", "Mode", "Seeds", "Ticks", "Runs", "Complete"),
        (_overview_row(group) for group in overview_groups(runs)),
        "lllrrrr",
    )
    lines += [""]
    lines += _not_complete(runs, found.unfinished)
    lines += deciders(runs) + [""] + glossary()
    return lines


def when(runs: Sequence[Run]) -> str:
    """When the runs finished, from their `finished_at`, in UTC."""
    times = sorted(
        datetime.fromisoformat(run.result["finished_at"]).astimezone(UTC)
        for run in runs
        if run.result.get("finished_at")
    )
    missing = len(runs) - len(times)
    if not times:
        return "The runs don't record when they finished."
    first, last = times[0], times[-1]
    if first == last:
        text = f"The runs finished on {first:%Y-%m-%d} at {first:%H:%M} UTC."
    elif first.date() == last.date():
        text = f"The runs finished on {first:%Y-%m-%d}, between {first:%H:%M} and {last:%H:%M} UTC."
    else:
        text = f"The runs finished between {first:%Y-%m-%d %H:%M} and {last:%Y-%m-%d %H:%M} UTC."
    if missing:
        text += f" {plural(missing, 'run')} don't record when they finished."
    return text


def provenance(runs: Sequence[Run]) -> str:
    """Which commit the runs measured, and whether tracked files had uncommitted changes."""
    commits = Counter(run.result.get("commit") for run in runs)
    if len(commits) == 1 and None not in commits:
        text = f"Every run records the commit it measured, {code(next(iter(commits)))}"
    else:
        listed = [
            f"{code(c)} ({plural(n, 'run')})"
            for c, n in sorted((c, n) for c, n in commits.items() if c)
        ]
        text = f"The runs record different commits: {names(listed) if listed else 'none'}"
        if None in commits:
            text += f", and {plural(commits[None], 'run')} record none"
    changes = Counter(run.result.get("uncommitted_changes") for run in runs)
    if changes[True] == 0 and changes[None] == 0:
        return text + ", with no uncommitted changes in tracked files."
    text += "."
    if changes[True]:
        text += f" {plural(changes[True], 'run')} had uncommitted changes in tracked files."
    if changes[None]:
        text += f" For {plural(changes[None], 'run')}, git couldn't tell about uncommitted changes."
    return text


def overview_groups(runs: Sequence[Run]) -> list[Group]:
    """Every group, by config (in report order), then agent, rules and shadow mode."""
    order = config_order(runs)
    every = [group for kind in KIND_ORDER for group in groups(runs, kind)]
    return sorted(
        every,
        key=lambda g: (order.index(g.first.config), KIND_ORDER.index(g.first.kind), g.first.who),
    )


def _overview_row(group: Group) -> list[str]:
    run = group.first
    ticks = sorted({r.result["ticks"] for r in group.runs})
    complete = sum(1 for r in group.runs if r.result.get("complete"))
    return [
        run.config,
        group.label,
        mode(group),
        seed_ranges(group.seeds),
        ", ".join(str(t) for t in ticks),
        str(len(group.runs)),
        str(complete),
    ]


def mode(group: Group) -> str:
    run = group.first
    if run.kind == RULE:
        return "benchmark rule"
    if run.kind == SHADOW:
        return f"shadow mode beside `{run.result['driver']}`"
    fallbacks = sorted({r.result.get("fallback") for r in group.runs if r.result.get("fallback")})
    rules = names(code(rule) for rule in fallbacks) if fallbacks else "none"
    return f"closed-loop control, fallback {rules}"


def _not_complete(runs: Sequence[Run], unfinished: Sequence[str]) -> list[str]:
    """The incomplete runs with their stop reasons, and the folders with no result."""
    lines = [
        f"- Incomplete: `{run.folder}`, {run.result['ticks_completed']} of "
        f"{run.result['ticks']} ticks decided by the agent"
        + (f", stopped: {run.result['stop_reason']}" if run.result.get("stop_reason") else "")
        + "."
        for run in runs
        if not run.result.get("complete")
    ]
    lines += [f"- No `{RESULT_FILE}` (interrupted, left out): `{folder}`." for folder in unfinished]
    return [*lines, ""] if lines else []


def deciders(runs: Sequence[Run]) -> list[str]:
    lines = [
        "The deciders:",
        "",
        "- **The agent** is Claude deciding every tick in closed-loop control: it reads the "
        "plant's state and forecast through its tools and acts through the write-back path, "
        "starting and cancelling jobs, repairing machines and changing shifts. If a turn fails "
        "or is refused, the fallback rule runs that tick.",
    ]
    for rule in sorted({run.rule for run in runs if run.kind == RULE}):
        words = RULE_WORDS.get(rule, "a benchmark rule.")
        lines.append(f"- **`{rule}`** {words}")
    if any(run.kind == SHADOW for run in runs):
        lines.append(
            "- **Shadow mode**: a rule, the driver, runs the plant while the agent decides every "
            "tick on a copy of it; the agent's decisions are recorded and compared, never applied."
        )
    lines += [
        "",
        "A seed fixes the plant's random draws: its demand and prices, the forecast's noise and "
        "the draws for breakdowns (whose chance depends on a machine's health). So on a seed the "
        "agent and every rule face the same market.",
    ]
    return lines


def glossary() -> list[str]:
    return [
        "The measures, over the run:",
        "",
        "- **Profit**: cash at the end less cash at the start. Unsold stock and units still in "
        "production are not valued in it.",
        "- **Met demand**: units sold as a share of units demanded.",
        "- **Line utilization**: units on the machines each tick as a share of their capacity, "
        "averaged over the ticks.",
        "- **Average stock**: finished units waiting to be sold at the end of a tick, averaged "
        "over the ticks.",
        "- **Repairs**: machine repairs made.",
        "- **Downtime ticks**: ticks a machine spent broken down, its jobs paused, added up over "
        "the machines.",
        "- **Changeovers**: jobs started on a machine that last made another product, added up "
        "over the machines.",
    ]


# The plant sections --------------------------------------------------------


def plant(config: str, runs: Sequence[Run]) -> list[str]:
    """A plant's section: the agent and the rules on it, overall and seed by seed."""
    agents = groups(runs, AGENT, config)
    rules = by_profit(groups(runs, RULE, config))
    seeds = sorted({seed for group in agents for seed in group.seeds})
    measures = MEASURES + (MACHINE_MEASURES if _per_machine(config, runs) else ())
    lines = _plant_intro(config, runs)
    lines += _results(agents, rules, seeds, measures)
    for agent in agents:
        lines += _seed_by_seed(agent, rules)
        lines += _higher_means(agent, rules)
    return lines + _refused(config, runs)


def _plant_intro(config: str, runs: Sequence[Run]) -> list[str]:
    metrics = next(run.metrics for run in runs if run.config == config and run.kind != SHADOW)
    machines, products = list(metrics["machines"]), list(metrics["products"])
    text = (
        f"Plant config `{config_path(config)}`: "
        f"{'machine' if len(machines) == 1 else 'machines'} {names(code(m) for m in machines)}; "
        f"{'product' if len(products) == 1 else 'products'} {names(code(p) for p in products)}."
    )
    text += (
        " Each row gives the means over its runs, except Min and Max: the lowest and highest "
        "profit of a run."
    )
    if _per_machine(config, runs):
        text += " Downtime ticks and changeovers are added up over the machines in each run."
    return [text, ""]


def _per_machine(config: str, runs: Sequence[Run]) -> bool:
    """Whether the plant has several machines or products, so downtime and changeovers count."""
    return any(
        len(run.metrics["machines"]) > 1 or len(run.metrics["products"]) > 1
        for run in runs
        if run.config == config and run.kind != SHADOW
    )


def _results(
    agents: Sequence[Group],
    rules: Sequence[Group],
    seeds: Sequence[int],
    measures: Sequence[Measure],
) -> list[str]:
    """The table: the agent, then each rule over all its seeds and over the agent's seeds."""
    rows: list[Group] = list(agents)
    for rule in rules:
        rows.append(rule)
        same = rule.on(seeds) if seeds else None
        if same is not None and same.seeds != rule.seeds:
            rows.append(same)
    header = (
        "Decider",
        "Seeds",
        "Runs",
        "Profit, mean",
        "Min",
        "Max",
        *(m.label for m in measures),
    )
    lines = table(header, (_result_row(g, measures) for g in rows), "ll" + "r" * (len(header) - 2))
    return [*lines, ""]


def _result_row(group: Group, measures: Sequence[Measure]) -> list[str]:
    profits = [profit(run) for run in group.runs]
    incomplete = len(group.incomplete())
    runs = str(len(group.runs)) + (f" ({incomplete} incomplete)" if incomplete else "")
    return [
        group.label,
        seed_ranges(group.seeds),
        runs,
        money(mean(profits)),
        money(min(profits)),
        money(max(profits)),
        *(m.shown(group.mean_of(m.value)) for m in measures),
    ]


def _seed_by_seed(agent: Group, rules: Sequence[Group]) -> list[str]:
    """The agent's profit and each rule's on each of the agent's seeds, and who made more."""
    if not rules:
        return []
    found = [rule.by_seed() for rule in rules]
    rows = [
        [
            str(seed),
            money(profit(run)),
            *(money(profit(f[seed])) if seed in f else "-" for f in found),
        ]
        for seed, run in sorted(agent.by_seed().items())
    ]
    lines = [f"Profit seed by seed, {agent.label.lower()} against each rule:", ""]
    lines += table(
        ("Seed", agent.label, *(rule.label for rule in rules)), rows, "r" * (2 + len(rules))
    )
    lines += [""]
    lines += [f"- Against {rule.label}: {profit_against(agent, rule)}" for rule in rules]
    return [*lines, ""]


def profit_against(agent: Group, rule: Group) -> str:
    """Who made more profit, the agent or the rule, on each seed both ran, and by how much."""
    theirs = rule.by_seed()
    gaps = {
        seed: round(profit(run) - profit(theirs[seed]), 2)  # to the cent, as profits are
        for seed, run in agent.by_seed().items()
        if seed in theirs
    }
    if not gaps:
        return "no seed in common."
    ahead = sorted(seed for seed, gap in gaps.items() if gap > 0)
    behind = sorted(seed for seed, gap in gaps.items() if gap < 0)
    level = sorted(seed for seed, gap in gaps.items() if gap == 0)
    by_ahead = span((gaps[seed] for seed in ahead), money)
    if len(ahead) == len(gaps):
        on = seed_words(ahead) if len(ahead) == 1 else f"each of the {len(ahead)} seeds"
        return f"the agent made more profit on {on}, by {by_ahead}."
    parts = []
    if behind:
        parts.append(
            f"{rule.label} made more profit than the agent on {seed_words(behind)}, "
            f"by {span((-gaps[seed] for seed in behind), money)}"
        )
    if ahead:
        parts.append(f"the agent made more on {seed_words(ahead)}, by {by_ahead}")
    if level:
        parts.append(f"they made the same on {seed_words(level)}")
    return "; ".join(parts) + "."


def _higher_means(agent: Group, rules: Sequence[Group]) -> list[str]:
    """For each output measure, the rules whose mean on the agent's seeds was higher."""
    same_seeds = [found for rule in rules if (found := rule.on(agent.seeds)) is not None]
    if not same_seeds:
        return []
    lines = [
        f"Where a rule's mean on the agent's seeds ({seed_ranges(agent.seeds)}) was higher "
        "than the agent's:",
        "",
    ]
    for measure in OUTPUT_MEASURES:
        ours = agent.mean_of(measure.value)
        higher = [
            f"{rule.label}, {measure.shown(theirs)} against {measure.shown(ours)}"
            for rule in same_seeds
            if (theirs := rule.mean_of(measure.value)) is not None
            and ours is not None
            and theirs > ours
        ]
        lines.append(f"- {measure.label}: {'; '.join(higher) if higher else 'no rule'}.")
    return [*lines, ""]


def _refused(config: str, runs: Sequence[Run]) -> list[str]:
    counted = [run for run in runs if run.config == config and run.kind != SHADOW]
    refused = sum(run.metrics["refused_actions"] for run in counted)
    if refused == 0:
        return ["The plant refused none of the actions in these runs."]
    found = [
        f"`{run.folder}` ({run.metrics['refused_actions']})"
        for run in counted
        if run.metrics["refused_actions"]
    ]
    return [f"The plant refused {plural(refused, 'action')} in these runs: {names(found)}."]


# Shadow mode ---------------------------------------------------------------


def shadow(
    shadows: Sequence[Group], runs: Sequence[Run], plant_numbers: Sequence[int]
) -> list[str]:
    """The shadow-mode section: the comparison per seed and the largest disagreements."""
    where = "only in closed-loop control, which this report has no run of"
    if plant_numbers:
        sections = (
            f"section{'' if len(plant_numbers) == 1 else 's'} {names(map(str, plant_numbers))}"
        )
        where = f"in {sections}, where it runs the plant in closed-loop control"
    lines = [
        "In shadow mode a benchmark rule, the driver, runs the plant every tick, standing in for "
        "a plant's existing control logic. The agent decides every tick too, on a copy of the "
        "plant made at the start of its turn: its actions go to the copy and are recorded, never "
        "applied to the plant. Its decisions are then compared with the driver's.",
        "",
        "Shadow decisions are not applied, so their outcomes are not measured here: the agent's "
        f"outcomes are compared with the rules' {where}.",
        "",
    ]
    for group in shadows:
        lines += _shadow_table(group, runs)
    lines += _columns_explained() + _reading_same(shadows)
    for group in shadows:
        lines += _disagreements(group)
    return lines


def _shadow_table(group: Group, runs: Sequence[Run]) -> list[str]:
    first = group.first
    driver = first.result["driver"]
    rows = []
    for seed, run in sorted(group.by_seed().items()):
        comparison = run.result["comparison"]
        rows.append(
            [
                str(seed),
                str(comparison["ticks"]),
                pct(comparison["same_pct"]),
                fixed(comparison["mean_abs_difference"], 2),
                str(comparison["agent_actions"]),
                str(comparison["refused"]),
                money(profit(run)),
            ]
        )
    header = (
        "Seed",
        "Ticks compared",
        "Same",
        "Mean difference (units)",
        "Agent actions",
        "Refused",
        f"Plant profit (`{driver}`)",
    )
    lines = [f"The agent ({first.result['model']}) beside `{driver}` on the {first.config} plant:"]
    lines += ["", *table(header, rows, "rrrrrrr"), ""]
    return [*lines, _driver_profit(group, runs), ""]


def _driver_profit(group: Group, runs: Sequence[Run]) -> str:
    """The plant's profit in shadow mode is the driver's: set against the driver's own runs."""
    driver = group.first.result["driver"]
    text = f"The plant's profit in a shadow run is the driver's: `{driver}` ran the plant."
    own = [g for g in groups(runs, RULE, group.first.config) if g.first.rule == driver]
    if not own:
        return text
    theirs, ours = own[0].by_seed(), group.by_seed()
    common = [seed for seed in group.seeds if seed in theirs]
    differ = [s for s in common if money(profit(ours[s])) != money(profit(theirs[s]))]
    if differ:
        return text + f" It differs from that of `{driver}`'s own run on {seed_words(differ)}."
    if common:
        return text + f" It equals that of `{driver}`'s own runs on {seed_words(common)}."
    return text


def _columns_explained() -> list[str]:
    return [
        "Ticks compared are the ticks both decided. Same is the share of them on which the agent "
        "and the driver started equal units of every product. Mean difference is the absolute "
        "difference in units started, averaged over the compared ticks and the products. Agent "
        "actions counts every action of the agent; Refused, those its copy of the plant refused.",
        "",
    ]


def _reading_same(shadows: Sequence[Group]) -> list[str]:
    """How to read the Same column, with the ticks on which the agent started more units."""
    more = fewer = level = 0
    for group in shadows:
        for run in group.runs:
            for tick in run.result["comparison"].get("by_tick") or ():
                gap = sum(tick["agent"].values()) - sum(tick["driver"].values())
                more, fewer, level = more + (gap > 0), fewer + (gap < 0), level + (gap == 0)
    text = (
        "Reading the Same column: a tick counts as the same only if both started equal units of "
        "every product, so one unit of difference makes it differ. And in shadow mode the "
        "agent's jobs are not applied, so they never fill its copy of the plant: each of its "
        "turns starts from the plant as the driver runs it, with only the driver's jobs in "
        "production, and capacity the agent filled on one turn is free again on the next."
    )
    total = more + fewer + level
    if total:
        lead = " So the agent tends to start more units than the driver: over"
        lead = lead if more > fewer else " Over"
        text += (
            f"{lead} the {total} compared ticks, the agent started more units in total than "
            f"the driver on {more}, fewer on {fewer} and as many on {level}."
        )
    return [text, ""]


def _disagreements(group: Group) -> list[str]:
    first = group.first
    driver = first.result["driver"]
    rows = [
        [
            str(seed),
            str(tick["tick"]),
            units(tick["agent"]),
            units(tick["driver"]),
            str(tick["difference"]),
            tick["note"] or "(no note)",
        ]
        for seed, run in sorted(group.by_seed().items())
        for tick in run.result["comparison"]["largest"][:SHOWN_DISAGREEMENTS]
    ]
    if not rows:
        return []
    header = ("Seed", "Tick", "Agent started", f"`{driver}` started", "Difference", "Agent's note")
    return [
        f"The largest disagreements on the {first.config} plant: on each seed, the "
        f"{SHOWN_DISAGREEMENTS} ticks with the largest difference in units started (or fewer, "
        "if fewer ticks differ), with the agent's note on its decision.",
        "",
        *table(header, rows, "rrllrl"),
        "",
    ]


def units(started: Mapping[str, int]) -> str:
    """Units started per product: 'A 26, B 8'."""
    return ", ".join(f"{product} {n}" for product, n in sorted(started.items())) or "-"


# Cost ----------------------------------------------------------------------


def cost(runs: Sequence[Run]) -> list[str]:
    """The cost section: per run, per group of runs, and in all."""
    paid = [run for run in runs if run.kind != RULE]
    if not paid:
        return ["No run called Claude. The benchmark rules call no model and cost nothing."]
    several = len({run.result["model"] for run in paid}) > 1
    ordered = overview_groups(paid)
    lines = [
        "Only the agent's runs call Claude; the benchmark rules call no model and cost nothing. "
        "A decision is one completed turn of the agent, one tick, so the cost per decision is a "
        "run's cost divided by its completed turns. Requests count every call to Claude, several "
        "per turn when it calls tools; the largest prompt is the longest single request, in "
        "tokens.",
        "",
    ]
    header = (
        "Run",
        "Seed",
        "Cost",
        "Requests",
        "Largest prompt",
        "Agent turns",
        "Cost per decision",
        "Fallback ticks",
        "Compaction",
    )
    rows = [_cost_row(run, several) for g in ordered for _, run in sorted(g.by_seed().items())]
    lines += [*table(header, rows, "lrrrrrrrl"), ""]
    total = sum(run.result["cost"] for run in paid)
    lines += [f"Total cost of the {len(paid)} runs on Claude in this report: {money(total)}.", ""]
    lines += _cost_by_group(ordered, several) + _shadow_ratio(ordered)
    return lines + _fallback_and_compaction(paid)


def _run_label(run: Run, several: bool) -> str:
    mode_name = "shadow mode" if run.kind == SHADOW else "closed-loop control"
    return f"{run.config}, {mode_name}" + (f", {run.result['model']}" if several else "")


def exact_cost(amount: float | None) -> str:
    """A cost to a hundredth of a cent: '$1.6238', '$0.0226'."""
    return "-" if amount is None else f"${amount:.4f}"


def _per_decision(spent: float, turns: int) -> str:
    return exact_cost(spent / turns if turns else None)


def _cost_row(run: Run, several: bool) -> list[str]:
    result = run.result
    return [
        _run_label(run, several),
        str(run.seed),
        exact_cost(result["cost"]),
        f"{result['tokens']['requests']:,}",
        f"{result['tokens']['largest_prompt']:,}",
        f"{result['ticks_completed']}/{result['ticks']}",
        _per_decision(result["cost"], result["ticks_completed"]),
        "-" if run.kind == SHADOW else str(run.fallback_ticks),
        "yes" if result.get("compaction") else "no",
    ]


def _cost_by_group(ordered: Sequence[Group], several: bool) -> list[str]:
    rows = []
    for group in ordered:
        costs = [run.result["cost"] for run in group.runs]
        prompts = [run.result["tokens"]["largest_prompt"] for run in group.runs]
        turns = sum(run.result["ticks_completed"] for run in group.runs)
        rows.append(
            [
                _run_label(group.first, several),
                str(len(group.runs)),
                money(mean(costs)),
                span(costs, money),
                _per_decision(sum(costs), turns),
                span(prompts, lambda tokens: fixed(tokens, 0)),
            ]
        )
    header = ("Runs", "Count", "Mean cost", "Range", "Cost per decision", "Largest prompt")
    return ["By kind of run:", "", *table(header, rows, "lrrrrr"), ""]


def _shadow_ratio(ordered: Sequence[Group]) -> list[str]:
    """How many times a closed-loop run's cost a shadow run cost, on the same plant and model."""
    lines = []
    for shadow_group in (g for g in ordered if g.first.kind == SHADOW):
        first = shadow_group.first
        closed = [
            g
            for g in ordered
            if g.first.kind == AGENT
            and g.first.config == first.config
            and g.first.result["model"] == first.result["model"]
        ]
        ours = mean(run.result["cost"] for run in shadow_group.runs)
        theirs = mean(run.result["cost"] for g in closed for run in g.runs) if closed else 0.0
        if theirs > 0:
            lines.append(
                f"On the {first.config} plant a run in shadow mode cost {ours / theirs:.1f} times "
                f"a closed-loop run, on average ({money(ours)} against {money(theirs)})."
            )
    return [*lines, ""] if lines else []


def _fallback_and_compaction(paid: Sequence[Run]) -> list[str]:
    closed = [run for run in paid if run.kind == AGENT]
    ran = [run for run in closed if run.fallback_ticks]
    lines = []
    if closed and not ran:
        lines.append("- Fallback: the fallback rule ran no tick in these runs.")
    elif ran:
        found = [f"`{run.folder}` ({plural(run.fallback_ticks, 'tick')})" for run in ran]
        total = sum(run.fallback_ticks for run in ran)
        lines.append(f"- Fallback: the fallback rule ran {plural(total, 'tick')}: {names(found)}.")
    if any(run.kind == SHADOW for run in paid):
        lines.append("- In shadow mode the driver runs every tick, so there is no fallback.")
    compacted = [f"`{run.folder}`" for run in paid if run.result.get("compaction")]
    if compacted:
        lines.append(
            f"- Compaction (the conversation summarized when it grew long) happened in "
            f"{names(compacted)}: their token counts and costs may be low."
        )
    else:
        lines.append(
            "- Compaction (the conversation summarized when it grew long) happened in no run, "
            "so every request is counted in full."
        )
    return lines


# Limits and how to reproduce -----------------------------------------------


def limits(runs: Sequence[Run]) -> list[str]:
    seeds = sorted({run.seed for run in runs if run.kind != RULE})
    rule_seeds = sorted({run.seed for run in runs if run.kind == RULE})
    lines = []
    if seeds:
        rules = f", the rules on {plural(len(rule_seeds), 'seed')}" if rule_seeds else ""
        lines.append(
            f"- **Few seeds.** The agent ran on {plural(len(seeds), 'seed')} "
            f"({seed_ranges(seeds)}), once on each{rules}. That gives a rough comparison, not a "
            "statistically strong one."
        )
    return lines + [
        "- **An emulated plant with invented rules.** Its demand, prices, costs and breakdowns "
        "are made up, and no company's data is in it.",
        "- **Nothing here has been validated against a real plant.** The tests verify that the "
        "system follows its own rules.",
        "- **The model's answers vary between runs.** The same seed run again can give other "
        "decisions, another profit and another cost. A rule's run on a seed repeats exactly.",
        "- **Profit counts cash only.** Stock and units still in production at the last tick are "
        "not valued in it, whoever holds more of them.",
    ]


def reproduce(runs: Sequence[Run]) -> list[str]:
    configs = names(f"`{config_path(c)}`" for c in config_order(runs))
    lines = [
        "From the repository root, after the README's setup. A run whose folder already holds a "
        f"`{RESULT_FILE}` is skipped, so start with no `runs/` folder to measure afresh. Each "
        f"`{RESULT_FILE}` names its plant config; the commands use its file: {configs}.",
        "",
    ]
    free, paid = rule_commands(runs), agent_commands(runs)
    if free:
        lines += ["Free, the benchmark rules:", "", "```bash", *free, "```", ""]
    if paid:
        lines += [
            "**Paid**: these call Claude and are billed. They need Claude credentials and "
            "`--paid`, and the harness's budget guard checks each run before it starts.",
            "",
            "```bash",
            *paid,
            "```",
            "",
        ]
    return lines + ["Then this report:", "", "```bash", f"{COMMAND} report", "```"]


def rule_commands(runs: Sequence[Run]) -> list[str]:
    """The `run` commands of the rule runs: `--who rules` where every rule ran the same seeds."""
    order = config_order(runs)
    seeds: dict[tuple[str, int, str], set[int]] = {}
    for run in runs:
        if run.kind == RULE:
            seeds.setdefault((run.config, run.result["ticks"], run.rule), set()).add(run.seed)
    together: dict[tuple[int, str, int, tuple[int, ...]], set[str]] = {}
    for (config, ticks, rule), its_seeds in seeds.items():
        key = (order.index(config), config, ticks, tuple(sorted(its_seeds)))
        together.setdefault(key, set()).add(rule)
    lines = []
    for (_, config, ticks, its_seeds), rules in sorted(together.items()):
        whos = ["rules"] if rules == set(POLICIES) else sorted(rules)
        lines += [
            f"{COMMAND} run --config {config_path(config)} --who {who} "
            f"--seeds {seed_ranges(its_seeds)} --ticks {ticks}"
            for who in whos
        ]
    return lines


def agent_commands(runs: Sequence[Run]) -> list[str]:
    """The paid commands: `run --who agent` for closed-loop control, `shadow` for shadow mode."""
    order = config_order(runs)
    found: dict[tuple[int, int, str, str, str, int], set[int]] = {}
    for run in runs:
        if run.kind != RULE:
            result = run.result
            key = (
                KIND_ORDER.index(run.kind),
                order.index(run.config),
                run.config,
                result["model"],
                result.get("driver") or "",
                result["ticks"],
            )
            found.setdefault(key, set()).add(run.seed)
    lines = []
    for (_, _, config, model, driver, ticks), seeds in sorted(found.items()):
        start = f"shadow --config {config_path(config)} --driver {driver}"
        if not driver:
            start = f"run --config {config_path(config)} --who agent"
        lines.append(
            f"{COMMAND} {start} --seeds {seed_ranges(seeds)} --ticks {ticks} --model {model} --paid"
        )
    return lines
