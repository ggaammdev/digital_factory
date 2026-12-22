"""The evaluation report, `docs/evaluation.md`, written from the stored runs alone.

`python -m digital_factory.evaluation report` reads the `result.json` of every
run folder under `runs/`, as the harness wrote them, and nothing else: not the
plant files, not the spend ledger, not the config files and not the clock.
Every number, date, commit, seed and model in the report comes from those
files, and so does every sentence that compares two deciders, so the report
changes when the runs do. The same runs give the same bytes.

A `Group` is one decider's runs on one plant config: a planner alone, or a
planner with Claude's review in closed-loop control. It is one row of a
plant's table. The runs on a config named `<plant>_no_stock` are rows of
`<plant>`'s table, since only the stock kept differs. Runs in shadow mode
are left out, and the report says how many: their metrics are the planner's.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.agent.control import DEFAULT_MODEL
from digital_factory.evaluation.harness import RESULT_FILE, RUNS_DIR
from digital_factory.plant.config import names, plural
from digital_factory.policies.planners import DEFAULT_PLANNER, PLANNERS

REPORT_PATH = RUNS_DIR.parent / "docs" / "evaluation.md"
COMMAND = "python -m digital_factory.evaluation"
NO_STOCK = "_no_stock"  # how the name of a plant's config with no stock kept ends

# The seeds on which the advice in Claude's instruction was tried, on one plant or the other, with
# a reviewer written in code, before the runs on Claude. No result file holds this; it is never
# printed.
ADVICE_TRIED_ON = frozenset(range(14)) | frozenset(range(20, 180))

PLANNER_WORDS = {
    "first_come": "puts a new job at the end of the queue: first come, first served.",
    "earliest_due": "puts a new job ahead of the queued jobs that are due later, whatever "
    "resetting the machine costs.",
    "family_batch": "prefers a machine that has a job of the same product family due at about the "
    "same time and puts the new job right after it, which saves resetting the machine. If there is "
    "none, it does as `earliest_due`.",
}
# Each kind of change Claude can make: the head of its column, and what doing it is called.
CHANGE_WORDS = {
    "move_job": ("Moves", "moving a job"),
    "hold_job": ("Holds", "holding a job"),
    "release_job": ("Releases", "releasing a held job"),
    "repair_machine": ("Repairs", "repairing a machine"),
    "set_stock_cover": ("Stock settings", "changing how much stock is kept"),
}


class NoRuns(ValueError):
    """The runs folder holds no finished run to report."""


# Formats -------------------------------------------------------------------


def money(amount: float) -> str:
    """Whole dollars: '$1,235' or '-$1,235'."""
    dollars = round(amount)
    return f"-${-dollars:,}" if dollars < 0 else f"${dollars:,}"


def number(value: float | None) -> str:
    """One decimal, left out when it is zero: '13.8', '42'; '-' for None."""
    return "-" if value is None else f"{value:,.1f}".removesuffix(".0")


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}%"


def code(text: str) -> str:
    return f"`{text}`"


def config_path(config: str) -> str:
    """The config file of a config's name, from the repository root."""
    return f"configs/{config}.toml"


def seed_ranges(seeds: Iterable[int]) -> str:
    """Seeds as the harness's --seeds takes them: '0-19', '0-2,7', '5'."""
    spans: list[list[int]] = []
    for seed in sorted(set(seeds)):
        if spans and seed == spans[-1][1] + 1:
            spans[-1][1] = seed
        else:
            spans.append([seed, seed])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def seeds_named(seeds: Iterable[int]) -> str:
    """'seed 0' or 'seeds 0-19'."""
    found = set(seeds)
    return f"seed{'' if len(found) == 1 else 's'} {seed_ranges(found)}"


def table(header: Sequence[str], rows: Iterable[Sequence[str]], left: int = 1) -> list[str]:
    """A Markdown table, its first `left` columns aligned left and the others right."""
    marks = ["---" if i < left else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(marks) + "|"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


# Runs and groups -----------------------------------------------------------


@dataclass(frozen=True)
class Measure:
    """A column of the plant tables besides profit, from the run's metric `key`."""

    head: str
    key: str
    more_is_better: bool
    percent: bool = False

    def shown(self, value: float | None) -> str:
        return pct(value) if self.percent else number(value)


MEASURES = (
    Measure("On-time delivery", "on_time_delivery_pct", more_is_better=True, percent=True),
    Measure("Mean lateness", "mean_lateness_ticks", more_is_better=False),
    Measure("Fill rate", "fill_rate_pct", more_is_better=True, percent=True),
    Measure("Utilization", "utilization_pct", more_is_better=True, percent=True),
    Measure("Changeovers", "changeover_ticks", more_is_better=False),
    Measure("Downtime", "downtime_ticks", more_is_better=False),
    Measure("Repairs", "repairs", more_is_better=False),
)


@dataclass(frozen=True)
class Run:
    """One stored run: its folder's name and what its `result.json` holds."""

    folder: str
    result: Mapping[str, Any]

    @property
    def config(self) -> str:
        return self.result["config"]

    @property
    def plant(self) -> str:
        """The plant whose table the run is in."""
        return self.config.removesuffix(NO_STOCK)

    @property
    def reviewed(self) -> bool:
        """Whether Claude reviewed the planner's schedule."""
        return self.result["model"] is not None

    @property
    def start(self) -> tuple[int, int]:
        """The seed and the ticks: runs that share them (and the plant) faced the same orders."""
        return self.result["seed"], self.result["ticks"]

    @property
    def metrics(self) -> Mapping[str, Any]:
        return self.result["metrics"]

    @property
    def cost_per_tick(self) -> float:
        turns = self.result["ticks_completed"] + self.result["failed_turns"]
        return self.result["cost"] / max(turns, 1)


@dataclass(frozen=True)
class Group:
    """One decider's runs on one plant config."""

    runs: tuple[Run, ...]

    @property
    def first(self) -> Run:
        return self.runs[0]

    @property
    def planner(self) -> str:
        return self.first.result["planner"]

    @property
    def reviewed(self) -> bool:
        return self.first.reviewed

    @property
    def no_stock(self) -> bool:
        return self.first.config.endswith(NO_STOCK)

    @property
    def label(self) -> str:
        model = self.first.result["model"]
        who = "alone" if model is None else "with Claude's review"
        if model not in (None, DEFAULT_MODEL):
            who += f" ({model})"
        return f"{code(self.planner)} {who}" + (", no stock kept" if self.no_stock else "")

    @property
    def seeds(self) -> list[int]:
        return sorted({run.start[0] for run in self.runs})

    @property
    def starts(self) -> set[tuple[int, int]]:
        return {run.start for run in self.runs}

    @property
    def profits(self) -> list[float]:
        return [run.metrics["profit"] for run in self.runs]

    @property
    def profit(self) -> float:
        return mean(self.profits)

    def mean_of(self, key: str) -> float | None:
        """The mean of a metric over the runs that have it, or None if none does."""
        known = [run.metrics[key] for run in self.runs if run.metrics[key] is not None]
        return mean(known) if known else None

    def on(self, starts: Iterable[tuple[int, int]]) -> "Group | None":
        """The runs with these seeds and ticks only, or None if there are none."""
        wanted = set(starts)
        runs = tuple(run for run in self.runs if run.start in wanted)
        return Group(runs) if runs else None


@dataclass(frozen=True)
class PlantRuns:
    """A plant's groups, the highest mean profit first."""

    name: str
    groups: tuple[Group, ...]

    @property
    def runs(self) -> list[Run]:
        return [run for group in self.groups for run in group.runs]

    @property
    def reviews(self) -> list[Group]:
        return [group for group in self.groups if group.reviewed]

    @property
    def planners(self) -> list[Group]:
        """The planners alone, on the plant as it is."""
        return [g for g in self.groups if not g.reviewed and not g.no_stock]

    @property
    def no_stock(self) -> list[Group]:
        """The planners alone, with no stock kept."""
        return [g for g in self.groups if not g.reviewed and g.no_stock]

    def same_orders(self) -> list[Group]:
        """The groups on the seeds Claude ran on, the highest mean profit first."""
        starts = {start for group in self.reviews for start in group.starts}
        return by_profit(found for group in self.groups if (found := group.on(starts)))


def ticks_named(runs: Iterable[Run]) -> str:
    """'50 ticks', or '12 and 50 ticks' if the runs differ."""
    return names(str(ticks) for ticks in sorted({run.start[1] for run in runs})) + " ticks"


def by_profit(groups: Iterable[Group]) -> list[Group]:
    return sorted(groups, key=lambda g: (-g.profit, g.first.config, g.first.result["who"]))


@dataclass(frozen=True)
class Runs:
    """What a runs folder holds, but for the runs in shadow mode, which are only counted."""

    runs: tuple[Run, ...]
    shadow: int

    def plants(self) -> list[PlantRuns]:
        """The plants, the one with the fewest machines first."""
        deciders: dict[tuple[str, str], list[Run]] = {}
        for run in self.runs:
            deciders.setdefault((run.config, run.result["who"]), []).append(run)
        groups = by_profit(Group(tuple(runs)) for runs in deciders.values())
        plants = [
            PlantRuns(name, tuple(group for group in groups if group.first.plant == name))
            for name in {run.plant for run in self.runs}
        ]
        return sorted(plants, key=lambda p: (len(p.runs[0].metrics["machines"]), p.name))


def load_runs(runs_dir: Path = RUNS_DIR) -> Runs:
    """The finished runs in `runs_dir`, by plant config, decider and seed.

    Raises NoRuns if there is none to report.
    """
    found = [
        Run(path.parent.name, json.loads(path.read_text(encoding="utf-8")))
        for path in runs_dir.glob(f"*/{RESULT_FILE}")
    ]
    runs = [run for run in found if run.result.get("driver") is None]
    if not runs:
        raise NoRuns(f"No {RESULT_FILE} to report in any folder of {runs_dir}: do some runs first.")
    runs.sort(key=lambda run: (run.config, run.result["who"], run.start))
    return Runs(tuple(runs), shadow=len(found) - len(runs))


def write_report(runs_dir: Path = RUNS_DIR, out: Path = REPORT_PATH) -> int:
    """Write the report on the runs in `runs_dir` to `out`; return how many it covers.

    Raises NoRuns if there is none to report.
    """
    found = load_runs(runs_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(found), encoding="utf-8", newline="\n")
    return len(found.runs)


def render(found: Runs) -> str:
    """The report, in Markdown."""
    plants = found.plants()
    sections = [("What was measured", measured(found, plants))]
    sections += [(f"The {plant.name} plant", plant_section(plant)) for plant in plants]
    sections += [
        ("What Claude changed", changes(reviewed_runs(plants))),
        ("Shadow mode", shadow_mode(plants[0])),
        ("Cost", cost(reviewed_runs(plants))),
        ("Limits", limits(found, plants)),
        ("How to reproduce", reproduce(plants)),
    ]
    lines = intro(found, plants) + in_short(plants)
    for position, (title, body) in enumerate(sections, 1):
        lines += [f"## {position}. {title}", "", *body]
    return "\n".join(lines).strip() + "\n"


def reviewed_runs(plants: Sequence[PlantRuns]) -> list[Run]:
    """The runs with Claude's review, in the plants' order."""
    return [run for plant in plants for review in plant.reviews for run in review.runs]


# The opening ---------------------------------------------------------------


def intro(found: Runs, plants: Sequence[PlantRuns]) -> list[str]:
    models = sorted({run.result["model"] for run in reviewed_runs(plants)})
    claude = f"Claude, an AI model ({names(map(code, models))})," if models else "Claude"
    return [
        "# Evaluation report",
        "",
        "This report measures Digital Factory's control logic on an emulated plant: a factory that "
        "exists only in software and works through its customers' orders. Time moves in ticks of "
        "about an hour. Each tick a planner, which is ordinary code, schedules the orders on the "
        f"machines; then {claude} can review that schedule and change it. The report compares the "
        f"planners working alone with Claude's review of a planner's schedule. The default planner "
        f"is {code(DEFAULT_PLANNER)}.",
        "",
        "A run has a seed, a number that fixes its luck: which orders arrive when, and the chance "
        "events that break down worn machines. Runs on the same seed face the same orders.",
        "",
        f"`{COMMAND} report` writes this report from the stored results of "
        f"{plural(len(found.runs), 'run')}, and from nothing else. The same runs give the same "
        "report.",
        "",
    ]


def in_short(plants: Sequence[PlantRuns]) -> list[str]:
    reviews = [(plant, review) for plant in plants for review in plant.reviews]
    lines = [
        f"- **Claude's review on the {plant.name} plant:** {headline(review, plant)}"
        for plant, review in reviews
    ]
    lines += [
        f"- **The planners alone on the {plant.name} plant:** {ranking(plant.planners)}"
        for plant in plants
        if len(plant.planners) > 1
    ]
    lines += [
        f"- **The {plant.name} plant with no stock kept for the products sold from stock:** "
        f"{no_stock_words(row, plant)}"
        for plant in plants
        for row in plant.no_stock
    ]
    costs = [
        f"${mean(run.cost_per_tick for run in review.runs):.3f} a tick on the {plant.name} plant"
        for plant, review in reviews
    ]
    if costs:
        lines.append(f"- **Cost:** Claude's review cost {names(costs)}. The planners cost nothing.")
    return ["In short:", "", *lines, ""] if lines else []


def headline(review: Group, plant: PlantRuns) -> str:
    """What the review made against its planner alone, on the same orders."""
    text = f"{review.label} made {money(review.profit)} on {seeds_named(review.seeds)}"
    alone = own_planner(review, plant)
    same = alone.on(review.starts) if alone is not None else None
    if same is not None and same.starts == review.starts:
        text += f", against {money(same.profit)} for {same.label} on the same orders"
        text += f" ({gap_words(review.profit - same.profit)})"
    return f"{text}. That is {how_many(review)}."


def how_many(review: Group) -> str:
    """How many runs on Claude a row holds, and how little they prove."""
    if len(review.runs) == 1:
        return "one run: an example, not proof of a gain"
    return f"the mean of {len(review.runs)} runs: examples, not proof of a gain"


def own_planner(review: Group, plant: PlantRuns) -> Group | None:
    """The review's planner alone, on the same config."""
    who = (review.first.config, review.planner)
    alone = [g for g in plant.groups if not g.reviewed and (g.first.config, g.planner) == who]
    return alone[0] if alone else None


def gap_words(gap: float) -> str:
    """'$5 more', '$5 less' or 'the same'."""
    if round(gap) == 0:
        return "the same"
    return f"{money(abs(gap))} {'more' if gap > 0 else 'less'}"


# What was measured ---------------------------------------------------------


def measured(found: Runs, plants: Sequence[PlantRuns]) -> list[str]:
    configs: dict[str, list[Group]] = {}
    for plant in plants:
        for group in sorted(plant.groups, key=lambda g: (g.first.config, g.planner)):
            configs.setdefault(group.first.config, []).append(group)
    rows = [
        [
            code(config_path(config)),
            ran(group for group in groups if not group.reviewed),
            ran(group for group in groups if group.reviewed),
            ticks_named(run for group in groups for run in group.runs),
        ]
        for config, groups in configs.items()
    ]
    head = ("Plant config", "Planners alone", "Claude's review", "Length of a run")
    lines = table(head, rows, left=4)
    lines += provenance(found, reviewed_runs(plants)) + incomplete(found)
    return lines + DECIDERS + GLOSSARY


def ran(groups: Iterable[Group]) -> str:
    """Which planners ran on which seeds: '`a` and `b`, seeds 0-19'."""
    by_seeds: dict[str, list[str]] = {}
    for group in groups:
        by_seeds.setdefault(seeds_named(group.seeds), []).append(code(group.planner))
    return "; ".join(f"{names(who)}, {seeds}" for seeds, who in by_seeds.items()) or "not run"


def provenance(found: Runs, reviews: Sequence[Run]) -> list[str]:
    """When each kind of run was done, and on which commit."""
    alone = [run for run in found.runs if not run.reviewed]
    rows = [
        [kind, str(len(runs)), commits(runs), finished(runs)]
        for kind, runs in (("Planners alone", alone), ("Claude's review", reviews))
        if runs
    ]
    lines = table(("Kind of run", "Runs", "Commit measured", "Finished (UTC)"), rows, left=4)
    pair = sorted({run.result["commit"] or "" for run in found.runs})
    if len(pair) == 2 and all(pair):
        lines += [
            "A commit names an exact version of the code. This command shows what changed in the "
            "plant and the planners between the two, or nothing if they are the same: "
            f"`git diff {pair[0][:7]} {pair[1][:7]} -- digital_factory/plant "
            "digital_factory/policies`",
            "",
        ]
    return lines


def commits(runs: Iterable[Run]) -> str:
    """The commits the runs measured, and whether the code had other changes too."""
    found = {(run.result["commit"], bool(run.result["uncommitted_changes"])) for run in runs}
    return ", ".join(
        sorted(
            code(commit or "not recorded") + (" with uncommitted changes" if changed else "")
            for commit, changed in found
        )
    )


def finished(runs: Iterable[Run]) -> str:
    """'2026-12-22 06:00' or '2026-12-22 06:00 to 2026-12-22 07:30'."""
    times = sorted(datetime.fromisoformat(r.result["finished_at"]).astimezone(UTC) for r in runs)
    first, last = (f"{time:%Y-%m-%d %H:%M}" for time in (times[0], times[-1]))
    return first if first == last else f"{first} to {last}"


def incomplete(found: Runs) -> list[str]:
    """The runs that stopped early or whose history has gaps, and the runs left out."""
    stopped = [
        f"Incomplete: {code(run.folder)}, {run.result['ticks_completed']} of "
        f"{plural(run.result['ticks'], 'tick')}: {run.result['stop_reason']}."
        for run in found.runs
        if not run.result["complete"]
    ]
    shadow = [f"Left out: {plural(found.shadow, 'run')} in shadow mode."] if found.shadow else []
    return [" ".join((stopped or ["Every run is complete."]) + shadow), ""]


DECIDERS = [
    "**Who decides.** Every planner turns new orders into jobs, gives each job to a machine that "
    "can make it, makes stock ahead for the products sold from stock, and repairs machines that "
    "are broken, or worn and idle. They differ in where a new job goes in a machine's queue:",
    "",
    *(f"- {code(name)} {words}" for name, words in PLANNER_WORDS.items()),
    "",
    "**Claude's review** comes after the planner, every tick, and its changes are applied: this is "
    "closed-loop control. Claude reads a short overview of the plant and looks up what it wants to "
    "know. If its turn fails, the planner's schedule stands for that tick.",
    "",
]
GLOSSARY = [
    "**The measures.** Some products are made to order and have a due time. The others are sold "
    "from stock, to customers who want them at once.",
    "",
    "- **Profit**: the price of all that was shipped, less penalties for late orders and the costs "
    "of materials, running the plant, holding stock and repairs. Stock and unfinished jobs left at "
    "the end count for nothing.",
    "- **On-time delivery**: of the made-to-order orders that fell due during the run, the share "
    "shipped by their due time. One still open past its due time, or cancelled for being too late, "
    "counts as not on time.",
    "- **Mean lateness**: how many ticks late the orders that shipped late were, on average. Late "
    "orders that never shipped are not in it, and a run that shipped none late is left out of its "
    "row's mean.",
    "- **Fill rate**: of the units that customers ordered from stock, the share delivered. Those "
    "customers don't wait, so the rest are lost sales.",
    "- **Utilization**: units made, as a share of what the machines could have made running "
    "without a break.",
    "- **Changeovers**: time lost resetting machines from one product family (a group of similar "
    "products) to another, in machine-ticks: one machine for one tick.",
    "- **Downtime**: time machines stood broken, in machine-ticks.",
    "- **Repairs**: how many repairs were made, of broken machines and of worn ones. Each costs "
    "money; one made in time can prevent a breakdown.",
    "",
    "Changeovers, downtime and repairs are added up over the plant's machines, and less of any of "
    "them counts as better below. The rows of a table are in order of profit, and each figure is "
    "the mean of the row's runs.",
    "",
]


# The plant sections --------------------------------------------------------


def plant_section(plant: PlantRuns) -> list[str]:
    heads = [measure.head for measure in MEASURES]
    first = " ".join(f"Claude's row is {how_many(review)}." for review in plant.reviews)
    lines = [first or "Claude's review was not run on this plant.", "", plant_words(plant), ""]
    if plant.reviews:
        same = plant.same_orders()
        seeds = seeds_named(seed for review in plant.reviews for seed in review.seeds)
        rows = [[g.label, seed_ranges(g.seeds), money(g.profit), *shown(g)] for g in same]
        lines += [f"**On {seeds}**, where every row faced the same orders:", ""]
        lines += table(("Who decides", "Seeds", "Profit", *heads), rows)
        for review in plant.reviews:
            lines += comparisons(review, same)
    rows = [
        [
            *(g.label, seed_ranges(g.seeds), str(len(g.runs))),
            *map(money, (g.profit, min(g.profits), max(g.profits))),
            *shown(g),
        ]
        for g in plant.groups
    ]
    head = ("Who decides", "Seeds", "Runs", "Mean profit", "Lowest", "Highest", *heads)
    lines += ["**Over all the seeds run:**", "", *table(head, rows)]
    for review in plant.reviews:
        lines += spread(review, plant)
    if len(plant.planners) > 1:
        lines += [f"Of the planners alone, {ranking(plant.planners)}", ""]
    for row in plant.no_stock:
        lines += no_stock(row, plant)
    return lines


def shown(group: Group) -> list[str]:
    return [measure.shown(group.mean_of(measure.key)) for measure in MEASURES]


def plant_words(plant: PlantRuns) -> str:
    metrics = plant.runs[0].metrics
    orders = mean(run.metrics["orders_placed"] for run in plant.runs)
    return (
        f"The plant has {plural(len(metrics['machines']), 'machine')} in "
        f"{plural(len(metrics['groups']), 'machine group')}, each group making its own product "
        f"families. About {orders:,.0f} orders arrive in a run. Its SKUs (the separate products in "
        f"its catalog), prices and costs are in {code(config_path(plant.name))}."
    )


def comparisons(review: Group, rows: Sequence[Group]) -> list[str]:
    """The review against each row with a planner alone, on the orders both had."""
    lines = [f"How {review.label} did against each planner alone, on the same orders:", ""]
    for row in rows:
        ours, theirs = review.on(row.starts), row.on(review.starts)
        if not row.reviewed and ours is not None and theirs is not None:
            lines.append(f"- Against {row.label}: {against(ours, theirs)}")
    return [*lines, ""] if len(lines) > 2 else []


def against(ours: Group, theirs: Group) -> str:
    """The profit and measures of `ours` against those of `theirs`, compared as shown."""
    better, worse = [], []
    for measure in MEASURES:
        a, b = ours.mean_of(measure.key), theirs.mean_of(measure.key)
        if a is None or b is None or round(a, 1) == round(b, 1):
            continue
        text = f"{measure.head.lower()} ({measure.shown(a)} against {measure.shown(b)})"
        (better if (a > b) == measure.more_is_better else worse).append(text)
    parts = [
        f"{gap_words(ours.profit - theirs.profit)} profit "
        f"({money(ours.profit)} against {money(theirs.profit)})",
        *(["better on " + names(better)] if better else []),
        *(["worse on " + names(worse)] if worse else []),
    ]
    return "; ".join(parts) + "."


def spread(review: Group, plant: PlantRuns) -> list[str]:
    """Where the review's profit lies among all the runs of its planner alone."""
    alone = own_planner(review, plant)
    if alone is None or len(alone.runs) == 1:
        return []
    above = sum(profit > review.profit for profit in alone.profits)
    return [
        f"Over its {len(alone.runs)} runs, {alone.label} made from {money(min(alone.profits))} to "
        f"{money(max(alone.profits))}. Of those runs, {above or 'none'} made more than the "
        f"{money(review.profit)} of {review.label}.",
        "",
    ]


def ranking(planners: Sequence[Group]) -> str:
    """The planners by their mean profit, which is how they come."""
    best, *others = planners
    behind = names(f"{code(g.planner)} ({money(g.profit)})" for g in others)
    return (
        f"{code(best.planner)} had the highest mean profit ({money(best.profit)} a run), ahead of "
        f"{behind}."
    )


def no_stock(row: Group, plant: PlantRuns) -> list[str]:
    """What the row with no stock kept shows, over all its seeds and on Claude's."""
    text = (
        "**No stock kept.** One row has one setting changed: no stock is kept for the stock "
        f"families, which are the products sold from stock ({code(config_path(row.first.config))}, "
        f"otherwise the same plant). With it, {no_stock_words(row, plant)}"
    )
    same = plant.same_orders()
    ours = next((group for group in same if group.label == row.label), None)
    if ours is not None:
        text += f" On {seeds_named(ours.seeds)} it made {money(ours.profit)}, {rank(ours, same)}."
    lines = [text, ""]
    if plant.groups[0] is row:
        lines += [
            "Two of the emulated plant's rules favour that setting. Stock is paid for when it is "
            "made and counts for nothing when the run ends. And a customer turned away costs only "
            "that sale: the same orders arrive however well customers are served.",
            "",
        ]
    return lines


def no_stock_words(row: Group, plant: PlantRuns) -> str:
    """Whether the row made the most profit, whom it turned away, and whether Claude reviewed."""
    text = f"{code(row.planner)} alone made {money(row.profit)} a run over "
    text += f"{ticks_named(row.runs)}, {rank(row, plant.groups)}. "
    fill = row.mean_of("fill_rate_pct")
    text += "It turned away every stock customer: its" if fill == 0 else "Its"
    text += f" fill rate was {pct(fill)}."
    if not any(review.no_stock for review in plant.reviews):
        text += " Claude's review was not run with this setting."
    return text


def rank(row: Group, rows: Sequence[Group]) -> str:
    """Whether `row` made more than every other of `rows`, which come by profit."""
    others = [group for group in rows if group.label != row.label]
    if not others:
        return "the only row of the plant's table"
    best = f"{others[0].label}, {money(others[0].profit)}"
    if row.profit > others[0].profit:
        return f"more than any other row of the plant's table (the next best is {best})"
    return f"not more than every other row of the plant's table (the best is {best})"


# What Claude changed, and shadow mode --------------------------------------


def changes(reviews: Sequence[Run]) -> list[str]:
    if not reviews:
        return ["No run on Claude is stored.", ""]
    rows, used = [], set()
    for run in reviews:
        found = run.result["comparison"]
        share, ticks = found["unchanged_pct"], found["ticks"]
        still = "-" if share is None else f"{pct(share)} ({round(share * ticks / 100)} of {ticks})"
        counts = [found["changes"][kind] for kind in CHANGE_WORDS]
        used |= {kind for kind in CHANGE_WORDS if found["changes"][kind]}
        rows.append([run.plant, *map(str, (run.start[0], *counts, found["refused"])), still])
    heads = [head for head, _ in CHANGE_WORDS.values()]
    unused = [words for kind, (_, words) in CHANGE_WORDS.items() if kind not in used]
    return [
        "Claude may change the planner's schedule only by "
        f"{names(words for _, words in CHANGE_WORDS.values())}. It never creates or cancels a job. "
        "These are the changes it made in each run:",
        "",
        *table(("Plant", "Seed", *heads, "Refused", "Ticks with no change"), rows),
        "Moves include the ones Claude tried and undid: the try and the move back both count. "
        "Repairs are Claude's own, on top of the planner's. Refused changes are those the plant "
        "did not accept.",
        "",
        *([f"Never used in these runs: {names(unused)}.", ""] if unused else []),
    ]


def shadow_mode(plant: PlantRuns) -> list[str]:
    return [
        "In shadow mode a planner runs the plant alone while Claude reviews every tick on a copy "
        "of it, so what Claude would change is recorded and never applied. To run it, use "
        f"`{COMMAND} shadow --config {config_path(plant.name)} --paid`, which calls Claude and is "
        "billed.",
        "",
    ]


# Cost ----------------------------------------------------------------------


def cost(reviews: Sequence[Run]) -> list[str]:
    free = "The planners are code: they call no AI model and cost nothing."
    if not reviews:
        return [f"{free} No run on Claude is stored.", ""]
    rows = []
    for run in reviews:
        result, tokens = run.result, run.result["tokens"]
        spent = [f"${result['cost']:.2f}", f"${run.cost_per_tick:.3f}"]
        sizes = [f"{tokens['requests']:,}", f"{tokens['largest_prompt']:,}"]
        failed = str(result["failed_turns"])
        rows.append([run.plant, code(result["model"]), str(run.start[0]), *spent, *sizes, failed])
    head = ("Plant", "Model", "Seed", "Cost of the run", "Cost a tick", "Requests")
    return [
        f"{free} Claude's review is billed by the tokens (pieces of words) it reads and writes:",
        "",
        *table((*head, "Largest prompt (tokens)", "Failed turns"), rows, left=2),
        f"Together: ${sum(run.result['cost'] for run in reviews):.2f}. The costs are worked out "
        "from the tokens the Claude API reported and its list prices. Claude makes one or more "
        "requests a tick, as it looks things up and makes changes; the largest prompt is the most "
        "it was sent in one request. What it is sent depends on the orders and machines that need "
        "attention, not on how many SKUs the plant has. A failed turn is a tick whose review "
        "failed, so that the planner's schedule stood.",
        "",
    ]


# Limits and how to reproduce -----------------------------------------------


def limits(found: Runs, plants: Sequence[PlantRuns]) -> list[str]:
    lines = [
        f"- **Short runs.** A run stops after {ticks_named(found.runs)}. What its schedule would "
        "earn later isn't counted, for better or worse.",
        "- **An emulated plant with invented rules.** Its orders, prices, costs and breakdowns are "
        "made up. No company's data is in it.",
        "- **Nothing here has been validated against a real plant.** The tests check that the "
        "software follows its own rules.",
        "- **One step per order.** An order is made on one machine, in one step. The plant has no "
        "products that pass through several machines.",
    ]
    return review_limits(plants) + lines + [""]


def review_limits(plants: Sequence[PlantRuns]) -> list[str]:
    """The limits of the runs on Claude, if there are any."""
    counts = [
        f"{plural(len(reviewed_runs([plant])), 'run')} on the {plant.name} plant"
        for plant in plants
        if plant.reviews
    ]
    if not counts:
        return []
    lines = [
        f"- **Few runs on Claude.** Claude's review has {names(counts)}. That is too few to show "
        "a gain that would hold on other seeds.",
        "- **Claude's answers vary.** The same run done again can bring other changes, another "
        "profit and another cost. A planner's run repeats exactly.",
    ]
    tried = {run.start[0] for run in reviewed_runs(plants)} & ADVICE_TRIED_ON
    if tried:
        lines.append(
            "- **Claude's instructions had met these orders before.** Before the runs on Claude, "
            "the advice in its instructions was tried out with a stand-in: a reviewer that follows "
            f"fixed rules, written in code. The seeds used for that include {seeds_named(tried)}. "
            "So Claude's results here may look better than they would on seeds the advice was "
            "never tried on."
        )
    return lines


def reproduce(plants: Sequence[PlantRuns]) -> list[str]:
    lines = [
        "Run these from the repository root, after the README's setup. A run already stored in "
        "`runs/` is skipped.",
        "",
    ]
    free = [command for plant in plants for command in planner_commands(plant)]
    if free:
        lines += ["Free, the planners alone:", "", "```bash", *free, "```", ""]
    paid = [review_command(review) for plant in plants for review in plant.reviews]
    if paid:
        lines += [
            "**Paid**, Claude's review. These call the Claude API, which is billed, and need "
            "credentials for it. Without `--paid` they do nothing.",
            "",
            "```bash",
            *paid,
            "```",
            "",
            "Claude's numbers will differ from run to run. On another commit than "
            f"{commits(reviewed_runs(plants))} they may differ more, because Claude's instructions "
            "or tools may have changed.",
            "",
        ]
    return [*lines, "Then write this report:", "", "```bash", f"{COMMAND} report", "```"]


def planner_commands(plant: PlantRuns) -> list[str]:
    """The `run` commands of the planners alone: one for all of them where they share seeds."""
    found: dict[tuple[str, str], set[str]] = {}
    for group in plant.groups:
        if not group.reviewed:
            options = f"--seeds {seed_ranges(group.seeds)} --ticks {group.first.start[1]}"
            found.setdefault((config_path(group.first.config), options), set()).add(group.planner)
    return [
        f"{COMMAND} run --config {config} --who {who} {options}"
        for (config, options), planners in sorted(found.items())
        for who in (["planners"] if planners == set(PLANNERS) else sorted(planners))
    ]


def review_command(review: Group) -> str:
    seed_and_ticks = f"--seeds {seed_ranges(review.seeds)} --ticks {review.first.start[1]}"
    return (
        f"{COMMAND} run --config {config_path(review.first.config)} --who agent --planner "
        f"{review.planner} --model {review.first.result['model']} {seed_and_ticks} --paid"
    )
