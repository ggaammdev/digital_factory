"""The evaluation report, `docs/evaluation.md`, written from the stored runs alone.

`python -m digital_factory.evaluation report` reads the `result.json` of every
run folder under `runs/`, as the harness wrote them, and nothing else: not the
plant files, not the spend ledger, not the config files and not the clock.
Every number, date, commit, seed and model in the report comes from those
files, and so does every sentence that compares two deciders, so the report
changes when the runs do. The same runs give the same bytes.

Only runs that can be compared are reported: complete ones of the harness's
default length by the dispatch planners, and of Claude's review only paid ones
in closed-loop control, on the default model and planner. The report names the runs it leaves out.

A `Group` is one decider's runs on one plant config: a planner alone, or the
default planner with Claude's review. It is one row of a plant's table. The
runs on a config named `<plant>_no_stock` are rows of `<plant>`'s table, since
only the stock kept differs.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.agent.control import DEFAULT_MODEL
from digital_factory.evaluation.harness import DEFAULT_TICKS, RESULT_FILE, RUNS_DIR
from digital_factory.plant.config import names, plural
from digital_factory.policies.registry import DISPATCH_PLANNERS, REVIEWED_PLANNER

REPORT_PATH = RUNS_DIR.parent / "docs" / "evaluation.md"
COMMAND = "python -m digital_factory.evaluation"
NO_STOCK = "_no_stock"  # how the name of a plant's config with no stock kept ends

# By plant config, the seeds on which the advice in Claude's instruction was tried, with a reviewer
# written in code, before the runs on Claude. No result file holds this. The large plant has none:
# the advice was tried on an earlier version of it, which had other orders.
ADVICE_TRIED_ON = {"small": frozenset(range(14)) | frozenset(range(20, 180))}

PLANNER_WORDS = {
    "first_come": "takes the machine with the least queued work and puts the job at the end of its "
    "queue: first come, first served.",
    "earliest_due": "takes the same machine, but puts the job ahead of the queued jobs that are "
    "due later, whatever resetting the machine costs.",
    "family_batch": "prefers a machine that has a job of the same product family due at about the "
    "same time and puts the job right after it, which saves resetting the machine. If there is "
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
    """The runs folder holds no run to report."""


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
    def reviewed(self) -> bool:
        """Whether Claude reviewed the planner's schedule."""
        return self.result["model"] is not None

    @property
    def seed(self) -> int:
        return self.result["seed"]

    @property
    def metrics(self) -> Mapping[str, Any]:
        return self.result["metrics"]

    @property
    def left_out(self) -> str | None:
        """Why the run can't be compared with the others, or None if it is reported."""
        result = self.result
        if result.get("driver") is not None:
            return "in shadow mode, where the planner alone runs the plant"
        if not result["complete"]:
            return "incomplete"
        if result["ticks"] != DEFAULT_TICKS:
            return f"not {DEFAULT_TICKS} ticks long"
        if self.reviewed and not result["paid"]:
            return "by a stand-in for Claude"
        if result["planner"] not in DISPATCH_PLANNERS:
            return "by a planner this report doesn't cover"
        wanted = (DEFAULT_MODEL, REVIEWED_PLANNER)
        if self.reviewed and (result["model"], result["planner"]) != wanted:
            return "on another model or planner than the default"
        return None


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
    def config(self) -> str:
        return self.first.config

    @property
    def no_stock(self) -> bool:
        return self.config.endswith(NO_STOCK)

    @property
    def label(self) -> str:
        who = "with Claude's review" if self.reviewed else "alone"
        return f"{code(self.planner)} {who}" + (", no stock kept" if self.no_stock else "")

    @property
    def seeds(self) -> list[int]:
        return [run.seed for run in self.runs]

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

    def on(self, seeds: Sequence[int]) -> "Group | None":
        """The runs on these seeds, or None if there isn't one on each."""
        runs = tuple(run for run in self.runs if run.seed in seeds)
        return Group(runs) if len(runs) == len(seeds) else None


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

    def alone(self, planner: str, no_stock: bool) -> Group | None:
        """The row of this planner alone, with no stock kept or not."""
        rows = self.no_stock if no_stock else self.planners
        return next((group for group in rows if group.planner == planner), None)

    def same_orders(self, review: Group) -> list[Group]:
        """The groups with a run on each of the review's seeds, on those: by mean profit."""
        return by_profit(found for group in self.groups if (found := group.on(review.seeds)))


def by_profit(groups: Iterable[Group]) -> list[Group]:
    """The highest mean profit first."""
    return sorted(groups, key=lambda g: (-g.profit, g.config, g.first.result["who"]))


def load_runs(runs_dir: Path = RUNS_DIR) -> tuple[list[Run], list[Run]]:
    """The runs in `runs_dir` to report, and those left out, by plant config, decider and seed.

    Raises NoRuns if there is none to report.
    """
    found = [
        Run(path.parent.name, json.loads(path.read_text(encoding="utf-8")))
        for path in runs_dir.glob(f"*/{RESULT_FILE}")
    ]
    found.sort(key=lambda run: (run.config, run.result["who"], run.seed))
    runs = [run for run in found if run.left_out is None]
    if not runs:
        raise NoRuns(f"No complete run of {DEFAULT_TICKS} ticks to report in {runs_dir}.")
    return runs, [run for run in found if run.left_out is not None]


def by_decider(runs: Iterable[Run]) -> list[Group]:
    deciders: dict[tuple[str, str], list[Run]] = {}
    for run in runs:
        deciders.setdefault((run.config, run.result["who"]), []).append(run)
    return [Group(tuple(its_runs)) for its_runs in deciders.values()]


def by_plant(runs: Iterable[Run]) -> list[PlantRuns]:
    """The plants, the one with the fewest machines first."""
    found: dict[str, list[Group]] = {}
    for group in by_profit(by_decider(runs)):
        found.setdefault(group.config.removesuffix(NO_STOCK), []).append(group)
    plants = [PlantRuns(name, tuple(groups)) for name, groups in found.items()]
    return sorted(plants, key=lambda p: (len(p.runs[0].metrics["machines"]), p.name))


def write_report(runs_dir: Path = RUNS_DIR, out: Path = REPORT_PATH) -> int:
    """Write the report on the runs in `runs_dir` to `out`; return how many it covers.

    Raises NoRuns if there is none to report.
    """
    runs, left_out = load_runs(runs_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(by_plant(runs), left_out), encoding="utf-8", newline="\n")
    return len(runs)


def render(plants: Sequence[PlantRuns], left_out: Sequence[Run]) -> str:
    """The report, in Markdown."""
    reviews = reviewed_runs(plants)
    sections = [("What was measured", measured(plants) + selection(left_out) + EXPLAINED)]
    sections += [(f"The {plant.name} plant", plant_section(plant)) for plant in plants]
    sections += [
        ("What Claude changed", changes(reviews)),
        ("Shadow mode", shadow_mode(plants[0])),
        ("Cost", cost(reviews)),
        ("Limits", limits(plants)),
        ("How to reproduce", reproduce(plants)),
    ]
    lines = intro(plants) + in_short(plants)
    for position, (title, body) in enumerate(sections, 1):
        lines += [f"## {position}. {title}", "", *body]
    return "\n".join(lines).strip() + "\n"


def reviewed_runs(plants: Sequence[PlantRuns]) -> list[Run]:
    """The runs with Claude's review, in the plants' order."""
    return [run for plant in plants for review in plant.reviews for run in review.runs]


# The opening ---------------------------------------------------------------


def intro(plants: Sequence[PlantRuns]) -> list[str]:
    count = sum(len(plant.runs) for plant in plants)
    return [
        "# Evaluation report",
        "",
        "This report measures Digital Factory's control logic on an emulated plant: a factory that "
        "exists only in software and works through its customers' orders. Time moves in ticks of "
        "about an hour. Each tick a planner, which is ordinary code, schedules the orders on the "
        f"machines; then Claude, an AI model ({code(DEFAULT_MODEL)}), can review that schedule and "
        "change it. The report compares the planners working alone with Claude's review of a "
        f"planner's schedule. The default planner is {code(REVIEWED_PLANNER)}.",
        "",
        "A run has a seed, a number that fixes its luck: which orders arrive when, and the chance "
        "events that break down worn machines. Runs on the same seed face the same orders.",
        "",
        f"`{COMMAND} report` writes this report from the stored results of {plural(count, 'run')}, "
        "and from nothing else. The same runs give the same report.",
        "",
    ]


def in_short(plants: Sequence[PlantRuns]) -> list[str]:
    reviews = [(plant, review) for plant in plants for review in plant.reviews]
    lines = [
        f"- **Claude's review on the {review.config} plant:** {headline(review, plant)}"
        for plant, review in reviews
    ]
    lines += [
        f"- **The planners alone on the {plant.name} plant:** {ranked}"
        for plant in plants
        if (ranked := ranking(plant.planners))
    ]
    lines += [
        f"- **The {plant.name} plant with no stock kept for the products sold from stock:** "
        f"{no_stock_words(row, plant)}"
        for plant in plants
        for row in plant.no_stock
    ]
    costs = [
        f"${mean(run.result['cost'] for run in review.runs) / DEFAULT_TICKS:.3f} a tick on the "
        f"{review.config} plant"
        for _, review in reviews
    ]
    if costs:
        lines.append(f"- **Cost:** Claude's review cost {names(costs)}. The planners cost nothing.")
    return ["In short:", "", *lines, ""] if lines else []


def headline(review: Group, plant: PlantRuns) -> str:
    """What the review made against its planner alone, on the same orders."""
    text = f"{review.label} made {money(review.profit)} on {seeds_named(review.seeds)}"
    alone = plant.alone(review.planner, review.no_stock)
    if alone is not None and (alone := alone.on(review.seeds)) is not None:
        text += f", against {money(alone.profit)} for {alone.label} on the same orders"
        text += f" ({gap_words(review.profit - alone.profit)})"
    return f"{text}. That is {how_many(review)}."


def how_many(review: Group) -> str:
    """How many runs on Claude a row holds, and how little they prove."""
    if len(review.runs) == 1:
        return "one run: an example, not proof of a gain"
    return f"the mean of {len(review.runs)} runs: examples, not proof of a gain"


def gap_words(gap: float) -> str:
    """'$5 more', '$5 less' or 'the same'."""
    if round(gap) == 0:
        return "the same"
    return f"{money(abs(gap))} {'more' if gap > 0 else 'less'}"


# What was measured ---------------------------------------------------------


def measured(plants: Sequence[PlantRuns]) -> list[str]:
    rows = []
    for plant in plants:
        groups = sorted(plant.groups, key=lambda group: group.planner)
        for config in sorted({group.config for group in groups}):
            alone, reviewed = (
                ran(g for g in groups if g.config == config and g.reviewed == by_claude)
                for by_claude in (False, True)
            )
            rows.append([code(config_path(config)), alone, reviewed, f"{DEFAULT_TICKS} ticks"])
    head = ("Plant config", "Planners alone", "Claude's review", "Length of a run")
    return table(head, rows, left=4) + provenance(plants)


def ran(groups: Iterable[Group]) -> str:
    """Which planners ran on which seeds: '`a` and `b`, seeds 0-19'."""
    by_seeds: dict[str, list[str]] = {}
    for group in groups:
        by_seeds.setdefault(seeds_named(group.seeds), []).append(code(group.planner))
    return "; ".join(f"{names(who)}, {seeds}" for seeds, who in by_seeds.items()) or "none"


def provenance(plants: Sequence[PlantRuns]) -> list[str]:
    """When each kind of run was done, and on which commit."""
    every = [run for plant in plants for run in plant.runs]
    alone, reviews = [run for run in every if not run.reviewed], reviewed_runs(plants)
    rows = [
        [kind, str(len(runs)), commits(runs), finished(runs)]
        for kind, runs in (("Planners alone", alone), ("Claude's review", reviews))
        if runs
    ]
    lines = table(("Kind of run", "Runs", "Commit measured", "Finished (UTC)"), rows, left=4)
    by_time = sorted(every, key=lambda run: run.result["finished_at"])
    pair = list(dict.fromkeys(run.result["commit"] or "" for run in by_time))  # the older first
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
    changed = " with uncommitted changes"
    found = {
        code(result["commit"] or "not recorded")
        + (changed if result["uncommitted_changes"] else "")
        for result in (run.result for run in runs)
    }
    return ", ".join(sorted(found))


def finished(runs: Iterable[Run]) -> str:
    """'2026-12-22 06:00' or '2026-12-22 06:00 to 2026-12-22 07:30'."""
    times = sorted(datetime.fromisoformat(r.result["finished_at"]).astimezone(UTC) for r in runs)
    first, last = (f"{time:%Y-%m-%d %H:%M}" for time in (times[0], times[-1]))
    return first if first == last else f"{first} to {last}"


def selection(left_out: Sequence[Run]) -> list[str]:
    """Which runs are reported, and the stored ones that aren't, by the reason."""
    lines = [
        f"Only complete runs of {DEFAULT_TICKS} ticks are reported, and of Claude's review only "
        f"those on {code(DEFAULT_MODEL)} and {code(REVIEWED_PLANNER)}."
        + ("" if left_out else " No stored run is left out."),
        "",
    ]
    for reason in sorted({run.left_out for run in left_out}):
        groups = by_decider(run for run in left_out if run.left_out == reason)
        found = [
            f"{code(g.first.folder.rpartition('__')[0])}, {seeds_named(g.seeds)}" for g in groups
        ]
        lines.append(f"- Left out, {reason}: {'; '.join(found)}.")
    return [*lines, ""] if left_out else lines


EXPLAINED = [
    "**Who decides.** Every planner turns new orders into jobs, gives each job to a machine that "
    "can make it, makes stock ahead for the products sold from stock, and repairs machines that "
    "are broken, or worn and idle. They differ in which machine gets a new job and where in its "
    "queue it goes:",
    "",
    *(f"- {code(name)} {words}" for name, words in PLANNER_WORDS.items()),
    "",
    "**Claude's review** comes after the planner, every tick, and its changes are applied: this is "
    "closed-loop control. Claude reads a short overview of the plant and looks up what it wants to "
    "know. If its turn fails, the planner's schedule stands for that tick, with any change Claude "
    "made before the failure.",
    "",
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
    first = first or "This report has no run of Claude's review on this plant."
    lines = [first, "", plant_words(plant), ""]
    for review in plant.reviews:
        same = plant.same_orders(review)
        rows = [[g.label, seed_ranges(g.seeds), money(g.profit), *shown(g)] for g in same]
        lines += [f"**On {seeds_named(review.seeds)}**, where every row faced the same orders:", ""]
        lines += table(("Who decides", "Seeds", "Profit", *heads), rows)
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
    if ranked := ranking(plant.planners):
        lines += [f"Of the planners alone, {ranked}", ""]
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
    """The review against each row with a planner alone, on the same orders."""
    lines = [f"- Against {g.label}: {against(review, g)}" for g in rows if not g.reviewed]
    head = f"How {review.label} did against each planner alone, on the same orders:"
    return [head, "", *lines, ""] if lines else []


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
    """Where the review's profit lies among all the runs of its planner alone, and how much its
    seeds gave it to fix."""
    alone = plant.alone(review.planner, review.no_stock)
    if alone is None or len(alone.runs) == 1:
        return []
    above = sum(profit > review.profit for profit in alone.profits)
    return [
        f"Over its {len(alone.runs)} runs, {alone.label} made from {money(min(alone.profits))} to "
        f"{money(max(alone.profits))}. Of those runs, {above or 'none'} made more than the "
        f"{money(review.profit)} of {review.label}.{to_fix(review, alone)}",
        "",
    ]


def to_fix(review: Group, alone: Group) -> str:
    """Whether lateness cost the planner alone more on the review's seeds than on all it ran on:
    that is what a review can win back, so it says if those seeds favour Claude."""
    same = alone.on(review.seeds)
    if same is None or same.seeds == alone.seeds:
        return ""
    here, usual = (group.mean_of("penalties") or 0 for group in (same, alone))
    if money(here) == money(usual):
        return ""
    than = "more" if here > usual else "less"
    return (
        f" On {seeds_named(review.seeds)}, late orders cost {alone.label} {money(here)} in "
        f"penalties, against {money(usual)} a run over all its seeds, so a review had {than} than "
        "usual to win back there."
    )


def ranking(planners: Sequence[Group]) -> str:
    """Which of the planners, which come by mean profit, made the most; '' if they can't be
    ranked: there is only one, or they ran on different seeds."""
    if len(planners) < 2 or any(group.seeds != planners[0].seeds for group in planners):
        return ""
    most = money(planners[0].profit)
    best = names(code(group.planner) for group in planners if money(group.profit) == most)
    others = [f"{code(g.planner)} ({money(g.profit)})" for g in planners if money(g.profit) != most]
    ahead = f", ahead of {names(others)}" if others else ""
    return f"{best} had the highest mean profit ({most} a run){ahead}."


def no_stock(row: Group, plant: PlantRuns) -> list[str]:
    """What the row with no stock kept shows, over all its seeds and on Claude's."""
    text = (
        "**No stock kept.** One row has one setting changed: no stock is kept for the stock "
        f"families, which are the products sold from stock ({code(config_path(row.config))}, "
        f"otherwise the same plant). With it, {no_stock_words(row, plant)}"
    )
    for review in plant.reviews:
        if (ours := row.on(review.seeds)) is not None:
            made = against_stock(ours, plant.same_orders(review))
            text += f" On {seeds_named(ours.seeds)} it made {made}."
    won = all(group is row or group.profit < row.profit for group in plant.groups)
    return [text, "", *(why_no_stock(row, plant) if won and len(plant.groups) > 1 else [])]


def why_no_stock(row: Group, plant: PlantRuns) -> list[str]:
    """Why keeping no stock may have made the most, with on-time delivery if that rose."""
    text = "Two of the emulated plant's rules help this setting:"
    stocked = plant.alone(row.planner, no_stock=False)
    ours, theirs = (g.mean_of("on_time_delivery_pct") or 0 if g else 0 for g in (row, stocked))
    if stocked is not None and stocked.seeds == row.seeds and round(ours, 1) > round(theirs, 1):
        text = (
            "The likely main reason is that no machine time goes to making stock, so more "
            f"made-to-order orders ship on time: {pct(ours)}, against {pct(theirs)} for "
            f"{stocked.label}. Two of the emulated plant's rules help too:"
        )
    return [
        f"{text} stock left at the end of a run counts for nothing, and a customer turned away "
        "costs only that sale, never a later one. This is an explanation that fits the figures, "
        "not something the runs prove.",
        "",
    ]


def no_stock_words(row: Group, plant: PlantRuns) -> str:
    """Whether the row made the most profit, whom it turned away, and whether Claude reviewed."""
    text = f"on average over runs of {DEFAULT_TICKS} ticks, {code(row.planner)} alone made "
    text += f"{against_stock(row, plant.groups)}. "
    fill = row.mean_of("fill_rate_pct")
    text += "It turned away every stock customer: its" if fill == 0 else "Its"
    text += f" fill rate was {pct(fill)}."
    if not any(review.no_stock for review in plant.reviews):
        text += " This report has no run of Claude's review with this setting."
    return text


def against_stock(row: Group, rows: Sequence[Group]) -> str:
    """What `row`, with no stock kept, made against its planner with stock, and whether that is the
    most of `rows`, which come by mean profit."""
    text = money(row.profit)
    others = [group for group in rows if group.label != row.label]
    for g in others:
        if (g.planner, g.reviewed, g.seeds) == (row.planner, False, row.seeds):
            text += f", against {money(g.profit)} with stock ({gap_words(row.profit - g.profit)})"
    if others and row.profit > others[0].profit:
        best = f"{others[0].label}, {money(others[0].profit)}"
        text += f": more than any other row of the plant's table (the next best is {best})"
    return text


# What Claude changed, shadow mode and cost --------------------------------


def changes(reviews: Sequence[Run]) -> list[str]:
    if not reviews:
        return ["This report has no run on Claude.", ""]
    rows = []
    for run in reviews:
        found = run.result["comparison"]
        share, ticks = found["unchanged_pct"], found["ticks"]
        still = f"{pct(share)} ({round(share * ticks / 100)} of {ticks})"
        counts = [str(run.metrics["claude_changes"][kind]) for kind in CHANGE_WORDS]
        rows.append([run.config, str(run.seed), *counts, str(found["refused"]), still])
    heads = [head for head, _ in CHANGE_WORDS.values()]
    unused = [
        words
        for kind, (_, words) in CHANGE_WORDS.items()
        if not any(run.metrics["claude_changes"][kind] for run in reviews)
    ]
    return [
        "Claude may change the planner's schedule only by "
        f"{names(words for _, words in CHANGE_WORDS.values())}. It never creates or cancels a job. "
        "These are the changes it made in each run:",
        "",
        *table(("Plant", "Seed", *heads, "Refused", "Ticks with no change"), rows),
        "Moves include the ones Claude tried and undid: the try and the move back both count. "
        "Repairs are Claude's own, on top of the planner's. Refused changes are those the plant "
        "did not accept. The last two columns count the turns Claude completed, not failed ones.",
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


def cost(reviews: Sequence[Run]) -> list[str]:
    free = "The planners are code: they call no AI model and cost nothing."
    if not reviews:
        return [f"{free} This report has no run on Claude.", ""]
    rows = []
    for run in reviews:
        result, tokens = run.result, run.result["tokens"]
        spent = [f"${result['cost']:.2f}", f"${result['cost'] / DEFAULT_TICKS:.3f}"]
        sizes = [f"{tokens['requests']:,}", f"{tokens['largest_prompt']:,}"]
        failed = str(result["failed_turns"])
        rows.append([run.config, code(result["model"]), str(run.seed), *spent, *sizes, failed])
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
        "failed: the planner's schedule stood, with any change Claude made before the failure.",
        "",
    ]


# Limits and how to reproduce -----------------------------------------------


def limits(plants: Sequence[PlantRuns]) -> list[str]:
    counts = [
        f"{plural(len(reviewed_runs([plant])), 'run')} on the {plant.name} plant"
        for plant in plants
        if plant.reviews
    ]
    lines = []
    if counts:
        lines += [
            f"- **Few runs on Claude.** Claude's review has {names(counts)}. That is too few to "
            "show a gain that would hold on other seeds.",
            "- **Claude's answers vary.** The same run done again can bring other changes, another "
            "profit and another cost. A planner's run repeats exactly.",
        ]
    for plant in plants:
        seeds = {run.seed for run in reviewed_runs([plant])}
        if tried := seeds & ADVICE_TRIED_ON.get(plant.name, frozenset()):
            lines.append(
                f"- **Claude's instructions had met the {plant.name} plant's orders before.** "
                "Before the runs on Claude, the advice in its instructions was tried out with a "
                "stand-in: a reviewer that follows fixed rules, written in code. The seeds used "
                f"for that on this plant include {seeds_named(tried)}. So Claude's result there "
                "may look better than it would on seeds the advice was never tried on."
            )
    return [
        *lines,
        f"- **Short runs.** A run stops after {DEFAULT_TICKS} ticks. What its schedule would "
        "earn later isn't counted, for better or worse. Every run also starts with an empty "
        "plant, so its queues are shorter and fewer orders are late than after a longer time.",
        "- **An emulated plant with invented rules.** Its orders, prices, costs and breakdowns are "
        "made up. No company's data is in it.",
        "- **Nothing here has been validated against a real plant.** The tests check that the "
        "software follows its own rules.",
        "- **One step per order.** An order is made on one machine, in one step. The plant has no "
        "products that pass through several machines.",
        "",
    ]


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
            options = f"--seeds {seed_ranges(group.seeds)} --ticks {DEFAULT_TICKS}"
            found.setdefault((config_path(group.config), options), set()).add(group.planner)
    return [
        f"{COMMAND} run --config {config} --who {who} {options}"
        for (config, options), planners in sorted(found.items())
        for who in (["planners"] if planners == set(DISPATCH_PLANNERS) else sorted(planners))
    ]


def review_command(review: Group) -> str:
    return (
        f"{COMMAND} run --config {config_path(review.config)} --who agent "
        f"--planner {REVIEWED_PLANNER} --model {DEFAULT_MODEL} --seeds {seed_ranges(review.seeds)} "
        f"--ticks {DEFAULT_TICKS} --paid"
    )
