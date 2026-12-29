"""The stored runs as the evaluation report compares them.

Two planners are only ever compared on the same orders. So the planners' runs
on a plant are sorted into sets (`RunSet`) in which every planner ran the same
seeds for the same number of ticks. A set needs the three planners the report is
about: the RL planner and the two it is measured against (`COMPARED`). The
other planners are in a set only on seeds that every planner ran, so that a few
runs more don't split it. The runs on a config named `<plant>_no_stock` are
among the plant's, since only the stock kept differs. Those on one named
`<plant>_cover<N>`, the plant at a stock cover of N ticks, are kept apart from
them, in `Covers`: only one section of the report is about them.

`load_evidence` reads the `result.json` of every run folder. What can't be
compared is left out, with the reason.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from digital_factory.agent.claude import DEFAULT_MODEL
from digital_factory.evaluation.harness import DEFAULT_TICKS, RESULT_FILE, RUNS_DIR
from digital_factory.evaluation.report_text import code, config_path, money, more, spans
from digital_factory.plant.config import PlantConfig, has_cover_name, load, names
from digital_factory.policies.policy_files import has_policy
from digital_factory.policies.registry import PLANNER_NAMES, REVIEWED_PLANNER, RL_PLANNER

NO_STOCK = "_no_stock"  # how the name of a plant's config with no stock kept ends
COVER = "_cover"  # what stands between the plant and the ticks in a name `has_cover_name` knows
# By plant config, the stock cover chosen for it, which has a config file. `report_stock.py` says
# how it was chosen. The files alone don't tell: anybody may add one for another cover.
CHOSEN_COVER = {"small": 18, "large": 18}
# Those the RL planner is measured against: the best dispatch rule, and deciding again every tick
# without a trained network.
RULE, HAND_SET = "family_batch", "hand_set"
COMPARED = {RL_PLANNER, RULE, HAND_SET}
SET_HEADS = ("Plant", "Ticks", "Seeds")  # how a table names a set of runs


class NoRuns(ValueError):
    """The runs folder holds no run to report."""


@dataclass(frozen=True)
class Run:
    """One stored run: its folder's name, what its `result.json` holds, and the parts of that by
    which runs are sorted."""

    folder: str
    result: Mapping[str, Any]
    config: str
    who: str
    planner: str
    seed: int
    ticks: int

    @classmethod
    def read(cls, path: Path) -> "Run":
        result = json.loads(path.read_text(encoding="utf-8"))
        parts = (result[key] for key in ("config", "who", "planner", "seed", "ticks"))
        return cls(path.parent.name, result, *parts)

    @property
    def plant(self) -> str:
        return self.config.removesuffix(NO_STOCK)

    @property
    def chat(self) -> bool:
        """Whether it is a check of the chat, which has messages and no metrics."""
        return "messages" in self.result

    @property
    def metrics(self) -> Mapping[str, Any]:
        return self.result["metrics"]


@dataclass(frozen=True)
class Group:
    """One decider's runs on a plant config, by seed: a planner alone, or with Claude's review."""

    runs: tuple[Run, ...]

    @property
    def planner(self) -> str:
        return self.runs[0].planner

    @property
    def no_stock(self) -> bool:
        return self.runs[0].config.endswith(NO_STOCK)

    @property
    def label(self) -> str:
        """How a table names the row."""
        if self.runs[0].result["model"] is not None:
            return f"{code(self.planner)} with Claude's review"
        extra = ", the RL planner" if self.planner == RL_PLANNER else ""
        return code(self.planner) + (", no stock kept" if self.no_stock else extra)

    @property
    def seeds(self) -> list[int]:
        return [run.seed for run in self.runs]

    @property
    def profits(self) -> list[float]:
        return [run.metrics["profit"] for run in self.runs]

    @property
    def profit(self) -> float:
        return mean(self.profits)

    @property
    def fill(self) -> float:
        return self.mean("fill_rate_pct")

    def mean(self, key: str) -> float:
        return mean(run.metrics[key] for run in self.runs)

    def on(self, seeds: Sequence[int]) -> "Group":
        return Group(tuple(run for run in self.runs if run.seed in seeds))


@dataclass(frozen=True)
class Comparison:
    """Two groups on the same seeds, and how much more `ours` made. The differences are between
    the figures as they are shown, so a reader who subtracts them gets the same."""

    ours: Group
    theirs: Group

    @property
    def gaps(self) -> dict[int, int]:
        """By seed, how much more `ours` made, in $."""
        pairs = zip(self.ours.seeds, self.ours.profits, self.theirs.profits, strict=True)
        return {seed: round(ours) - round(theirs) for seed, ours, theirs in pairs}

    @property
    def gap(self) -> int:
        return round(self.ours.profit) - round(self.theirs.profit)

    @property
    def share(self) -> float | None:
        """The difference in percent of what `theirs` made; None if that wasn't a profit."""
        made = self.theirs.profit
        return 100 * (self.ours.profit / made - 1) if made > 0 else None

    @property
    def points(self) -> float:
        """How many percentage points higher the fill rate of `ours` is."""
        return round(round(self.ours.fill, 1) - round(self.theirs.fill, 1), 1)

    @property
    def leads(self) -> bool:
        """Whether `ours` clearly made more: by at least two standard errors of the mean
        difference."""
        gaps = list(self.gaps.values())
        return len(gaps) > 1 and self.gap > 0 and mean(gaps) >= 2 * stdev(gaps) / sqrt(len(gaps))

    @property
    def better(self) -> str:
        """On how many of the seeds `ours` made more: '15 of 20'."""
        return f"{sum(gap > 0 for gap in self.gaps.values())} of {len(self.gaps)}"


def profit_words(*found: Comparison) -> str:
    """'22.2% to 37.4% more', or in dollars where a percentage means nothing."""
    shares = [c.share for c in found if c.share is not None]
    if len(shares) < len(found):
        return more([c.gap for c in found], show=money)
    return more(shares)


def fill_words(*found: Comparison) -> str:
    """'a fill rate 15.0 to 15.8 points lower'."""
    points = more([c.points for c in found], "points higher", "points lower", "{:.1f}".format)
    return f"a fill rate {points}"


@dataclass(frozen=True)
class RunSet:
    """The planners' runs on a plant for a number of ticks, all on the same seeds: the highest
    mean profit first."""

    ticks: int
    groups: tuple[Group, ...]

    @property
    def seeds(self) -> list[int]:
        return self.groups[0].seeds

    def planner(self, name: str) -> Group:
        """The runs of one of the planners, on the plant as it is."""
        return next(g for g in self.groups if g.planner == name and not g.no_stock)

    def compare(self, theirs: str, ours: str = RL_PLANNER) -> Comparison:
        return Comparison(self.planner(ours), self.planner(theirs))

    def on(self, seeds: Sequence[int]) -> "RunSet":
        """The same planners on some of the seeds."""
        return RunSet(self.ticks, by_profit(group.on(seeds) for group in self.groups))


@dataclass(frozen=True)
class Plant:
    """All there is on a plant. `main` is the set of the default length with the most planners."""

    config: PlantConfig
    main: RunSet
    more: tuple[RunSet, ...]
    review: Group | None

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def sets(self) -> tuple[RunSet, ...]:
        return self.main, *self.more

    def against(self, theirs: str) -> list[Comparison]:
        """The RL planner against another, in every set."""
        return [runs.compare(theirs) for runs in self.sets]

    def leads(self, theirs: str) -> bool:
        """Whether the RL planner clearly made more than another in every set."""
        return all(c.leads for c in self.against(theirs))

    def both_lengths(self) -> list[tuple[RunSet, RunSet]]:
        """Each set of another length than `main`, after the runs of `main`'s length on the same
        seeds."""
        return [
            (short.on(long.seeds), long)
            for long in self.more
            for short in self.sets
            if long.ticks != short.ticks == self.main.ticks and {*long.seeds} <= {*short.seeds}
        ]


@dataclass(frozen=True)
class Covers:
    """A plant's runs at several stock covers. `sets` has a set for each cover, all on the same
    orders: those of the longest runs at the cover chosen for the plant."""

    plant: Plant  # at the cover its config has, as in the rest of the report
    at_chosen: Plant  # with every set of runs at the chosen cover
    own: int  # the cover its config has
    chosen: int
    sets: Mapping[int, RunSet]

    @property
    def name(self) -> str:
        return self.plant.name

    @property
    def ticks(self) -> int:
        return self.sets[self.chosen].ticks

    @property
    def every(self) -> list[tuple[int, RunSet]]:
        """All its sets of runs, each after its cover: the other runs at the chosen one last."""
        same = self.sets[self.chosen]
        others = [r for r in self.at_chosen.sets if (r.ticks, r.seeds) != (same.ticks, same.seeds)]
        return [*self.sets.items(), *((self.chosen, runs) for runs in others)]

    def gain(self, who: str = RL_PLANNER) -> Comparison:
        """What a planner made at the chosen cover against the plant's own."""
        return Comparison(self.sets[self.chosen].planner(who), self.sets[self.own].planner(who))

    @property
    def beside(self) -> list[tuple[RunSet, RunSet]]:
        """The runs at the plant's own cover and at the chosen one, for each set of runs there that
        has both on the same orders: the shortest first."""
        at_own = (self.sets[self.own], *self.plant.sets)
        found = [(_same_orders(runs, at_own), runs) for runs in self.at_chosen.sets]
        return sorted((pair for pair in found if pair[0]), key=lambda pair: pair[1].ticks)


@dataclass(frozen=True)
class Evidence:
    """What the report is written from."""

    plants: tuple[Plant, ...]  # the one with the fewest machines first
    chats: tuple[Run, ...]
    covers: tuple[Covers, ...]  # in the order of the plants
    left_out: tuple[tuple[str, Run], ...]  # with the reason

    @property
    def reviewed(self) -> list[tuple[Plant, Group]]:
        return [(plant, plant.review) for plant in self.plants if plant.review]

    @property
    def sets(self) -> list[tuple[list[str], RunSet]]:
        """Every set of planners' runs, with its cells under `SET_HEADS`."""
        return [(cells(plant.name, runs), runs) for plant in self.plants for runs in plant.sets]

    def against(self, theirs: str) -> list[Comparison]:
        """The RL planner against another, in every set on every plant."""
        return [runs.compare(theirs) for _, runs in self.sets]

    @property
    def planner_runs(self) -> list[Run]:
        return [run for _, runs in self.sets for group in runs.groups for run in group.runs]

    @property
    def cover_runs(self) -> list[Run]:
        """The planners' runs at a stock cover that their config's name says."""
        sets = [runs for covers in self.covers for _, runs in covers.every]
        return [run for runs in sets for group in runs.groups for run in group.runs]

    @property
    def paid_runs(self) -> list[Run]:
        return [run for _, review in self.reviewed for run in review.runs] + list(self.chats)

    @property
    def runs(self) -> list[Run]:
        return self.planner_runs + self.cover_runs + self.paid_runs


def cells(plant: str, runs: RunSet) -> list[str]:
    """A set of runs as a table names it, under `SET_HEADS`."""
    return [plant, str(runs.ticks), names(spans(runs.seeds))]


def by_profit(groups: Iterable[Group]) -> tuple[Group, ...]:
    """The highest mean profit first."""
    return tuple(sorted(groups, key=lambda group: -group.profit))


def load_evidence(runs_dir: Path) -> Evidence:
    """The runs in `runs_dir`, in an order that doesn't depend on the file system. Raises NoRuns if
    there is no set of runs to report."""
    found = [Run.read(path) for path in runs_dir.glob(f"*/{RESULT_FILE}")]
    found.sort(key=lambda run: (run.config, run.who, run.ticks, run.seed))
    left = [(why, run) for run in found if (why := _why_left_out(run))]
    usable = [run for run in found if not _why_left_out(run)]
    sets: dict[str, list[RunSet]] = defaultdict(list)
    alone = [run for run in usable if run.result["model"] is None]
    for runs in _sets(alone):
        sets[runs.groups[0].runs[0].plant].append(runs)
    used = {
        run.folder for its in sets.values() for runs in its for g in runs.groups for run in g.runs
    }
    why = "on seeds that the planners compared here didn't all run"
    left += [(why, run) for run in alone if run.folder not in used]
    own = {name: its for name, its in sets.items() if not has_cover_name(name)}
    if not own:
        raise NoRuns(f"No runs of {', '.join(sorted(COMPARED))} on the same seeds in {runs_dir}.")
    paid = [run for run in usable if run.result["model"] is not None]
    plants = sorted(
        (_plant(name, its, [r for r in paid if r.config == name]) for name, its in own.items()),
        key=lambda plant: len(plant.config.machines),
    )
    chats = [run for plant in plants for run in paid if run.chat and run.config == plant.name]
    covers = tuple(found for plant in plants if (found := _covers(plant, sets)))
    evidence = Evidence(tuple(plants), tuple(chats), covers, ())
    why = "by Claude on a plant or seed that the planners didn't run"
    left += [(why, run) for run in paid if run not in evidence.paid_runs]
    used -= {run.folder for run in evidence.cover_runs}
    why = "at a stock cover, on seeds or a length that the covers aren't compared on"
    left += [(why, r) for r in alone if r.folder in used and has_cover_name(r.config)]
    return replace(evidence, left_out=tuple(left))


def _why_left_out(run: Run) -> str | None:
    """Why a run can't be compared with any other, or None."""
    result, review = run.result, run.result["model"] is not None and not run.chat
    plant, cover = _at_cover(run.config)
    default = (DEFAULT_MODEL, REVIEWED_PLANNER, DEFAULT_TICKS)
    reasons = {
        "by Claude at a stock cover set for the whole plant": cover is not None and result["model"],
        "on a plant that isn't in `configs/`": not _config_file(plant).is_file(),
        "on a plant whose policy isn't in the repository": not _trained(
            plant.removesuffix(NO_STOCK)
        ),
        "in shadow mode, where the planner alone runs the plant": result.get("driver"),
        "incomplete": not result["complete"],
        "by a stand-in for Claude": result["model"] and not result["paid"],
        "a review on another model, planner or length than the default": review
        and (result["model"], run.planner, run.ticks) != default,
        f"shorter than {DEFAULT_TICKS} ticks": not run.chat and run.ticks < DEFAULT_TICKS,
        "without orders from stock, or without any that fell due": not run.chat
        and None in (run.metrics["fill_rate_pct"], run.metrics["on_time_delivery_pct"]),
    }
    return next((reason for reason, holds in reasons.items() if holds), None)


def _sets(runs: Iterable[Run]) -> list[RunSet]:
    """The planners' runs by plant and length, the seeds that every planner ran apart from those
    that only the planners compared did."""
    by_seed: dict[tuple[str, int, int], list[Run]] = defaultdict(list)
    for run in runs:
        by_seed[run.plant, run.ticks, run.seed].append(run)
    found: dict[tuple[str, int, bool], dict[str, list[Run]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (plant, ticks, _), its in sorted(by_seed.items(), key=lambda one: one[0]):
        ran = {run.planner for run in its if run.config == plant}
        every = ran >= set(PLANNER_NAMES)
        for run in its if ran >= COMPARED else ():
            if every or run.config != plant or run.planner in COMPARED:
                found[plant, ticks, every][f"{run.config} {run.who}"].append(run)
    return [
        RunSet(ticks, by_profit(Group(tuple(its)) for its in _on_every_seed(groups.values())))
        for (_, ticks, _), groups in found.items()
    ]


def _on_every_seed(groups: Iterable[list[Run]]) -> list[list[Run]]:
    """Without the deciders that ran only some of the set's seeds, as those with no stock may."""
    groups = list(groups)
    return [its for its in groups if len(its) == max(map(len, groups))]


def _plant(name: str, sets: Sequence[RunSet], paid: Iterable[Run]) -> Plant:
    main = max(sets, key=lambda runs: (runs.ticks == DEFAULT_TICKS, len(runs.groups)))
    more = sorted((r for r in sets if r is not main), key=lambda runs: (runs.ticks, runs.seeds))
    review = tuple(run for run in paid if not run.chat and run.seed in main.seeds)
    return Plant(load(_config_file(name)), main, tuple(more), Group(review) if review else None)


def _covers(plant: Plant, sets: Mapping[str, Sequence[RunSet]]) -> Covers | None:
    """The plant's runs at several stock covers, from the sets by config name. None unless some are
    at the cover chosen for the plant and some at its own."""
    its = {}
    for name, found in sets.items():
        base, cover = _at_cover(name)
        if cover is not None and base == plant.name:
            its[cover] = found
    files = {cover: f"{plant.name}{COVER}{cover}" for cover in sorted(its)}
    chosen, own = CHOSEN_COVER.get(plant.name), cover_of(plant.name)
    if chosen == own or chosen not in its or own not in its:
        return None
    at_chosen = _plant(files[chosen], its[chosen], ())
    longest = max(at_chosen.sets, key=lambda runs: (runs.ticks, len(runs.groups)))
    same = {cover: runs for cover in files if (runs := _same_orders(longest, its[cover]))}
    return Covers(plant, at_chosen, own, chosen, same) if own in same else None


def _same_orders(as_in: RunSet, sets: Iterable[RunSet]) -> RunSet | None:
    """The runs of one of the sets on the seeds of another, for as many ticks."""
    for runs in sets:
        if runs.ticks == as_in.ticks and {*as_in.seeds} <= {*runs.seeds}:
            return runs.on(as_in.seeds)
    return None


def _at_cover(config: str) -> tuple[str, int | None]:
    """The plant in a config's name, and the stock cover if the name says one: ('small', 12)."""
    if not has_cover_name(config):
        return config, None
    plant, _, ticks = config.rpartition(COVER)
    return plant, int(ticks)


def cover_of(config: str) -> int | None:
    """The stock cover that all families made to stock have in a config of the repository; None if
    they differ, or if there is none."""
    families = load(_config_file(config)).families
    found = {family.stock_cover for family in families if family.kind == "stock"}
    return found.pop() if len(found) == 1 else None


def _config_file(config: str) -> Path:
    return RUNS_DIR.parent / config_path(config)


def _trained(plant: str) -> bool:
    """Whether the plant has a policy here, whose training the report describes."""
    return _config_file(plant).is_file() and has_policy(load(_config_file(plant)))
