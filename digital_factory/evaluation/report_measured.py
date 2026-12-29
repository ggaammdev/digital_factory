"""The evaluation report's sections on what was measured: which runs there are and how to read
their figures, the versions of the code they measured, and the commands that make them again."""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from digital_factory.agent.claude import DEFAULT_MODEL
from digital_factory.evaluation.harness import DEFAULT_TICKS
from digital_factory.evaluation.report_review import COMMAND, other_commits
from digital_factory.evaluation.report_runs import Covers, Evidence, Group, Plant, Run, RunSet
from digital_factory.evaluation.report_text import (
    code,
    config_path,
    spans,
    table,
)
from digital_factory.evaluation.report_training import trainings
from digital_factory.plant.config import names
from digital_factory.policies.registry import PLANNER_NAMES, REVIEWED_PLANNER

PLANNER_WORDS = {
    "rl": "the RL planner. It decides again every tick what each machine makes next, and a small "
    "trained network makes each choice.",
    "hand_set": "it decides again every tick too, but by a score whose weights a person set. "
    "Nothing in it is trained.",
    "family_batch": "a dispatch rule. It places each job once and never moves it. A new job goes "
    "right after one of the same product family that is due at about the same time, which saves "
    "resetting the machine. If there is none, it does as `earliest_due`.",
    "earliest_due": "a dispatch rule. A new job goes to the machine with the least queued work, "
    "ahead of the jobs there that are due later.",
    "first_come": "a dispatch rule. A new job goes to the end of the queue of the machine with the "
    "least queued work.",
}

EXPLAINED = [
    "**The planners.** Each turns new orders into jobs, makes stock ahead for the products sold "
    "from stock, and repairs machines that are broken, or worn and idle. They differ in what a "
    "machine makes next:",
    "",
    *(f"- {code(name)}: {PLANNER_WORDS[name]}" for name in reversed(PLANNER_NAMES)),
    "",
    "`rl` and `hand_set` also repair a busy machine that is badly worn and has much work waiting.",
    "",
    "**The figures.** Some products are made to order and have a due time. The others are sold "
    "from stock, to customers who want them at once and don't wait.",
    "",
    "- **Profit**: the price of all that was shipped, less penalties for late orders and the costs "
    "of materials, running the plant, holding stock and repairs. Stock and unfinished jobs left at "
    "the end count for nothing.",
    "- **Fill rate**: of the units that customers ordered from stock, the share delivered. The "
    "rest are lost sales.",
    "- **On-time delivery**: of the made-to-order orders that fell due during the run, the share "
    "shipped by their due time.",
    "- **Stock orders lost**: orders from stock of which not one unit could be delivered.",
    "- **Changeovers**: time lost resetting machines from one product family to another, added up "
    "over the machines, in ticks.",
    "",
    "Rows of planners are in order of profit. The figures are means over the row's runs, except "
    "the lowest and the highest profit.",
    "",
]


def measured_section(evidence: Evidence) -> list[str]:
    """Which runs there are, and which stored ones are left out."""
    rows = [
        [name, _in_order(groups), names(spans(groups[0].seeds)), f"{ticks} ticks", _count(groups)]
        for plant in evidence.plants
        for ticks, name, groups in _by_config(plant)
    ]
    for covers in evidence.covers:
        rows += _by_cover(covers)
    rows += [
        [plant.name, review.label, names(spans(review.seeds)), f"{DEFAULT_TICKS} ticks"]
        + [_count([review])]
        for plant, review in evidence.reviewed
    ]
    for run in evidence.chats:
        talk = f"{run.ticks} ticks, then {len(run.result['messages'])} messages"
        who = f"Claude in the chat ({code(run.result['model'])})"
        rows.append([run.config, who, str(run.seed), talk, "1"])
    head = ("Plant config", "Who decides", "Seeds", "Length of a run", "Runs")
    return [*table(head, rows, left=4), *_left_out(evidence.left_out), *EXPLAINED]


def _by_config(plant: Plant) -> Iterable[tuple[int, str, list[Group]]]:
    """Each set's runs, those on the config with no stock kept apart."""
    for runs in plant.sets:
        for config in dict.fromkeys(sorted(g.runs[0].config for g in runs.groups)):
            yield runs.ticks, config, [g for g in runs.groups if g.runs[0].config == config]


def _by_cover(covers: Covers) -> Iterable[list[str]]:
    """The rows of a plant's runs at several stock covers: those on the same orders in one."""
    found: dict[tuple[str, str], list[tuple[int, RunSet]]] = {}
    for cover, runs in covers.every:
        found.setdefault((names(spans(runs.seeds)), f"{runs.ticks} ticks"), []).append(
            (cover, runs)
        )
    for where, its in found.items():
        groups = [group for _, runs in its for group in runs.groups]
        config = f"{covers.name}, at a stock cover of {names(str(cover) for cover, _ in its)} ticks"
        yield [config, _in_order(groups), *where, _count(groups)]


def _count(groups: Sequence[Group]) -> str:
    return f"{sum(len(group.runs) for group in groups):,}"


def _in_order(groups: Sequence[Group]) -> str:
    found = {group.planner for group in groups}
    return names(code(name) for name in reversed(PLANNER_NAMES) if name in found)


def _left_out(left_out: Sequence[tuple[str, Run]]) -> list[str]:
    """The stored runs that aren't reported, by the reason."""
    if not left_out:
        return ["No stored run is left out.", ""]
    found: dict[str, list[str]] = {}
    for why, run in left_out:
        found.setdefault(why, []).append(code(run.folder))
    return [
        "Stored runs that can't be compared with these are left out:",
        "",
        *(f"- {why[0].upper()}{why[1:]}: {names(folders)}." for why, folders in found.items()),
        "",
    ]


# How to reproduce -----------------------------------------------------------


def reproduce_section(evidence: Evidence) -> list[str]:
    paid = [
        f"{COMMAND} run --config {config_path(plant.name)} --who agent --planner "
        f"{REVIEWED_PLANNER} --model {DEFAULT_MODEL} --seeds {','.join(spans(review.seeds))} "
        f"--ticks {DEFAULT_TICKS} --paid"
        for plant, review in evidence.reviewed
    ]
    paid += [
        f"{COMMAND} chat --config {config_path(run.config)} --model {run.result['model']} --paid"
        for run in evidence.chats
    ]
    return [
        "Run these from the repository root, after the README's setup. They store their runs in "
        "`runs/`, which isn't part of the repository, and skip a run that is stored there.",
        "",
        *_commands(
            "**Free**, the planners. On another machine the RL planner's profits may differ a "
            "little:",
            _planner_commands(evidence),
        ),
        *_commands("**Free**, the planners at each stock cover:", _cover_commands(evidence)),
        *_commands(
            "**Paid**, Claude's review and the check of the chat. These call the Claude API, "
            "which is billed, and need credentials for it. Without `--paid` they do nothing. "
            "Claude's answers, and so its results, differ from run to run.",
            paid,
        ),
        *_commands(
            "**Free**, the training. It writes over the policy the app uses, unless `--out` names "
            "another `.zip` file:",
            [training.facts["command"] for training in trainings(evidence)],
        ),
        *_commands("Then write this report:", [f"{COMMAND} report"]),
        *_versions(evidence),
    ]


def _commands(text: str, commands: Sequence[str]) -> list[str]:
    return [text, "", "```bash", *commands, "```", ""] if commands else []


def _planner_commands(evidence: Evidence) -> list[str]:
    """The `run` commands of the planners alone: one for all of them where every one ran."""
    return [
        command
        for plant in evidence.plants
        for ticks, config, groups in _by_config(plant)
        for command in _run_commands(f"--config {config_path(config)}", ticks, groups)
    ]


def _cover_commands(evidence: Evidence) -> list[str]:
    return [
        command
        for covers in evidence.covers
        for cover, runs in covers.every
        for command in _run_commands(
            f"--config {config_path(covers.name)} --cover {cover}", runs.ticks, runs.groups
        )
    ]


def _run_commands(plant: str, ticks: int, groups: Sequence[Group]) -> list[str]:
    planners = {group.planner for group in groups}
    options = f"--seeds {','.join(spans(groups[0].seeds))} --ticks {ticks}"
    return [
        f"{COMMAND} run {plant} --who {who} {options}"
        for who in (["planners"] if planners == set(PLANNER_NAMES) else sorted(planners))
    ]


def _versions(evidence: Evidence) -> list[str]:
    """Which commit each run measured and when, and how to see what changed between."""
    kinds = [("The planners, on every plant", evidence.planner_runs)]
    if evidence.covers:
        kinds.append(("The planners at each stock cover", evidence.cover_runs))
    for plant, review in evidence.reviewed:
        kinds.append((f"Claude's review, {plant.name} plant", list(review.runs)))
    for run in evidence.chats:
        kinds.append((f"The chat, {run.config} plant, {code(run.result['model'])}", [run]))
    rows = [[kind, f"{len(runs):,}", _measured(runs), _finished(runs)] for kind, runs in kinds]
    diffs = [
        f"git diff {old[:7]} {new[:7]} -- {config_path(config)} digital_factory/plant "
        "digital_factory/policies"
        for config, old, new in other_commits(evidence)
    ]
    text = (
        "Claude's review was measured on another version than the planners it is compared with. "
        "This shows what changed in between in the plant and the planners:"
    )
    return [
        "**What the stored runs measured.** A commit names an exact version of the code:",
        "",
        *table(("Kind of run", "Runs", "Commit measured", "Finished (UTC)"), rows, left=4),
        *_commands(text, diffs),
    ]


def _measured(runs: Iterable[Run]) -> str:
    """The commits the runs measured, and whether the code had other changes too."""
    found = {
        code(run.result["commit"][:12])
        + (" with uncommitted changes" if run.result["uncommitted_changes"] else "")
        for run in runs
    }
    return names(sorted(found))


def _finished(runs: Iterable[Run]) -> str:
    """'2026-12-22 06:00' or '2026-12-22 06:00 to 2026-12-22 07:30'."""
    times = sorted(datetime.fromisoformat(r.result["finished_at"]).astimezone(UTC) for r in runs)
    first, last = (f"{time:%Y-%m-%d %H:%M}" for time in (times[0], times[-1]))
    return first if first == last else f"{first} to {last}"
