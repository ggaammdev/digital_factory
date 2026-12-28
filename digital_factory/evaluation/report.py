"""The evaluation report, `docs/evaluation.md`, written from the stored runs.

`python -m digital_factory.evaluation report` reads the `result.json` of every
run folder under `runs/`, as the harness and the check of the chat wrote them.
Besides those it reads the facts stored beside the RL planner's policies, and
the plant configs to find them. It reads no plant file, no spend ledger and no
clock, and runs no planner.

Every number, date, commit, seed and model in the report comes from those files
or from the constants the code runs on, and so does every sentence that
compares two deciders: it changes, or goes, when the runs no longer bear it
out. The same files give the same bytes. Three things that no file holds are
noted in the code, each beside what it is about: the seeds on which Claude's
instruction and the RL planner's design were tried (`ADVICE_TRIED_ON` and
`DESIGN_TRIED_ON` here), and what a person found by reading the chat's replies
(`report_chat.py`).

The sections are written in modules of their own: `report_measured.py` (what
was measured, and how to do it again), `report_planners.py`,
`report_training.py`, `report_chat.py` and `report_review.py` (with the costs).
The opening, the summary and the limits are here. `report_runs.py` holds the
runs as they are compared, and `report_text.py` the formats. A section without
runs is left out.
"""

from collections.abc import Sequence
from pathlib import Path

from digital_factory.evaluation.chat_script import SEED
from digital_factory.evaluation.harness import DEFAULT_TICKS, RUNS_DIR
from digital_factory.evaluation.report_chat import as_asked, chat_section, tally
from digital_factory.evaluation.report_measured import measured_section, reproduce_section
from digital_factory.evaluation.report_planners import (
    MORE_SEEDS,
    lost_stock_section,
    more_section,
    plant_section,
)
from digital_factory.evaluation.report_review import (
    COMMAND,
    against_rule,
    chat_costs,
    cost_a_tick,
    cost_section,
    review_section,
)
from digital_factory.evaluation.report_runs import (
    HAND_SET,
    RULE,
    Evidence,
    Plant,
    fill_words,
    load_evidence,
    profit_words,
)
from digital_factory.evaluation.report_text import code, length, price, seeds_named, span
from digital_factory.evaluation.report_training import training_section, trainings
from digital_factory.plant.config import names, plural
from digital_factory.policies.registry import PLANNER_NAMES, RL_PLANNER

REPORT_PATH = RUNS_DIR.parent / "docs" / "evaluation.md"

# By plant config, the seeds on which the advice in Claude's instruction was tried, with a reviewer
# written in code, before the runs on Claude. The large plant has none: the advice was tried on an
# earlier version of it, which had other orders.
ADVICE_TRIED_ON = {"small": frozenset(range(14)) | frozenset(range(20, 180))}
# By plant config, the seeds on which prototypes were measured while the RL planner's design and the
# weights of `hand_set` were settled. The policies were trained and chosen on others
# (`training/seeds.py`).
DESIGN_TRIED_ON = {
    "small": frozenset(range(20)) | frozenset(range(2000, 2100)),
    "large": frozenset(range(20)) | frozenset(range(2000, 2012)),
}

SMALL_CHANGE = 0.001  # $: below this, the summary tells the cost of a message in words


def write_report(runs_dir: Path = RUNS_DIR, out: Path = REPORT_PATH) -> int:
    """Write the report on the runs in `runs_dir` to `out`; return how many it covers.

    Raises NoRuns if there is none to report.
    """
    evidence = load_evidence(runs_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(evidence), encoding="utf-8", newline="\n")
    return len(evidence.runs)


def render(evidence: Evidence) -> str:
    """The report, in Markdown."""
    sections = [
        ("What was measured", measured_section(evidence)),
        *((f"The {plant.name} plant", plant_section(plant, evidence)) for plant in evidence.plants),
        (MORE_SEEDS, more_section(evidence)),
        ("The stock sales the RL planner loses", lost_stock_section(evidence)),
        ("How the RL planner was trained", training_section(evidence)),
        ("Claude in the chat", chat_section(evidence.chats)),
        ("Claude's review of every tick, an option", review_section(evidence)),
        ("Cost", cost_section(evidence)),
        ("Limits", limits(evidence)),
        ("How to reproduce", reproduce_section(evidence)),
    ]
    lines = intro(evidence) + in_short(evidence)
    for position, (title, body) in enumerate((one for one in sections if one[1]), 1):
        lines += [f"## {position}. {title}", "", *body]
    return "\n".join(lines).strip() + "\n"


# The opening ---------------------------------------------------------------


def intro(evidence: Evidence) -> list[str]:
    plants = [
        f"The {plant.name} plant has {len(plant.config.machines)} machines and makes "
        f"{plant.config.sku_count:,} products."
        for plant in evidence.plants
    ]
    return [
        "# Evaluation report",
        "",
        "Digital Factory schedules a plant's customer orders on its machines, hour after hour, by "
        "itself. This report measures how well it does that on emulated plants: factories that "
        "exist only in software, with invented orders, prices and breakdowns. "
        f"{' '.join(plants)}",
        "",
        "Time moves in ticks of about an hour. Each tick a **planner** decides what each machine "
        f"makes next. By default that is the **RL planner** ({code(RL_PLANNER)}), a "
        "reinforcement-learning planner, trained with PPO (Stable-Baselines3) in the emulated "
        f"plant. The report compares it with {len(PLANNER_NAMES) - 1} planners that need no "
        "training. Claude, an AI model, answers a person's questions in the chat and carries out "
        "what they ask.",
        "",
        "A run has a seed, a number that fixes its luck: which orders arrive when, and the chance "
        "events that break down worn machines. Runs on the same seed face the same orders. Two "
        "figures sum a run up: its profit, and its **fill rate**, the share delivered of what "
        "customers ordered from stock. Fill rates are compared in percentage points, or points "
        "for short.",
        "",
        f"`{COMMAND} report` writes this report from {plural(len(evidence.runs), 'stored run')} "
        "and the facts stored with the RL planner. The same files give the same report.",
        "",
    ]


def in_short(evidence: Evidence) -> list[str]:
    """The summary: each line opens with its conclusion, worked out like the sections it sums up."""
    lines = [
        _over_the_rule(evidence),
        _over_no_training(evidence),
        *_single_runs(evidence.plants),
        *_claude(evidence),
        _cost(evidence),
    ]
    return ["In short:", "", *(f"- {line}" for line in lines), ""]


def _where(plants: Sequence[Plant], theirs: str) -> str:
    """The plants on which the RL planner clearly earned more than another."""
    won = [plant.name for plant in plants if plant.leads(theirs)]
    if len(won) == len(plants):
        return f"on the {names(won)} plant{'s' if len(won) > 1 else ''}"
    return f"on the {names(won)} plant only" if won else "on no plant"


def _over_the_rule(evidence: Evidence) -> str:
    made = names(f"{profit_words(*p.against(RULE))} on the {p.name} plant" for p in evidence.plants)
    found = evidence.against(RULE)
    lower = all(c.points < 0 for c in found)
    lengths = names(length(ticks) for ticks in sorted({runs.ticks for _, runs in evidence.sets}))
    text = f"**The RL planner clearly earned more than {code(RULE)}, a fixed rule, "
    text += f"{_where(evidence.plants, RULE)}{', but sold less from stock' if lower else ''}.** "
    text += f"In runs of {lengths} it made {made}, at {fill_words(*found)}."
    return f"{text} A company that sells from stock may well object to that." if lower else text


def _over_no_training(evidence: Evidence) -> str:
    """The RL planner against `hand_set`, and whether the training is worth it. Where its lead isn't
    clear, the first set of runs alone could mislead, so the others are told."""
    text = f"**It clearly earned more than {code(HAND_SET)}, which needs no training, "
    text += f"{_where(evidence.plants, HAND_SET)}.** {code(HAND_SET)} decides as often, by a score "
    text += "whose weights a person set."
    for training in trainings(evidence):
        plant = training.plant
        made = profit_words(*plant.against(HAND_SET))
        if plant.more and not plant.leads(HAND_SET):
            others = names(
                f"{profit_words(runs.compare(HAND_SET))} over {runs.ticks} ticks"
                for runs in plant.more
            )
            made = f"{profit_words(plant.main.compare(HAND_SET))} on "
            made += f"{seeds_named(plant.main.seeds)}, and on others {others}"
        text += f" On the {plant.name} plant the RL planner made {made}"
        text += "." if training.pays else ", so the training shows no clear gain there."
    return f"{text} In every set of runs it had {fill_words(*evidence.against(HAND_SET))}."


def _single_runs(plants: Sequence[Plant]) -> list[str]:
    behind = []
    for plant in plants:
        short = [runs.compare(RULE).gaps for runs in plant.sets if runs.ticks == DEFAULT_TICKS]
        gaps = [gap for by_seed in short for gap in by_seed.values()]
        less = sum(gap < 0 for gap in gaps)
        seed = f" (seed {SEED} is one)" if any(g.get(SEED, 0) < 0 for g in short) else ""
        if less:
            behind.append(f"{less} of {len(gaps)} seeds of the {plant.name} plant{seed}")
    if not behind:
        return []
    return [
        f"**A single run can go the other way.** Over {DEFAULT_TICKS} ticks the RL planner earned "
        f"less than {code(RULE)} on {names(behind)}."
    ]


def _claude(evidence: Evidence) -> list[str]:
    lines = []
    if evidence.chats:
        lines.append(
            f"**Claude in the chat {as_asked(evidence.chats)}.** In all, {tally(evidence.chats)} "
            f"passed the checks, which don't catch every slip. That is "
            f"{plural(len(evidence.chats), 'conversation')}: examples, not a rate."
        )
    if evidence.reviewed:
        made = ", and ".join(
            f"{profit_words(c)} on the {plant.name} plant, at {fill_words(c)}"
            for plant, c in [(p, against_rule(p, review)) for p, review in evidence.reviewed]
        )
        runs = sum(len(review.runs) for _, review in evidence.reviewed)
        lines.append(
            "**Claude's review of every tick is an option, off by default, and little measured.** "
            f"Against {code(RULE)} alone it made {made}. That is {plural(runs, 'run')}: examples, "
            "not proof of a gain."
        )
    return lines


def _cost(evidence: Evidence) -> str:
    text = "**The planners cost nothing to run; Claude is billed by use.**"
    if evidence.chats:
        prices = [
            f"{'less than a tenth of a cent' if max(c) < SMALL_CHANGE else span(c, price)} on "
            f"{code(model)}"
            for model, c in chat_costs(evidence.chats).items()
        ]
        text += f" A message in the chat cost {names(prices)}."
    if evidence.reviewed:
        ticks = [f"{cost_a_tick(r)} a tick on the {p.name} plant" for p, r in evidence.reviewed]
        text += f" The review cost {names(ticks)}."
    return text


# Limits --------------------------------------------------------------------


def limits(evidence: Evidence) -> list[str]:
    sets = [runs for _, runs in evidence.sets]
    half = sum(r.compare(RULE, HAND_SET).gap >= r.compare(RULE).gap / 2 for r in sets)
    untrained = (
        f"- **Much of its gain over {code(RULE)} may need no training:** in {half} of {len(sets)} "
        f'sets of runs {code(HAND_SET)} reached half of it or more (see "How the RL planner was '
        'trained").'
    )
    return [
        "- **The RL planner is measured where it was trained:** in the same emulated plant, with "
        "the same rules. How it would do in a plant that behaves differently isn't known.",
        "- **A trained network fits one plant.** For a real plant, an emulator close to that plant "
        f"would have to be built first, to train in. The dispatch rules and {code(HAND_SET)} don't "
        "need one.",
        "- **Its reasons can't be read out of the network.** The app can show the facts it saw at "
        "a choice, not why it chose.",
        *([untrained] if half else []),
        "- **Its runs repeat exactly only on the same machine.** Another processor may round "
        "differently and turn a close choice, which changes what follows.",
        *_design(evidence),
        *_limits_of_claude(evidence),
        "- **What a run leaves out.** It begins with an empty plant, and what its schedule would "
        "earn after its last tick isn't counted. Nor is the stock left then, which favours a "
        "planner that keeps little.",
        "- **The benchmarks are simple.** None is a commercial scheduling program or taken from a "
        "real plant.",
        "- **An emulated plant with invented rules.** Its orders, prices, costs and breakdowns are "
        "made up. No company's data is in it. An order is made on one machine, in one step.",
        "- **Nothing here has been validated against a real plant.** The tests check that the "
        "software follows its own rules.",
        "",
    ]


def _design(evidence: Evidence) -> list[str]:
    """That the design of the RL planner and of `hand_set` had met the orders reported."""
    met = []
    for plant in evidence.plants:
        ran = {seed for runs in plant.sets for seed in runs.seeds}
        if tried := ran & DESIGN_TRIED_ON.get(plant.name, frozenset()):
            met.append(f"{seeds_named(tried)} of the {plant.name} plant")
    if not met:
        return []
    return [
        f"- **The design had met these orders.** While the RL planner and the weights of "
        f"{code(HAND_SET)} were designed, prototypes were measured on {names(met)}. That may "
        "flatter both a little."
    ]


def _limits_of_claude(evidence: Evidence) -> list[str]:
    if not evidence.paid_runs:
        return []
    reviews = sum(len(review.runs) for _, review in evidence.reviewed)
    lines = [
        f"- **Few runs on Claude:** {plural(reviews, 'run')} with its review and "
        f"{plural(len(evidence.chats), 'conversation')} in the chat. Its answers vary, so the same "
        "run done again can end otherwise, and cost otherwise.",
    ]
    for plant, review in evidence.reviewed:
        if tried := set(review.seeds) & ADVICE_TRIED_ON.get(plant.name, frozenset()):
            lines.append(
                f"- **Claude's instructions for the review had met the {plant.name} plant's "
                f"orders.** They were tried out on {seeds_named(tried)}, among others, with a "
                "reviewer written in code. So its result there may look better than it would "
                "elsewhere."
            )
    return lines
