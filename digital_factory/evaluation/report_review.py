"""The evaluation report's sections on Claude's review of every tick, an option of the harness and
the command line, and on what Claude costs, there and in the chat."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from statistics import mean

from digital_factory.agent.claude import DEFAULT_MODEL
from digital_factory.evaluation.harness import DEFAULT_TICKS
from digital_factory.evaluation.report_planners import MEASURE_HEADS, shown
from digital_factory.evaluation.report_runs import (
    Comparison,
    Evidence,
    Group,
    Plant,
    Run,
    by_profit,
    fill_words,
    profit_words,
)
from digital_factory.evaluation.report_text import (
    code,
    config_path,
    gap_words,
    money,
    pct,
    price,
    seeds_named,
    span,
    table,
)
from digital_factory.plant.config import names, plural
from digital_factory.policies.registry import REVIEWED_PLANNER, RL_PLANNER

COMMAND = "python -m digital_factory.evaluation"

# Each kind of change Claude can make, as the head of its column.
CHANGE_WORDS = {
    "move_job": "Jobs moved",
    "hold_job": "Jobs held",
    "release_job": "Jobs released",
    "repair_machine": "Repairs",
    "set_stock_cover": "Stock settings",
}


def review_section(evidence: Evidence) -> list[str]:
    if not evidence.reviewed:
        return []
    runs = names(
        f"{plural(len(review.runs), 'run')} on the {plant.name} plant"
        for plant, review in evidence.reviewed
    )
    versions = "The review and the planners beside it ran on different versions of the code "
    versions += '(see "How to reproduce"). '
    return [
        f"With this option Claude ({code(DEFAULT_MODEL)}) reads the schedule every tick, after the "
        "planner and before the plant works, and changes it. It is off by default. It works with a "
        f"planner that places each job once, here {code(REVIEWED_PLANNER)}: one that decides again "
        "every tick, as the RL planner does, would undo Claude's moves.",
        "",
        f"**There is {runs}: examples, not proof of a gain.** "
        f"{versions if other_commits(evidence) else ''}In each table every row faced the same "
        "orders.",
        "",
        *(line for plant, review in evidence.reviewed for line in _on_plant(plant, review)),
        *_changes([run for _, review in evidence.reviewed for run in review.runs]),
        "**Shadow mode** is the same review without the write-back: the planner runs the plant "
        "alone, and what Claude would change is recorded and never applied. "
        f"`{COMMAND} shadow --config {config_path(evidence.plants[0].name)} --paid` runs it, and "
        "is billed.",
        "",
    ]


def against_rule(plant: Plant, review: Group) -> Comparison:
    """The review against its planner alone, on the same seeds."""
    return Comparison(review, plant.main.on(review.seeds).planner(review.planner))


def _on_plant(plant: Plant, review: Group) -> list[str]:
    same = plant.main.on(review.seeds)
    alone = [group for group in same.groups if not group.no_stock]
    rows = [[g.label, money(g.profit), *shown(g)] for g in by_profit([review, *alone])]
    gain, trained = against_rule(plant, review), Comparison(same.planner(RL_PLANNER), review)
    return [
        f"**The {plant.name} plant, {seeds_named(review.seeds)}:**",
        "",
        *table(("Who decides", "Profit", *MEASURE_HEADS), rows),
        f"The review made {gap_words(gain.gap)} than {code(review.planner)} alone "
        f"({profit_words(gain)}), at {fill_words(gain)}. The RL planner alone made "
        f"{gap_words(trained.gap)} than the review, at {fill_words(trained)}."
        f"{_late_penalties(plant, gain)}",
        "",
    ]


def _late_penalties(plant: Plant, gain: Comparison) -> str:
    """How much of the review's gain is late penalties saved, and what those are on average."""
    with_it, without = (round(group.mean("penalties")) for group in (gain.ours, gain.theirs))
    saved, alone = without - with_it, plant.main.planner(gain.theirs.planner)
    share = f", so {money(saved)} of the {money(gain.gap)} is late penalties saved"
    usual = round(alone.mean("penalties"))
    # Only where the penalties are most of the gain does an unlucky seed say much about it.
    lucky = without > usual and saved > gain.gap / 2
    return (
        f" Late orders cost {money(with_it)} with the review and {money(without)} without"
        f"{share if 0 < saved < gain.gap else ''}. Over {seeds_named(alone.seeds)} they cost "
        f"{code(alone.planner)} {money(usual)} on average"
        f"{', so this seed gave the review more to win back than usual' if lucky else ''}."
    )


def _changes(reviews: Sequence[Run]) -> list[str]:
    head = ("Plant", "Seed", *CHANGE_WORDS.values(), "Refused changes", "Ticks left as planned")
    rows = []
    for run in reviews:
        found, done = run.result["comparison"], run.metrics["claude_changes"]
        counts = [str(done[kind]) for kind in CHANGE_WORDS]
        still = [
            str(found["refused"]),
            pct(found["unchanged_pct"]),
            str(run.result["failed_turns"]),
        ]
        rows.append([run.config, str(run.seed), *counts, *still])
    return [
        "**What Claude changed.** A job moved and put back counts as two moves, and repairs are "
        "those on top of the planner's. When a turn fails, the planner's schedule stands for that "
        "tick, with any change made before the failure.",
        "",
        *table((*head, "Failed turns"), rows),
    ]


def other_commits(evidence: Evidence) -> list[tuple[str, str, str]]:
    """The plants whose review was measured on another commit than the planners beside it: with the
    review's commit and the planners'."""
    found = dict.fromkeys(
        (plant.name, run.result["commit"], other.result["commit"])
        for plant, review in evidence.reviewed
        for run in review.runs
        for other in plant.main.planner(review.planner).runs
    )
    return [one for one in found if one[1] != one[2]]


# Cost ----------------------------------------------------------------------


def cost_a_tick(review: Group) -> str:
    return price(mean(run.result["cost"] for run in review.runs) / DEFAULT_TICKS)


def chat_costs(chats: Iterable[Run]) -> dict[str, list[float]]:
    """By model, what a message cost in each conversation."""
    found: dict[str, list[float]] = defaultdict(list)
    for run in chats:
        found[run.result["model"]].append(run.result["cost"] / len(run.result["messages"]))
    return dict(sorted(found.items()))


def cost_section(evidence: Evidence) -> list[str]:
    lines = [
        "- **The planners cost nothing to run.** The RL planner is a small trained network that "
        "runs on the computer itself, and so does its training. The others are ordinary code. None "
        "of them calls Claude or any other service.",
    ]
    if evidence.chats:
        prices = [f"{span(c, price)} on {code(m)}" for m, c in chat_costs(evidence.chats).items()]
        lines.append(
            f"- **The chat costs by the message:** {names(prices)}. A tick costs nothing, however "
            "long the plant runs."
        )
    if evidence.reviewed:
        ticks = [
            f"{cost_a_tick(review)} on the {plant.name} plant ("
            f"{names(price(run.result['cost']) for run in review.runs)} for the run)"
            for plant, review in evidence.reviewed
        ]
        lines.append(
            "- **The review costs by the tick,** whether it changes anything or not: "
            f"{names(ticks)}, on {code(DEFAULT_MODEL)}."
        )
    if evidence.paid_runs:
        sizes = sorted((r.result["tokens"]["largest_prompt"], r.config) for r in evidence.paid_runs)
        largest = {plant: f"{size:,} tokens on the {plant} plant" for size, plant in sizes}
        lines += [
            "",
            "Claude is billed by the token, a piece of a word. The costs above are the tokens the "
            "API reported, at its list prices. What Claude is sent depends on the orders and "
            "machines that need attention, not on how many products the plant has: the largest "
            f"request was {names(largest.values())}.",
        ]
    return [*lines, ""]
