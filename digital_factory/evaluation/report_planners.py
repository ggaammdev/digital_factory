"""The evaluation report's sections on the planners: each plant, the other seeds and longer runs,
and the stock sales the RL planner loses.

The fill rate stands next to the profit in every table and every comparison:
the RL planner earns more while it delivers less from stock, and neither figure
tells that alone.
"""

from collections.abc import Callable, Iterable
from typing import NamedTuple

from digital_factory.evaluation.chat_script import SEED
from digital_factory.evaluation.report_runs import (
    HAND_SET,
    RULE,
    SET_HEADS,
    Comparison,
    Evidence,
    Group,
    Plant,
    RunSet,
    fill_words,
    profit_words,
)
from digital_factory.evaluation.report_text import (
    code,
    config_path,
    gap_words,
    length,
    money,
    more,
    number,
    pct,
    seeds_named,
    span,
    table,
)
from digital_factory.plant.config import names, plural
from digital_factory.policies.registry import RL_PLANNER

MORE_SEEDS = "More seeds and longer runs"
MOST_LISTED = 8  # seeds named one by one; of more, only the worst
BOTH = (RULE, HAND_SET)  # those the RL planner is measured against, as the tables name them
AS_PUNCTUAL = 2  # percentage points between two on-time deliveries that count as about the same


class Measure(NamedTuple):
    """A column of a table, from the metric `key` of the runs."""

    head: str
    key: str
    show: Callable[[float], str]


ON_TIME = Measure("On-time delivery", "on_time_delivery_pct", pct)
MEASURES = (
    Measure("Fill rate", "fill_rate_pct", pct),
    ON_TIME,
    Measure("Stock orders lost", "orders_lost", number),
    Measure("Changeovers", "changeover_ticks", number),
)
MEASURE_HEADS = tuple(measure.head for measure in MEASURES)


def shown(group: Group) -> list[str]:
    return [measure.show(group.mean(measure.key)) for measure in MEASURES]


def signed(c: Comparison) -> list[str]:
    """The difference in profit and in the fill rate: '+$5,220 (+30.0%)' and '-15.0 points'."""
    share = "" if c.share is None else f" ({c.share:+.1f}%)"
    return [
        f"{'+' if c.gap > 0 else ''}{money(c.gap)}{share}",
        f"{c.points:+.1f} points",
    ]


# A plant ------------------------------------------------------------------


def plant_section(plant: Plant, evidence: Evidence) -> list[str]:
    config, runs = plant.config, plant.main
    head = ("Planner", "Mean profit", *MEASURE_HEADS, "Lowest profit", "Highest profit")
    rows = [
        [g.label, money(g.profit), *shown(g), money(min(g.profits)), money(max(g.profits))]
        for g in runs.groups
    ]
    against = {name: runs.compare(name) for name in (RULE, HAND_SET)}
    return [
        f"The plant has {len(config.machines)} machines in {plural(len(config.groups), 'group')} "
        f"and makes {config.sku_count:,} products. About "
        f"{runs.planner(RULE).mean('orders_placed'):,.0f} orders arrive in a run of "
        f"{runs.ticks} ticks. Its prices and costs are in {code(config_path(plant.name))}. The "
        f"table is of {seeds_named(runs.seeds)}:",
        "",
        *table(head, rows),
        "The RL planner, on the same orders:",
        "",
        *(f"- **Against {code(name)}:** {versus(c)}" for name, c in against.items()),
        "",
        *_first_lead(plant),
        *_seed_of_the_runs_on_claude(against, evidence),
        *(line for group in runs.groups if group.no_stock for line in _no_stock(group, plant)),
    ]


def versus(c: Comparison) -> str:
    """How one planner did against another: profit with the fill rate, then seed by seed, and where
    it did worse, each seed with its amount unless there are many."""
    gaps = c.gaps
    worse = {seed: gap for seed, gap in gaps.items() if gap < 0}
    text = (
        f"{gap_words(c.gap)} profit a run ({profit_words(c)}: {money(c.ours.profit)} against "
        f"{money(c.theirs.profit)}), at {fill_words(c)} ({pct(c.ours.fill)} against "
        f"{pct(c.theirs.fill)}). It earned more on {c.better} seeds; seed by seed, from "
        f"{gap_words(min(gaps.values()))} to {gap_words(max(gaps.values()))}."
    )
    if len(worse) > MOST_LISTED:
        return f"{text} It earned the least beside it on seed {min(gaps, key=lambda s: gaps[s])}."
    listed = [f"seed {seed} ({gap_words(gap)})" for seed, gap in worse.items()]
    return f"{text} **It earned less on {names(listed)}.**" if listed else text


def _first_lead(plant: Plant) -> list[str]:
    """A warning when the lead in the table isn't one in the plant's other sets of runs."""
    gone = [
        code(name)
        for name in (RULE, HAND_SET)
        if plant.main.compare(name).leads and not plant.leads(name)
    ]
    if not gone:
        return []
    return [
        f"**Don't go by this lead over {names(gone)} alone:** taking all sets of runs together, it "
        f'isn\'t clear that there is one (see "{MORE_SEEDS}").',
        "",
    ]


def _seed_of_the_runs_on_claude(against: dict[str, Comparison], evidence: Evidence) -> list[str]:
    """A warning when the RL planner did worse on the seed people are most likely to try."""
    behind = [code(name) for name, c in against.items() if c.gaps.get(SEED, 0) < 0]
    if not behind:
        return []
    too = ", which Claude's review and the check of the chat ran on too," if evidence.chats else ""
    return [
        f"On seed {SEED}{too} the RL planner earned less than {names(behind)}. Somebody who runs "
        f"that seed will see it behind after {against[RULE].ours.runs[0].ticks} ticks.",
        "",
    ]


def _no_stock(row: Group, plant: Plant) -> list[str]:
    """What the row with no stock kept shows against the same planner with stock."""
    stocked = plant.main.planner(row.planner)
    costs = " So lost stock sales do cost money." if row.profit < stocked.profit else ""
    return [
        "**No stock kept.** In one row a setting is changed "
        f"({code(config_path(row.runs[0].config))}): no stock is made for the products sold from "
        f"stock. {code(row.planner)} then made {gap_words(row.profit - stocked.profit)} a run "
        f"than with stock, at a fill rate of {pct(row.fill)} against {pct(stocked.fill)}.{costs}",
        "",
    ]


# More seeds and longer runs --------------------------------------------------


def more_section(evidence: Evidence) -> list[str]:
    main = [plant.main for plant in evidence.plants]
    others = [(cells, runs) for cells, runs in evidence.sets if runs not in main]
    if not others:
        return []
    rows = [
        [*cells, g.label, money(g.profit), *shown(g)] for cells, runs in others for g in runs.groups
    ]
    lengths = names(length(ticks) for ticks in sorted({runs.ticks for _, runs in others}))
    return [
        "A few seeds can favour one planner by luck. And a run begins with an empty plant, so a "
        "short one says little about how a planner does once queues have built up. So three of the "
        f"planners also ran other seeds, for {lengths}:",
        "",
        *table((*SET_HEADS, "Planner", "Mean profit", *MEASURE_HEADS), rows, left=4),
        "The RL planner against the other two in every set of runs, a run on average, with the "
        "number of seeds on which it earned more:",
        "",
        *beside_both(evidence.sets),
        "What follows. A lead counts as clear if, in every set of runs, the mean difference is at "
        "least twice its standard error, a measure of what the luck of the seeds does to it:",
        "",
        *(_conclusion(plant, name) for plant in evidence.plants for name in BOTH),
        "",
    ]


def beside_both(sets: Iterable[tuple[list[str], RunSet]]) -> list[str]:
    """A table of the RL planner against the other two, a row for each set of runs."""
    rows = [
        cells + [cell for c in map(runs.compare, BOTH) for cell in (*signed(c), c.better)]
        for cells, runs in sets
    ]
    heads = [
        head
        for name in BOTH
        for head in (f"Profit against {code(name)}", "Fill rate", "Earned more on")
    ]
    return table((*SET_HEADS, *heads), rows, left=3)


def _conclusion(plant: Plant, name: str) -> str:
    """Whether the RL planner earns more than another on a plant, going by every set of runs."""
    found, leads = plant.against(name), plant.leads(name)
    made = names(
        f"{profit_words(c)} on {seeds_named(runs.seeds)} over {runs.ticks} ticks"
        for c, runs in zip(found, plant.sets, strict=True)
    )
    verdict = "clearly earned" if leads else "didn't clearly earn"
    text = f"- **On the {plant.name} plant it {verdict} more than {code(name)}:** "
    text += f"{profit_words(*found) if leads else made}, at {fill_words(*found)}."
    for short, long in plant.both_lengths():
        a, b = short.compare(name), long.compare(name)
        text += (
            f" On {seeds_named(long.seeds)}, which ran at both lengths, it made {profit_words(a)} "
            f"over {short.ticks} ticks at {fill_words(a)}, and {profit_words(b)} over {long.ticks} "
            f"at {fill_words(b)}."
        )
        shares = [c.share for c in (found[0], a, b) if c.share is not None]
        if not leads and len(shares) == 3 and shares[0] - shares[1] > abs(shares[1] - shares[2]):
            text += (
                f" So the larger lead on {seeds_named(plant.main.seeds)} comes from those seeds "
                "more than from the length of the runs."
            )
    return text


# The stock sales the RL planner loses ----------------------------------------

SOLD_LESS = (
    Measure("Fill rate", "fill_rate_pct", pct),
    Measure("Units in stock, on average", "average_stock", number),
    ON_TIME,
    Measure("Late penalties", "penalties", money),
    Measure("Orders cancelled", "orders_cancelled", number),
)


def lost_stock_section(evidence: Evidence) -> list[str]:
    """How much less the RL planner delivers from stock, and what that may be for; [] if it
    doesn't."""
    if any(c.points >= 0 for c in evidence.against(RULE)):
        return []
    order = (RL_PLANNER, HAND_SET, RULE)
    rows = [
        cells
        + [" / ".join(m.show(runs.planner(who).mean(m.key)) for who in order) for m in SOLD_LESS]
        for cells, runs in evidence.sets
    ]
    return [
        f"The RL planner's fill rate was lower than that of {code(RULE)} in every set of runs. The "
        f"cells show the RL planner / {code(HAND_SET)} / {code(RULE)}, a run on average:",
        "",
        *table((*SET_HEADS, *(m.head for m in SOLD_LESS)), rows, left=3),
        *_why(evidence),
        "**Whether that trade suits a company is for the company to say.** One that sells from "
        "stock may well object to it: a customer who finds the shelf empty may not come back, and "
        "neither the emulated plant nor the training counts that. A training that charges for "
        "lost stock sales might make another trade; this report has none.",
        "",
    ]


def _why(evidence: Evidence) -> list[str]:
    """What the trade brings against the best rule, and what it doesn't explain, as far as the
    figures of every set agree."""
    against_rule, by_hand, lines = evidence.against(RULE), evidence.against(HAND_SET), []
    if all(
        c.leads
        and min(_higher(c, ON_TIME.key), _higher(c, "revenue")) > 0
        and max(_higher(c, "penalties"), _higher(c, "average_stock")) < 0
        for c in against_rule
    ):
        ticks = {f.cancel_after for plant in evidence.plants for f in plant.config.families}
        late = names(str(one) for one in sorted(ticks - {None}))
        sold = list(map(_sold, against_rule))
        saved = [-100 * _higher(c, "penalties") / c.gap for c in against_rule]
        lines += [
            f"**What it gets for that.** Against {code(RULE)} it kept less stock and shipped more "
            "of the made-to-order orders on time. A late order loses part of its price every tick, "
            f"and one that is {late} ticks late is cancelled and pays nothing. The late penalties "
            f"saved come to {span(saved, pct)} of its gain. It also sold for {more(sold)} in all, "
            "although it lost more sales from stock. So against that rule the trade pays here, "
            "though the lost sales take away part of the gain.",
            "",
        ]
    if all(c.points < 0 and abs(_higher(c, ON_TIME.key)) < AS_PUNCTUAL for c in by_hand):
        sold = names(
            f"{more([_sold(c) for c in plant.against(HAND_SET)])} on the {plant.name} plant"
            for plant in evidence.plants
        )
        lines += [
            f"**What that doesn't explain.** {code(HAND_SET)} was about as punctual, with a fill "
            f"rate {span((-c.points for c in by_hand), '{:.1f}'.format)} points higher. So "
            "being on time doesn't require giving up that much stock. In all, the RL "
            f"planner sold for {sold} than {code(HAND_SET)} did. The training rewarded money "
            "alone, and a customer turned away costs only that one sale. Why the network goes "
            f"further than {code(HAND_SET)} can't be read out of it.",
            "",
        ]
    return lines


def _sold(c: Comparison) -> float:
    """How much more was sold in all, in percent."""
    return 100 * _higher(c, "revenue") / c.theirs.mean("revenue")


def _higher(c: Comparison, key: str) -> float:
    return c.ours.mean(key) - c.theirs.mean(key)
