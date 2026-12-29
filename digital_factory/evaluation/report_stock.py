"""The evaluation report's section on the stock cover: what the planners make when they keep more
or less stock, which cover was chosen for each plant and how, what it does in a short run, and how
the planners compare at it.

The cover was chosen in runs that aren't stored with these. How that was done,
and what else no stored run holds, is in the constants below. What the stored
runs say about the choice is worked out from them.
"""

from collections.abc import Iterable, Mapping, Sequence

from digital_factory.evaluation.report_planners import (
    BOTH,
    ON_TIME,
    Measure,
    beside_both,
    versus,
)
from digital_factory.evaluation.report_runs import (
    HAND_SET,
    RULE,
    SET_HEADS,
    Comparison,
    Covers,
    Evidence,
    Group,
    RunSet,
    cells,
    cover_of,
    fill_words,
    profit_words,
)
from digital_factory.evaluation.report_text import (
    code,
    config_path,
    gap_words,
    money,
    more,
    number,
    pct,
    seeds_named,
    span,
    table,
)
from digital_factory.evaluation.report_training import trainings
from digital_factory.plant.config import names, plural
from digital_factory.policies.policy_files import policy_facts, policy_path
from digital_factory.policies.registry import PLANNER_NAMES, RL_PLANNER
from digital_factory.training.seeds import choosing_seeds

STOCK = "How much stock to keep"

# How the cover of each plant was chosen, before any run reported here: the RL planner ran the plant
# at each of the covers `TRIED`, for `CHOSEN_OVER` ticks, on the seeds `CHOSEN_ON` by plant config.
# Of the covers whose mean profit was within `TIE` percent of the highest, the one with the highest
# fill rate was taken. The highest profit itself was at `EARNED_MOST_AT`.
TRIED = (6, 9, 12, 15, 18, 24)
CHOSEN_OVER = 200
CHOSEN_ON = {"small": choosing_seeds(40), "large": choosing_seeds(12)}
TIE = 1
EARNED_MOST_AT = {"small": 18, "large": 15}
# By plant config, the cover at which its policy was then trained once more, with the settings of
# the first training. On the seeds of `CHOSEN_ON`, over `CHOSEN_OVER` ticks, each new policy earned
# no more than the present one and had a lower fill rate, so neither was kept.
TRAINED_AGAIN_AT = {"small": 18, "large": 18}
# By plant config, its own cover, the chosen one and the ticks of a run: the seeds, and how much
# more (in percent) the RL planner made at the chosen cover when the stock and the running jobs left
# at the end are counted at the cost of their materials. Measured once, in the same runs as those
# reported here; a `result.json` doesn't hold what is left.
WITH_LEFTOVERS = {
    ("small", 6, 18, 50): (range(2000, 2100), 3.0),
    ("large", 6, 18, 50): (range(2000, 2020), -1.3),
}
# The plants on which a rule that varies the cover was tried against the best fixed one: 4 numbers
# (a constant, order work waiting, stock work waiting, margin), tuned on other orders than those it
# was measured on. Over 200 ticks its mean profit was within one standard error of the other's.
VARIED_ON = {"small", "large"}
LATE = 50  # % of orders on time: a planner with less has fallen behind

MATERIALS = Measure("Materials bought", "materials_cost", money)
# What a cover changes in a run, in the order of the table's columns.
CHANGED = (
    Measure("Mean profit", "profit", money),
    Measure("Fill rate", "fill_rate_pct", pct),
    ON_TIME,
    MATERIALS,
    Measure("Units in stock, on average", "average_stock", number),
)


def stock_section(evidence: Evidence) -> list[str]:
    if not evidence.covers:
        return []
    return [
        "When a product's stock and the jobs for it fall short of the stock cover, a planner "
        f"queues a job for more. The plants' configs set it to {own_named(evidence.covers)}. Here "
        "the planners ran the same orders at other covers too."
        f"{_run_again(evidence.covers)} A difference counts as clear if its mean is at least twice "
        "its standard error. A cover is judged so at each length of run. One planner clearly leads "
        "another only if it does in every set of runs.",
        "",
        *_how_chosen(evidence),
        *(line for covers in evidence.covers for line in _on_plant(covers)),
        *_shorter_runs(evidence.covers),
        *_planners(evidence.covers),
        *_varied(evidence.covers),
    ]


def ticks_named(covers: Mapping[str, int]) -> str:
    """The stock cover of each plant: '18 ticks', or '12 ticks on the small plant and 18 ticks on
    the large plant'."""
    if len(set(covers.values())) == 1:
        return plural(next(iter(covers.values())), "tick")
    return names(f"{plural(ticks, 'tick')} on the {plant} plant" for plant, ticks in covers.items())


def trained_at(covers: Covers) -> int | None:
    """The stock cover at which the policy that runs the plant at the chosen one was trained: that
    of the config its training ran on."""
    return cover_of(policy_facts(policy_path(covers.at_chosen.config))["plant"])


def chosen_named(covers: Iterable[Covers]) -> str:
    return ticks_named({one.name: one.chosen for one in covers})


def own_named(covers: Iterable[Covers]) -> str:
    return ticks_named({one.name: one.own for one in covers})


def _run_again(covers: Sequence[Covers]) -> str:
    """That the runs at a plant's own cover gave the figures of those in the other sections, if
    they did: the two may have measured different versions of the code."""
    before = {
        (run.config, run.who, run.ticks, run.seed): run.metrics
        for one in covers
        for runs in one.plant.sets
        for group in runs.groups
        for run in group.runs
    }
    again = [
        (before[key], run.metrics)
        for one in covers
        for group in one.sets[one.own].groups
        for run in group.runs
        if (key := (one.name, run.who, run.ticks, run.seed)) in before
    ]
    if not again or any(first != second for first, second in again):
        return ""
    return (
        f" The runs at {own_named(covers)} were made again for this, and those that another "
        "section has too gave the same figures as there."
    )


# The choice ------------------------------------------------------------------


def _how_chosen(evidence: Evidence) -> list[str]:
    covers = [one for one in evidence.covers if one.name in CHOSEN_ON]
    if not covers:
        return []
    seeds = names(f"{seeds_named(CHOSEN_ON[one.name])} of the {one.name} plant" for one in covers)
    most = ticks_named({one.name: EARNED_MOST_AT[one.name] for one in covers})
    configs = names(code(config_path(one.at_chosen.name)) for one in covers)
    return [
        "**How the cover was chosen.** The RL planner ran each plant at "
        f"{names(map(str, TRIED))} ticks, over {CHOSEN_OVER} ticks, on {seeds}."
        f"{_apart(evidence, covers)} The rule, fixed before those runs: of the covers within "
        f"{TIE}% of a plant's highest mean profit, take the one with the highest fill rate. **By "
        f"that rule the best of those tried was {chosen_named(covers)}** ({configs}). The highest "
        f"profit alone was at {most}.",
        "",
    ]


def _apart(evidence: Evidence, covers: Sequence[Covers]) -> str:
    """How the runs that the cover was chosen in stand to those reported, and to the training."""
    chosen_on = {one.name: {*CHOSEN_ON[one.name]} for one in covers}
    stored = {run.seed for run in evidence.runs} | {run.seed for _, run in evidence.left_out}
    text = ""
    if not any(stored & seeds for seeds in chosen_on.values()):
        text = " Those runs aren't stored with the ones compared in this report, so it can't work "
        text += "the choice out again."
    picked = {one.plant.name: {*one.choosing} for one in trainings(evidence)}
    if all(picked[plant] & seeds for plant, seeds in chosen_on.items()):
        text += " The RL planner's policies had been picked on the same seeds."
    return text


def _by_the_rule(sets: Mapping[int, RunSet]) -> int:
    """The cover that the rule would choose on these runs."""
    ran = {cover: runs.planner(RL_PLANNER) for cover, runs in sets.items()}
    most = max(group.profit for group in ran.values())
    level = [cover for cover, g in ran.items() if g.profit >= most - abs(most) * TIE / 100]
    return max(level, key=lambda cover: ran[cover].fill)


# A plant at every cover --------------------------------------------------------


def _on_plant(covers: Covers) -> list[str]:
    chosen, own = covers.chosen, covers.own
    seeds = seeds_named(covers.sets[chosen].seeds)
    planners = _ran(*covers.sets.values())
    rows = [
        [_row_head(covers, cover), *(_cell(runs, name) for name in planners)]
        for cover, runs in covers.sets.items()
    ]
    return [
        f"**The {covers.name} plant,** over {covers.ticks} ticks, on {seeds}. "
        "The cells show mean profit / fill rate / on-time delivery:",
        "",
        *table(("Stock cover", *map(code, planners)), rows),
        f"- **The choice, on these orders:** {_choice(covers)}",
        f"- **The RL planner at {chosen} ticks against {own}:** {_gain(covers.gain())}",
        *_others(covers),
        "",
    ]


def _ran(*sets: RunSet) -> list[str]:
    """The planners in any of the sets, as the report lists them."""
    found = {group.planner for runs in sets for group in runs.groups}
    return [name for name in reversed(PLANNER_NAMES) if name in found]


def _row_head(covers: Covers, cover: int) -> str:
    if cover == covers.chosen:
        return f"**{cover} ticks, chosen**"
    return f"{cover} ticks{', as in the config' if cover == covers.own else ''}"


def _cell(runs: RunSet, planner: str) -> str:
    """A planner's three figures; empty if it didn't run at that cover."""
    if planner not in _ran(runs):
        return ""
    group = runs.planner(planner)
    return f"{money(group.profit)} / {pct(group.fill)} / {_on_time(group)}"


def _on_time(group: Group) -> str:
    return ON_TIME.show(group.mean(ON_TIME.key))


def better(covers: Covers) -> dict[int, Comparison]:
    """The covers at which the RL planner earned more than at the chosen one, each against it."""
    return {cover: c for cover, c in _against_chosen(covers).items() if c.gap > 0}


def _against_chosen(covers: Covers) -> dict[int, Comparison]:
    chosen = covers.sets[covers.chosen].planner(RL_PLANNER)
    return {
        cover: Comparison(runs.planner(RL_PLANNER), chosen)
        for cover, runs in covers.sets.items()
        if cover != covers.chosen
    }


def _choice(covers: Covers) -> str:
    """What the runs reported here say of the cover that was chosen in others."""
    ahead = better(covers)
    told = [f"{cover} ticks made {_made(c)}, at {fill_words(c)}" for cover, c in ahead.items()]
    text = f"by profit alone {covers.chosen} ticks wasn't the best here. {'; '.join(told)}."
    if not ahead:
        others = _against_chosen(covers)
        second = max(others, key=lambda cover: others[cover].gap)
        lead = Comparison(others[second].theirs, others[second].ours)
        text = f"the RL planner earned the most at {covers.chosen} ticks: {_made(lead)} than at "
        text += f"{second}, the next best, at {fill_words(lead)}."
    again = _by_the_rule(covers.sets)
    return f"{text} The rule would choose {again} {'again' if again == covers.chosen else 'here'}."


def _made(c: Comparison) -> str:
    """'$1,133 more a run (0.8% more, not clear)'."""
    return f"{gap_words(c.gap)} a run ({profit_words(c)}, {'clear' if c.leads else 'not clear'})"


def _gain(c: Comparison) -> str:
    clear = " The gain is clear." if c.leads else " That is no clear gain."
    return (
        f"{versus(c)}{clear} On-time delivery was {_on_time(c.ours)} against {_on_time(c.theirs)}."
    )


def _others(covers: Covers) -> list[str]:
    """How the other planners did at the chosen cover, and which of them made a loss."""
    own, chosen = covers.sets[covers.own], covers.sets[covers.chosen]
    both = [name for name in _ran(chosen) if name in _ran(own) and name != RL_PLANNER]
    lost = [name for name in both if max(_profits(covers, name)) < 0]
    gaps = {name: covers.gain(name).gap for name in both if name not in lost}
    gained = [code(name) for name, gap in gaps.items() if gap > 0]
    fell = [code(name) for name, gap in gaps.items() if gap < 0]
    told = [f"{names(gained)} earned more"] if gained else []
    told += [f"{names(fell)} earned less"] if fell else []
    text = f" {', '.join(told)}." if told else ""
    text += "".join(_loss(covers, name) for name in lost)
    if all(covers.gain(name).points > 0 for name in both):
        text += " All of them delivered more from stock."
    text += _fallen_behind(chosen, both)
    head = f"- **The others at {covers.chosen} ticks against {covers.own}:**"
    return [head + text] if text else []


def _profits(covers: Covers, name: str) -> list[float]:
    """What a planner made at each cover it ran at, the lowest cover first."""
    return [runs.planner(name).profit for runs in covers.sets.values() if name in _ran(runs)]


def _loss(covers: Covers, name: str) -> str:
    made = _profits(covers, name)
    grew = ", a larger one the more stock it kept" if made == sorted(made, reverse=True) else ""
    return f" {code(name)} made a loss at every cover{grew}."


def _fallen_behind(runs: RunSet, planners: Iterable[str]) -> str:
    """What became of the orders of the planners that shipped few on time, beside the RL planner's;
    '' if there is none."""
    late = [runs.planner(name) for name in planners]
    late = [group for group in late if group.mean(ON_TIME.key) < LATE]
    if not late:
        return ""
    ours = runs.planner(RL_PLANNER)
    on_time, paid, gone = (
        (names(show(group.mean(key)) for group in late), show(ours.mean(key)))
        for key, show in ((ON_TIME.key, pct), ("penalties", money), ("orders_cancelled", number))
    )
    return (
        f" In runs this long {names(code(group.planner) for group in late)} fell behind with their "
        f"orders: they shipped {on_time[0]} on time (the RL planner {on_time[1]}), paid {paid[0]} "
        f"a run in late penalties ({paid[1]}), and had {gone[0]} orders cancelled ({gone[1]})."
    )


# Shorter runs ------------------------------------------------------------------


def shorter(covers: Iterable[Covers]) -> list[tuple[Covers, Comparison]]:
    """What the RL planner made at the chosen cover against the plant's own, in each set of runs
    shorter than those the covers are compared in."""
    return [
        (one, _of_rl(own, chosen))
        for one in covers
        for own, chosen in one.beside
        if chosen.ticks < one.ticks
    ]


def _of_rl(own: RunSet, chosen: RunSet) -> Comparison:
    return Comparison(chosen.planner(RL_PLANNER), own.planner(RL_PLANNER))


def costs_at_first(covers: Sequence[Covers]) -> bool:
    """Whether more stock earned less in every set of shorter runs."""
    found = shorter(covers)
    return bool(found) and all(c.gap < 0 and one.chosen > one.own for one, c in found)


def left_at_the_end(found: Iterable[tuple[Covers, Comparison]]) -> list[tuple[str, float, str]]:
    """By plant, what the chosen cover made with the leftovers counted, in percent, and how much of
    its loss they explain; [] unless that was measured for every one of these comparisons."""
    told = []
    for one, c in found:
        key = (one.name, one.own, one.chosen, c.ours.runs[0].ticks)
        seeds, more_made = WITH_LEFTOVERS.get(key, ((), 0.0))
        if c.ours.seeds != [*seeds] or c.share is None:
            return []
        part = "all" if more_made >= 0 else "most" if more_made > c.share / 2 else "part"
        told.append((one.name, more_made, part))
    return told


def lengths(found: Iterable[tuple[Covers, Comparison]]) -> str:
    """How long the runs compared are: '50 ticks'."""
    return f"{names(map(str, sorted({c.ours.runs[0].ticks for _, c in found})))} ticks"


def on_each(found: Iterable[tuple[Covers, Comparison]]) -> str:
    """'5.1% more on the small plant and 2.0% more on the large plant'."""
    return names(f"{profit_words(c)} on the {one.name} plant" for one, c in found)


def _shorter_runs(covers: Sequence[Covers]) -> list[str]:
    found = shorter(covers)
    if not found:
        return []
    rows = [
        [*cells(one.name, chosen), f"{one.own} / {one.chosen}"]
        + [
            " / ".join(m.show(runs.planner(RL_PLANNER).mean(m.key)) for runs in (own, chosen))
            for m in CHANGED
        ]
        for one in covers
        for own, chosen in one.beside
    ]
    return [
        "**Shorter runs, beside the longer ones.** The cells show the RL planner at the config's "
        "cover / at the chosen one, a run on average. The shorter runs at the config's cover are "
        "those of the other sections:",
        "",
        *table((*SET_HEADS, "Stock cover", *(m.head for m in CHANGED)), rows, left=4),
        *(_why_less(found) if costs_at_first(covers) else []),
    ]


def _why_less(found: Sequence[tuple[Covers, Comparison]]) -> list[str]:
    """Why a short run undervalues stock, and how much of the loss that explains."""
    clearly = "clearly " if all(Comparison(c.theirs, c.ours).leads for _, c in found) else ""
    paid = names(
        f"{money(round(c.ours.mean(MATERIALS.key)) - round(c.theirs.mean(MATERIALS.key)))} more on "
        f"the {one.name} plant"
        for one, c in found
    )
    text = f"Over {lengths(found)} the RL planner {clearly}earned less at the chosen cover: "
    text += f"{on_each(found)}. A short run undervalues stock. It begins with an empty plant, so "
    text += f"the stock has to be built up first, its materials are paid for at once ({paid}), and "
    text += "what is left at the end counts for nothing."
    if told := left_at_the_end(found):
        made = names(f"{more([by])} on the {plant} plant" for plant, by, _ in told)
        parts = names(f"{part} of it on the {plant} plant" for plant, _, part in told)
        text += " With the stock and the running jobs left then counted at the cost of their "
        text += (
            f"materials, the chosen cover made {made}. So the leftovers explain the loss: {parts}."
        )
    return [text, ""]


def _varied(covers: Iterable[Covers]) -> list[str]:
    """That a cover which changes while the plant runs was tried, and brought nothing clear."""
    if not {one.name for one in covers} <= VARIED_ON:
        return []
    return [
        "**A cover that changes while the plant runs** was tried too: a simple rule set it for "
        "each product family by the work waiting and the margin. Over 200 ticks, on orders it "
        "wasn't tuned on, it didn't clearly earn more than the best fixed cover, so the cover "
        "stays fixed. Those runs aren't stored with the ones compared in this report.",
        "",
    ]


# The planners at the chosen cover ------------------------------------------------


def _planners(covers: Sequence[Covers]) -> list[str]:
    sets = [(cells(one.name, runs), runs) for one in covers for runs in one.at_chosen.sets]
    return [
        f"**The planners at the chosen cover.** The RL planner against {names(map(code, BOTH))}, "
        f"all at {chosen_named(covers)}, a run on average, with the number of seeds on which it "
        "earned more:",
        "",
        *beside_both(sets),
        *(_verdict(one, name) for one in covers for name in BOTH),
        *_without_training([runs for _, runs in sets]),
        *_narrower(covers),
        "",
    ]


def _verdict(covers: Covers, name: str) -> str:
    """Whether the RL planner earns more than another at the chosen cover, and whether it does at
    the plant's own."""
    found, leads = covers.at_chosen.against(name), covers.at_chosen.leads(name)
    led, at_own = covers.plant.leads(name), f"at {covers.own} ticks"
    told = (
        "clearly earned" if leads else "no longer clearly earned" if led else "didn't clearly earn"
    )
    made = names(
        f"{profit_words(c)} over {runs.ticks} ticks"
        + ("" if leads else " (clear)" if c.leads else " (not clear)")
        for c, runs in zip(found, covers.at_chosen.sets, strict=True)
    )
    text = f"- **On the {covers.name} plant it {told} more than {code(name)}:** {made}, at "
    text += f"{fill_words(*found)}."
    if led and not leads:
        text += f" {at_own.capitalize()} its lead was clear "
        text += f"({profit_words(*covers.plant.against(name))})."
    elif not led:
        text += f" It didn't {at_own}{'' if leads else ' either'}."
    theirs, ours = covers.gain(name).gap, covers.gain().gap
    if not leads and theirs > ours > 0:
        text += (
            f" Over {covers.ticks} ticks the change was worth {money(theirs)} a run to "
            f"{code(name)}, and {money(ours)} to the RL planner."
        )
    return text


def _without_training(sets: Sequence[RunSet]) -> list[str]:
    """How much of the RL planner's gain over the best rule `hand_set` reached, if there is one in
    every set."""
    gains = [(runs.compare(RULE, HAND_SET).gap, runs.compare(RULE).gap) for runs in sets]
    if any(min(by_hand, ours) <= 0 for by_hand, ours in gains):
        return []
    share = span((100 * by_hand / ours for by_hand, ours in gains), "{:.0f}%".format)
    sold = all(runs.compare(HAND_SET).points < 0 for runs in sets)
    return [
        f"- **What needs no training:** {code(HAND_SET)} reached {share} of the RL planner's gain "
        f"over {code(RULE)}{', and had the higher fill rate in every set of runs' if sold else ''}."
    ]


def _narrower(covers: Sequence[Covers]) -> list[str]:
    """That the RL planner's fill rate is closer to the best rule's than on the same orders at the
    plant's own cover, if it is in every set."""
    pairs = [(own.compare(RULE), new.compare(RULE)) for one in covers for own, new in one.beside]
    if any(max(-now.points, 0) >= -before.points for before, now in pairs):
        return []
    before, now = (
        fill_words(*its).removeprefix("a fill rate ") for its in zip(*pairs, strict=True)
    )
    return [
        f"- **Its fill rate is closer to that of {code(RULE)}:** {now}, and on the same orders at "
        f"{own_named(covers)} {before}."
    ]
