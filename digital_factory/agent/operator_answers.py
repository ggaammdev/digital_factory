"""The text of the answers that only the operator reads: Claude in the chat, on a control loop.

`agent/operator_tools.py` calls the functions here. The lookups that the
operator shares with Claude's review are in `agent/answers.py`, and so are the
rules for the size of an answer, which hold here too.

The planner has planned the tick again by the time a change is answered, so
what the answers say of a job is the schedule with the change in it. An answer
to a change gives facts: where the job is and when it is expected to finish,
now and before. It never says what the change costs or gains in money. Nobody
can tell: the planner schedules everything else around it from then on. What
the plant charges for a repair is a fact like the others.
"""

from collections.abc import Iterable, Sequence
from dataclasses import replace

from digital_factory.agent.answers import (
    State,
    cut,
    job_facts,
    job_row,
    overview_text,
    short_skus,
    skus_stocked,
    stocked,
    without_job,
)
from digital_factory.plant.config import dollars, plural
from digital_factory.plant.interface import JobView
from digital_factory.policies.loop import ControlLoop, RecentTick

# The most ticks `get_recent_ticks` looks back.
MAX_RECENT = 25
# Where a planner's note is cut: in the overview, since every change at a tick adds to it, and in
# a list of ticks.
OVERVIEW_NOTE = 400
TICK_NOTE = 130


# --- get_overview ---


def loop_overview(loop: ControlLoop, state: State, rows: int) -> str:
    """The overview, with what the autopilot has left and the locked jobs."""
    plan = replace(loop.plan, note=_short(loop.plan.note, OVERVIEW_NOTE))
    return overview_text(state, plan, rows, [_autopilot(loop), *_locked_lines(state, rows)])


def _short(note: str, most: int) -> str:
    return note if len(note) <= most else f"{note[:most].rstrip()}..."


def _autopilot(loop: ControlLoop) -> str:
    if loop.remaining:
        return f"Autopilot: {plural(loop.remaining, 'tick')} left to run."
    why = f" It stopped because it couldn't go on: {loop.stopped}" if loop.stopped else ""
    return f"Autopilot: not running.{why}"


def _locked_lines(state: State, rows: int) -> list[str]:
    """The jobs a person placed, machine by machine in queue order."""
    locked = [job for job in state.snapshot.jobs if job.id in state.locks]
    if not locked:
        return ["Locked jobs: none."]
    lines = [", ".join([job_row(state, job), *_room(state, job)]) for job in locked]
    narrow = "get_machine marks a machine's locked jobs."
    return [
        f"Locked jobs (a person placed them; the planner plans around them): {len(locked)}",
        *cut(lines, rows, narrow),
    ]


def _room(state: State, job: JobView) -> list[str]:
    """How many waiting jobs a locked job's lock lets go before it, when any may; nothing for
    one that is being made, or that has no lock."""
    lock = state.locks.get(job.id)
    if lock is None or job.state == "running" or not lock.ahead:
        return []
    return [f"at most {plural(lock.ahead, 'waiting job')} before it"]


def placed_jobs(state: State) -> list[JobView]:
    """The jobs a person locked or holds, machine by machine in queue order."""
    return [job for job in state.snapshot.jobs if job.state == "held" or job.id in state.locks]


def placed_text(state: State) -> str:
    """The jobs a person locked or holds, a line each: for a person to read."""
    placed = placed_jobs(state)
    if not placed:
        return "No job is locked or held."
    return "\n".join(", ".join([job_row(state, job), *_room(state, job)]) for job in placed)


# --- get_recent_ticks ---


def recent_text(loop: ControlLoop, ticks: int, rows: int) -> str:
    """What the last `ticks` ticks brought in all, then a line for each of the newest `rows` of
    them, the newest last."""
    if type(ticks) is not int or not 1 <= ticks <= MAX_RECENT:
        return f"Ask for a whole number of ticks from 1 to {MAX_RECENT}, not {ticks!r}."
    now = loop.plant.snapshot().tick
    recent = list(loop.recent)[-ticks:]
    if not recent:
        return f"No tick has been worked yet. Tick {now} is planned and is the next one."
    first, last = recent[0].tick, recent[-1].tick
    span = f"Ticks {first} to {last}" if first < last else f"Tick {last}"
    fewer = " (none before is on record)" if len(recent) < ticks else ""
    lines = [
        f"{span}{fewer}; tick {now} is planned and is the next one.",
        *([f"In all: {happened(recent)}."] if len(recent) > 1 else []),
        _money(recent),
        "Each tick, with the cash at its end, before the next orders were filled from stock, and "
        "what the planner did:",
    ]
    left_out = len(recent) - rows
    if left_out > 0:
        lines.append(f"- ... {plural(left_out, 'earlier tick')} left out: ask for fewer ticks.")
    return "\n".join(lines + [_tick_line(tick) for tick in recent[-rows:]])


def _total(ticks: Iterable[RecentTick], name: str) -> float:
    return sum(tick.totals.get(name, 0) for tick in ticks)


def happened(ticks: Sequence[RecentTick]) -> str:
    """What the ticks brought besides money. What didn't happen is left out, except shipping."""
    late = _total(ticks, "orders_shipped_late")
    parts = [
        f"{plural(_total(ticks, 'orders_shipped'), 'order')} shipped"
        f"{f' ({late} late)' if late else ''}"
    ]
    others = (
        ("orders_cancelled", "order", " cancelled"),
        ("units_lost", "unit", " lost for want of stock"),
        ("units_made", "unit", " made"),
        ("breakdowns", "breakdown", ""),
        ("repairs", "repair", ""),
    )
    parts += [
        f"{plural(count, noun)}{what}"
        for name, noun, what in others
        if (count := _total(ticks, name))
    ]
    return ", ".join(parts)


def _money(ticks: Sequence[RecentTick]) -> str:
    """The money that changed hands in the ticks."""
    costs = (
        ("penalties", "late penalties"),
        ("materials_cost", "materials"),
        ("running_cost", "running cost"),
        ("holding_cost", "holding stock"),
        ("repair_cost", "repairs"),
    )
    paid = [(_total(ticks, name), what) for name, what in costs]
    revenue = _total(ticks, "revenue")
    change = round(revenue - sum(amount for amount, _ in paid))
    spent = ", ".join(f"{_whole(amount)} {what}" for amount, what in paid if amount)
    return (
        f"Money: {_whole(revenue)} of sales, less {spent or 'nothing'}: cash "
        f"{'down' if change < 0 else 'up'} {dollars(abs(change))}."
    )


def _tick_line(tick: RecentTick) -> str:
    cash = _whole(tick.totals.get("cash", 0))
    return f"- {tick.tick}: {happened([tick])}; cash {cash}. {_short(tick.note, TICK_NOTE)}"


def _whole(amount: float) -> str:
    return dollars(round(amount))


# --- What a change did ---


def moved(before: State, after: State, name: str) -> str:
    """Where a moved job is, and that it is locked there."""
    job = after.jobs[name]
    room = "".join(f", with {words}" for words in _room(after, job))
    lines = [
        _now_and_before(before, after, name),
        f"It is locked on {job.machine}{room}: it stays there until it is made, or until "
        "drop_lock gives it back to the planner.",
    ]
    if job.state == "held":
        lines.append(f"It is held too: {job.machine} skips it until release_job.")
    return "\n".join(lines + _made_room(before, after, name))


def held(before: State, after: State, name: str) -> str:
    """Where a held job is, and what waits for its release."""
    job = after.jobs[name]
    lines = [_now_and_before(before, after, name), *_waits(after, job)]
    if name in after.locks:
        lines.append("Its lock stays for when it is released.")
    return "\n".join(lines)


def released(before: State, after: State, name: str) -> str:
    """Where a released job is, and whether it is still locked."""
    lines = [_now_and_before(before, after, name)]
    if name in after.locks:
        lines.append(
            f"It is still locked on {after.jobs[name].machine}, until it is made or its lock is "
            "dropped."
        )
    return "\n".join(lines + _made_room(before, after, name))


def dropped(before: State, after: State, name: str) -> str:
    """Where a job is that isn't locked any more."""
    text = _now_and_before(before, after, name)
    if after.jobs[name].state == "held":
        text += f"\nIt stays held: {after.jobs[name].machine} skips it until release_job."
    return text


def covered(before: State, after: State, name: str) -> str:
    """What the planner stocks of a family at its new cover, and the jobs it has queued."""
    family = after.config.family(name)
    lines = [
        f"{stocked(after, family)} At the cover before, it stocked {skus_stocked(before, family)}.",
        f"The planner has planned with it: {_jobs_for(after, name)} for {name} in the queues now, "
        f"{_jobs_for(before, name)} before.",
    ]
    if after.cover(name) < before.cover(name):
        lines[-1] += " It cancels none of the jobs it has queued."
    if missing := without_job(after, short_skus(after, family)):
        lines.append(
            f"{plural(missing, 'SKU')} below cover got no job: too little cash is left after the "
            "locked jobs' materials."
        )
    return "\n".join(lines)


def _jobs_for(state: State, family: str) -> str:
    """The jobs of a family in the queues, counted."""
    units = [job.qty for job in state.snapshot.jobs if job.family == family]
    return f"{plural(len(units), 'job')} ({plural(sum(units), 'unit')})"


def _now_and_before(before: State, after: State, name: str) -> str:
    """A job's line without money: what it is, its place and its expected finish, now and before."""
    was, now = before.jobs[name], after.jobs[name]
    text = (
        f"{name} {', '.join([after.place(now), *job_facts(after, now), *_finish(now)])}. "
        f"Before: {', '.join([before.place(was), *_finish(was)])}."
    )
    if after.machine(now.machine).broken:
        text += f" {now.machine} is BROKEN: it makes nothing until it is repaired"
        text += ", and the finish counts it as repaired now." if _finish(now) else "."
    return text


def _finish(job: JobView) -> list[str]:
    return [] if job.expected_finish is None else [f"finish {job.expected_finish}"]


def _waits(state: State, job: JobView) -> list[str]:
    """What a held job keeps waiting: its orders, and when the first is cancelled, or the stock
    of its SKU."""
    family = state.config.family(job.family)
    if family.kind == "stock":
        return [
            f"Until release_job the planner counts its {plural(job.qty, 'unit')} as coming, and "
            f"queues that much less of {job.sku}."
        ]
    if not job.orders:  # they were all cancelled
        return []
    one, after = len(job.orders) == 1, family.cancel_after
    text = f"Until release_job its {'order' if one else f'{len(job.orders)} orders'} can't ship"
    if after is not None and job.due_at is not None:
        text += (
            f"; {'it' if one else 'the first'} is cancelled if still open at the end of tick "
            f"{job.due_at + after}"
        )
    return [f"{text}."]


def _made_room(before: State, after: State, name: str) -> list[str]:
    """The other locked jobs that a change let more jobs go before: they had no room to spare."""
    back = [
        f"{job.id} to pos {after.positions[job.id]}"
        for job in after.queues[after.jobs[name].machine]
        if job.id != name
        and job.id in after.locks
        and job.id in before.locks
        and after.locks[job.id].ahead > before.locks[job.id].ahead
    ]
    if not back:
        return []
    return [
        f"To make room, {plural(len(back), 'other locked job')} there moved back: "
        f"{', '.join(back)}."
    ]
