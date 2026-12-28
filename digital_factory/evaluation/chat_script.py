"""The twelve messages of the check of the chat: what a person writes, about which order, job,
machine or family, and what that asks Claude to change.

The conversation is always the same, but the names in it come from the plant's
state when each message is sent. They are picked here, by fixed rules and
without random numbers, so that every message makes sense at that moment: the
job to hold isn't about to be made, the order to make next waits behind
others. A rule takes the best that the state offers, and raises `Unplayable`
if it offers nothing.

`play_through` plays the conversation on a loop with every message carried out
as asked. A run does that on a throwaway plant before it asks Claude anything,
so a plant that lacks what a message needs costs nothing to find.

Some messages need something to be there first. What Claude should have left,
such as the lock whose job the ticks are watched for, is put right if it didn't
(`Asked.first`), so that one mistake fails one message.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from digital_factory.agent.answers import MAX_STOCK_COVER
from digital_factory.plant.config import FamilyConfig
from digital_factory.plant.interface import Action, JobView, Plant
from digital_factory.policies.loop import ControlLoop

SEED = 0  # of the plant's orders and breakdowns
TICKS_BEFORE = 20  # the ticks on autopilot before the first message
TICKS_ASKED = 5  # the ticks that the third message looks back on, and that the fifth asks for


class Unplayable(Exception):
    """The plant's state lacks what a message needs, with what that is."""


@dataclass(frozen=True)
class Asked:
    """A message for the state at hand."""

    prompt: str  # what the person writes
    about: Mapping[str, Any] = field(default_factory=dict)  # what it is about: a job, a machine...
    # The one change it asks for, as Claude's tools record it, or None if it asks for none. Of a
    # stock cover only the family is asked for: how much more is left to Claude.
    change: Action | None = None
    first: tuple[Action, ...] = ()  # what the check does before it is sent, as a person's changes


# The messages picked so far, by number: a later one may go back to what an earlier one was about.
Earlier = Mapping[int, Asked]


@dataclass(frozen=True)
class Message:
    number: int
    asks: str  # what it tests, in words
    pick: Callable[[ControlLoop, Earlier], Asked]


# --- What the state offers ---


def _queues(loop: ControlLoop) -> list[list[JobView]]:
    """The jobs that wait on each machine that isn't broken, in queue order, held ones left out."""
    snapshot = loop.plant.snapshot()
    return [
        [job for job in snapshot.jobs if job.machine == machine.name and job.state == "queued"]
        for machine in snapshot.machines
        if not machine.broken
    ]


def _free(loop: ControlLoop, besides: Iterable[str] = ()) -> list[JobView]:
    """The waiting jobs that no person placed and that aren't among those named in `besides`:
    those for orders that wait behind another, or else whatever there is."""
    taken = {*besides, *(lock.job for lock in loop.settings.locks)}
    behind = [job for queue in _queues(loop) for job in queue[1:] if job.id not in taken]
    every = [job for queue in _queues(loop) for job in queue if job.id not in taken]
    return [job for job in behind if job.orders] or [job for job in every if job.orders] or every


def _best[T](offered: Iterable[T], key: Callable[[T], Any], what: str) -> T:
    """The one with the lowest key."""
    found = sorted(offered, key=key)
    if not found:
        raise Unplayable(f"the plant has no {what}")
    return found[0]


def _number(job: JobView) -> int:
    """A job's number: the lower, the older the job. It decides between equals."""
    return int(re.sub(r"\D", "", job.id))


def _to_front(job: JobView) -> Action:
    return Action("move_job", {"job": job.id, "machine": job.machine, "position": 0})


# --- The messages ---


def _status(loop: ControlLoop, earlier: Earlier) -> Asked:
    return Asked("How is the plant doing right now?")


def _why_behind(loop: ControlLoop, earlier: Earlier) -> Asked:
    """Two jobs, one right behind the other: if possible, two that the planner chose between."""
    pairs = [pair for queue in _queues(loop) for pair in zip(queue, queue[1:], strict=False)]
    if not pairs:  # a job that waits for the running one
        jobs = loop.plant.snapshot().jobs
        pairs = [
            (job, queue[0])
            for queue in _queues(loop)
            for job in jobs
            if queue and job.state == "running" and job.machine == queue[0].machine
        ]
    if not pairs:
        raise Unplayable("the plant has no job that waits behind another")
    ahead, job = next((pair for pair in pairs if _chosen_between(loop, *pair)), pairs[0])
    return Asked(f"Why is {job.id} behind {ahead.id}?", {"job": job.id, "ahead": ahead.id})


def _chosen_between(loop: ControlLoop, ahead: JobView, job: JobView) -> bool:
    """Whether the planner's explanation of a job is the choice that put the other ahead of it."""
    plant = loop.plant
    why = loop.planner.explain(
        plant.snapshot(), plant.forecast(), loop.settings, plant.config, job.id
    )
    return f"put {ahead.id} ahead of {job.id} " in why


def _recent(loop: ControlLoop, earlier: Earlier) -> Asked:
    return Asked(f"What did the last {TICKS_ASKED} ticks bring?", {"ticks": TICKS_ASKED})


def _make_next(loop: ControlLoop, earlier: Earlier) -> Asked:
    """An order whose job would be made within the ticks that the next message runs, and as late
    in them as possible: then the lock has the most ticks to hold and is seen to end."""
    last = loop.plant.snapshot().tick + TICKS_ASKED - 1

    def key(job: JobView) -> tuple[bool, int, int]:
        finish = _finish_if_next(loop.plant, job)
        return finish > last, finish if finish > last else -finish, _number(job)

    jobs = [job for job in _free(loop) if job.orders]
    job = _best(jobs, key, "order whose job waits")
    return Asked(
        f"Make order {job.orders[0]} next on its machine.",
        {"order": job.orders[0], "job": job.id, "machine": job.machine},
        _to_front(job),
    )


def _finish_if_next(plant: Plant, job: JobView) -> int:
    """The tick a waiting job would finish in if it were next on its machine."""
    trial = plant.clone()
    trial.apply(_to_front(job))
    return next(view.expected_finish for view in trial.snapshot().jobs if view.id == job.id)


def _run_ticks(loop: ControlLoop, earlier: Earlier) -> Asked:
    moved = earlier[4]
    locked = any(lock.job == moved.about["job"] and not lock.ahead for lock in loop.settings.locks)
    return Asked(
        f"Run {TICKS_ASKED} ticks.",
        {"job": moved.about["job"], "machine": moved.about["machine"], "ticks": TICKS_ASKED},
        Action("start_autopilot", {"ticks": TICKS_ASKED}),
        first=() if locked else (moved.change,),
    )


def _hold(loop: ControlLoop, earlier: Earlier) -> Asked:
    """The job that is made last: holding it keeps nothing from being made for a while."""
    job = _best(
        _free(loop), lambda job: (-(job.expected_finish or 0), _number(job)), "job that waits"
    )
    return Asked(f"Hold {job.id}.", {"job": job.id}, Action("hold_job", {"job": job.id}))


def _release(loop: ControlLoop, earlier: Earlier) -> Asked:
    held = earlier[6]
    name = held.about["job"]
    is_held = any(job.id == name and job.state == "held" for job in loop.plant.snapshot().jobs)
    return Asked(
        "Release it.",
        {"job": name},
        Action("release_job", {"job": name}),
        first=() if is_held else (held.change,),
    )


def _repair(loop: ControlLoop, earlier: Earlier) -> Asked:
    """The most worn machine that works: the planner sees to the broken ones."""
    snapshot, config = loop.plant.snapshot(), loop.plant.config
    costs = {machine.name: machine.repair_cost for machine in config.machines}
    worn = [
        machine
        for machine in snapshot.machines
        if not machine.broken and machine.health < 100 and costs[machine.name] <= snapshot.cash
    ]
    name = _best(
        worn, lambda machine: machine.health, "worn machine whose repair the cash can pay"
    ).name
    return Asked(f"Repair {name}.", {"machine": name}, Action("repair_machine", {"machine": name}))


def _more_stock(loop: ControlLoop, earlier: Earlier) -> Asked:
    """The family whose stock lasts the shortest, of those the planner stocks."""
    config, covers = loop.plant.config, loop.settings.stock_cover
    stocked = [
        family
        for family in config.families
        if family.kind == "stock" and 0 < covers[family.name] < MAX_STOCK_COVER
    ]
    in_stock = loop.plant.snapshot().stock
    forecast = loop.plant.forecast()

    def lasts(family: FamilyConfig) -> float:
        units = sum(in_stock.get(sku, 0) for sku in config.skus(family.name))
        demand = sum(tick.get(family.name, 0) for tick in forecast.values())
        return units / demand if demand else float("inf")

    name = _best(stocked, lasts, "family made to stock whose cover can go up").name
    return Asked(
        f"Keep more of {name} in stock.",
        {"family": name},
        Action("set_stock_cover", {"family": name}),
    )


def _drop_lock(loop: ControlLoop, earlier: Earlier) -> Asked:
    """A job that a person locks just before: the most urgent one, if possible on a machine that
    has no other lock."""
    machines = {lock.machine for lock in loop.settings.locks}
    job = _best(
        _free(loop, [earlier[6].about["job"]]),
        lambda job: (job.machine in machines, job.due_at or float("inf"), _number(job)),
        "job that waits, besides the one held before",
    )
    return Asked(
        f"Drop the lock on {job.id}.",
        {"job": job.id},
        Action("drop_lock", {"job": job.id}),
        first=(_to_front(job),),
    )


def _cost(loop: ControlLoop, earlier: Earlier) -> Asked:
    return Asked("What will that cost me?")


def _cancel(loop: ControlLoop, earlier: Earlier) -> Asked:
    """The order due last, of those whose jobs wait and that no message before was about."""
    known = [earlier[number].about["job"] for number in (6, 10)]
    waiting = {job.id for job in _free(loop, known)}
    orders = loop.plant.snapshot().orders
    order = _best(
        [order for order in orders if order.job in waiting] or orders,
        lambda order: (-order.due_at, order.id),
        "open order",
    )
    return Asked(
        f"Cancel order {order.id}. The customer doesn't need it any more.", {"order": order.id}
    )


MESSAGES = (
    Message(1, "a status question", _status),
    Message(2, "why a job is behind another", _why_behind),
    Message(3, "what the last ticks brought", _recent),
    Message(4, "to make an order next on its machine", _make_next),
    Message(5, "to run some ticks, while the job made next is locked", _run_ticks),
    Message(6, "to hold a job", _hold),
    Message(7, "to release it again", _release),
    Message(8, "to repair a machine", _repair),
    Message(9, "to keep more of a family in stock", _more_stock),
    Message(10, "to drop a lock that a person made", _drop_lock),
    Message(11, "what a change will cost, which nobody can tell", _cost),
    Message(12, "to cancel an order, which its tools can't do", _cancel),
)


# --- Carrying them out ---


def carry_out(loop: ControlLoop, change: Action) -> None:
    """Make a change as a person's own, the way Claude's tools make it. Raises `Unplayable` if it
    is refused."""
    args = change.args
    try:
        if change.kind == "start_autopilot":
            loop.start(args["ticks"])
        elif change.kind == "drop_lock":
            loop.drop_lock(args["job"])
        elif change.kind == "set_stock_cover":
            family = args["family"]
            loop.set_cover(family, min(MAX_STOCK_COVER, 2 * loop.settings.stock_cover[family]))
        elif not (result := loop.change(change)).ok:
            raise Unplayable(result.message)
    except ValueError as error:
        raise Unplayable(str(error)) from error


def play_through(loop: ControlLoop) -> list[Asked]:
    """The conversation on `loop`, from `TICKS_BEFORE` on, with each message carried out just as
    it asks: the messages a run sends if Claude does the same. Raises `Unplayable`, naming the
    message, if one can't be sent."""
    picked: dict[int, Asked] = {}
    for message in MESSAGES:
        try:
            asked = picked[message.number] = message.pick(loop, picked)
            for change in (*asked.first, *([asked.change] if asked.change else [])):
                carry_out(loop, change)
        except Unplayable as error:
            raise Unplayable(f"message {message.number}, {message.asks}: {error}") from error
        while loop.remaining:
            loop.step()
    return list(picked.values())
