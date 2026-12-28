"""Locks: the jobs a person has placed, which the planners schedule the rest around.

A `Lock` says that a job stays on its machine and how many waiting jobs may
still be made before it (`ahead`). Locks are part of the planner's settings
(`PlannerSettings.locks`), so a plant knows nothing of them. They are kept by
whoever drives the plant, with the functions here, all of them pure:

- `add_lock` when a person moved a job. It is locked at the place it got. An
  older locked job behind it on that machine moves back with the queue when it
  has no room for one more before it. Moving a locked job again replaces its
  lock.
- `refresh` after a tick. `ahead` goes down by the jobs that started before the
  locked one, and a lock ends once its job is finished or gone. Call it too when
  a person held or released a job. A lock outlasts a hold.
- `drop` when a person gives a job back to the planner.

A held job isn't made, so it doesn't count as made before another one. When it
is released it is in the way again: a locked job behind it moves back as far as
the queue needs, the only time that `ahead` goes up without a newer lock.

`add_lock` and `refresh` leave the locks of a machine's queued jobs in line with
its queue: `ahead` is at least the number of jobs that stand before the locked
one, and it rises from each locked job to the next. So no two of them ask for
the same place, and each can have its own, in the order of the queue.

`reserved_cash` is the cash the locked jobs will take when they start.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from digital_factory.plant.config import PlantConfig
from digital_factory.plant.interface import Snapshot


@dataclass(frozen=True)
class Lock:
    """A job a person placed: it is made on `machine`, after at most `ahead` of the jobs that
    wait there. Once the job is running, `ahead` means nothing more."""

    job: str
    machine: str
    ahead: int


def add_lock(locks: Sequence[Lock], snapshot: Snapshot, job: str) -> tuple[Lock, ...]:
    """The locks with `job` locked where it waits in `snapshot`, which is taken after the plant
    moved it there: so a position past the end counts as the place it really got. Raises
    ValueError when the job isn't waiting: the plant moves no other."""
    machine = next((j.machine for j in snapshot.jobs if j.id == job and j.state != "running"), None)
    if machine is None:
        raise ValueError(f"Job {job} isn't waiting on a machine, so it can't be locked.")
    lock = Lock(job, machine, _made_before(snapshot)[job])
    return _in_line((*drop(locks, job), lock), snapshot)


def refresh(locks: Sequence[Lock], before: Snapshot, after: Snapshot) -> tuple[Lock, ...]:
    """The locks after a tick, or after a person held or released a job.

    `before` is the plant's state just before it, with the planner's jobs in
    the queues, and `after` just after it.
    """
    present = {job.id for job in after.jobs}
    waiting = {job.id for job in after.jobs if job.state != "running"}
    left: Counter[str] = Counter()  # machine -> its jobs no longer waiting, in queue order so far
    left_before: dict[str, int] = {}  # job -> those of them that stood before it
    for job in before.jobs:
        if job.state != "running":
            left_before[job.id] = left[job.machine]
            left[job.machine] += job.id not in waiting
    kept = [
        replace(lock, ahead=max(0, lock.ahead - left_before.get(lock.job, 0)))
        for lock in locks
        if lock.job in present
    ]
    return _in_line(kept, after)


def drop(locks: Sequence[Lock], job: str) -> tuple[Lock, ...]:
    """The locks without that of `job`, if it has one."""
    return tuple(lock for lock in locks if lock.job != job)


def reserved_cash(locks: Sequence[Lock], snapshot: Snapshot, config: PlantConfig) -> float:
    """The materials of the locked jobs that haven't started, held ones included, in $: a job
    pays `qty × unit_cost` when it starts."""
    locked = {lock.job for lock in locks}
    return sum(
        round(job.qty * config.family(job.family).unit_cost, 2)
        for job in snapshot.jobs
        if job.id in locked and job.state != "running"
    )


def _made_before(snapshot: Snapshot) -> dict[str, int]:
    """For each waiting job, how many waiting jobs stand before it in its machine's queue, held
    ones left out."""
    made: Counter[str] = Counter()  # machine -> its queued jobs so far
    before = {}
    for job in snapshot.jobs:
        if job.state != "running":
            before[job.id] = made[job.machine]
            made[job.machine] += job.state == "queued"
    return before


def _in_line(locks: Sequence[Lock], snapshot: Snapshot) -> tuple[Lock, ...]:
    """The locks of the queued jobs in line with the queues (see the module's docstring): one
    pass from the end of each queue. The locks of held and running jobs stay as they are."""
    before = _made_before(snapshot)
    ahead = {lock.job: lock.ahead for lock in locks}
    following: dict[str, int] = {}  # machine -> the `ahead` of the next locked job behind
    for job in reversed(snapshot.jobs):
        if job.id in ahead and job.state == "queued":
            most = ahead[job.id]
            if job.machine in following:
                most = min(most, following[job.machine] - 1)
            ahead[job.id] = following[job.machine] = max(most, before[job.id])
    return tuple(replace(lock, ahead=ahead[lock.job]) for lock in locks)
