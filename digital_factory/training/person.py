"""A scripted person who moves jobs at random, so that a policy meets locks while it is trained
and can be tried with them.

What the person asks for at a tick depends only on the plant's state, the locks
so far, a seed and the tick, so every planner can be given the same person.
"""

import random
from collections.abc import Sequence

from digital_factory.plant.config import PlantConfig
from digital_factory.plant.interface import Action, Snapshot
from digital_factory.policies.locks import Lock

CHANCE = 0.3  # that the person moves a job at a tick
POSITIONS = 3  # the job goes to position 0, 1 or 2 of its new queue


def asked_move(
    snapshot: Snapshot, config: PlantConfig, locks: Sequence[Lock], seed: int
) -> Action | None:
    """The move the person asks for at the tick of `snapshot`, or None: a random queued job that
    isn't locked yet, to a random machine of its group.

    Whoever runs the plant carries it out and locks the job there: `ControlLoop.change` does
    both, and without a loop `Plant.apply` and then `locks.add_lock`.
    """
    draw = random.Random(f"{seed}:locks:{snapshot.tick}")
    if draw.random() >= CHANCE:
        return None
    locked = {lock.job for lock in locks}
    jobs = [job for job in snapshot.jobs if job.state == "queued" and job.id not in locked]
    if not jobs:
        return None
    job = draw.choice(jobs)
    machine = draw.choice(config.machines_of(config.family(job.family).group))
    position = draw.randrange(POSITIONS)
    return Action("move_job", {"job": job.id, "machine": machine.name, "position": position})
