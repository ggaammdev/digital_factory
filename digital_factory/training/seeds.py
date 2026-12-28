"""The seeds a training uses: those of the orders it practises on, and those its policies are tried
on when the best is chosen.

They are kept apart from each other and from the seeds the planners are measured on. This module
imports nothing, so whoever only asks for the seeds, as the evaluation report does, doesn't load
PyTorch.
"""

FIRST_CHOOSING_SEED = 50_000
FIRST_ORDER_SETS = 1_000_000  # of the start with seed 0; those of seed 1 start at twice this


def choosing_seeds(count: int) -> range:
    """The seeds the best policy is chosen on."""
    return range(FIRST_CHOOSING_SEED, FIRST_CHOOSING_SEED + count)


def order_seeds(start: int, count: int) -> range:
    """The seeds of the `count` order sets that the start with the seed `start` practises on."""
    first = FIRST_ORDER_SETS * (start + 1)
    return range(first, first + count)
