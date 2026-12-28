"""The planners by name: which there are, which to use when nobody names one, and which Claude
can review.

Whoever is given a planner's name, such as a command's option, gets the planner
from `make_planner`. Claude's review is offered the
`DISPATCH_PLANNERS` only: they place a job once and never move it again, so
a job Claude moves stays there. A planner that decides the order of the
queues again every tick would undo its moves.
"""

from digital_factory.plant.config import PlantConfig, names
from digital_factory.policies.base import Planner
from digital_factory.policies.planners import PLANNERS
from digital_factory.policies.sequence import HandSet

# The planners that never move a job once it is queued: those Claude can review, and those the
# evaluation report compares.
DISPATCH_PLANNERS = tuple(PLANNERS)

_PLANNERS: dict[str, Planner] = {**PLANNERS, HandSet.name: HandSet()}

# Every planner `make_planner` knows: the dispatch planners, and those that decide the order of
# the queues again every tick.
PLANNER_NAMES = tuple(_PLANNERS)

# The planner that runs a plant when nobody names one.
DEFAULT_PLANNER = "family_batch"

# The planner whose schedule Claude reviews, unless another dispatch planner is named: the one
# that earns the most on the large plant.
REVIEWED_PLANNER = "family_batch"


def make_planner(name: str, config: PlantConfig) -> Planner:
    """The planner called `name`, for the plant of `config`. Raises ValueError for a name that
    isn't in `PLANNER_NAMES`."""
    if name not in PLANNER_NAMES:
        raise ValueError(f"No planner is named {name!r}: the planners are {names(PLANNER_NAMES)}.")
    return _PLANNERS[name]
