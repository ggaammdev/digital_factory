"""The planners by name: which there are, which can run a plant, which one does when nobody
names one, and which Claude can review.

Whoever is given a planner's name, such as a command's option, gets the planner
from `make_planner`. Claude's review is offered the
`DISPATCH_PLANNERS` only: they place a job once and never move it again, so
a job Claude moves stays there. A planner that decides the order of the
queues again every tick would undo its moves.

The RL planner needs PyTorch, which is slow to import, and a policy trained for
the plant. So it is imported and made only when it is asked for. A plant without
a policy runs on another planner unless one is named: `default_planner`, which
costs nothing to ask.
"""

from digital_factory.plant.config import PlantConfig, names
from digital_factory.policies.base import Planner
from digital_factory.policies.planners import PLANNERS
from digital_factory.policies.policy_files import has_policy
from digital_factory.policies.sequence import HandSet

# The planners that never move a job once it is queued: those Claude can review.
DISPATCH_PLANNERS = tuple(PLANNERS)

RL_PLANNER = "rl"

_PLANNERS: dict[str, Planner] = {**PLANNERS, HandSet.name: HandSet()}

# Every planner `make_planner` knows: the dispatch planners, and those that decide the order of
# the queues again every tick.
PLANNER_NAMES = (*_PLANNERS, RL_PLANNER)

# The planner that runs a plant when nobody names one, and the one that does where the plant has no
# policy for it.
DEFAULT_PLANNER = RL_PLANNER
WITHOUT_POLICY = "family_batch"

# The planner whose schedule Claude reviews, unless another dispatch planner is named: the one
# that earns the most on the large plant.
REVIEWED_PLANNER = "family_batch"


def default_planner(config: PlantConfig) -> str:
    """The name of the planner that runs the plant of `config` when nobody names one."""
    return DEFAULT_PLANNER if has_policy(config) else WITHOUT_POLICY


def runnable_planners(config: PlantConfig) -> tuple[str, ...]:
    """The names of the planners that can run the plant of `config`: all of them, the RL planner
    only if the plant has a policy."""
    return tuple(name for name in PLANNER_NAMES if name != RL_PLANNER or has_policy(config))


def make_planner(name: str, config: PlantConfig) -> Planner:
    """The planner called `name`, for the plant of `config`. Raises ValueError for a name that
    isn't in `PLANNER_NAMES`, and for the RL planner when the plant has no policy it can use."""
    if name not in PLANNER_NAMES:
        raise ValueError(f"No planner is named {name!r}: the planners are {names(PLANNER_NAMES)}.")
    if name == RL_PLANNER:
        from digital_factory.policies.rl import RLPlanner  # it imports PyTorch

        return RLPlanner.trained(config)
    return _PLANNERS[name]
