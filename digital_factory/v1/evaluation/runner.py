"""Running a benchmark rule on a plant: the rule decides, the plant acts and ticks."""

from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.plant.interface import Plant, Snapshot
from digital_factory.v1.policies.base import Policy, rule_tick


def run_policy(
    plant: Plant, policy: Policy, ticks: int, decisions: DecisionLog | None = None
) -> Snapshot:
    """Let `policy` run `plant` for `ticks` ticks, recording each decision in `decisions`.

    Each tick is a `policies.base.rule_tick` in closed-loop control. Returns
    the plant's state after the last tick. Raises ValueError before the first
    tick if the plant can't run that long (`Plant.check_run`).
    """
    plant.check_run(ticks)
    for _ in range(ticks):
        rule_tick(plant, policy, decisions)
    return plant.snapshot()
