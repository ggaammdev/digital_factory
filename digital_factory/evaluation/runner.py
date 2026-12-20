"""Running a benchmark rule on a plant: the rule decides, the plant acts and ticks."""

from digital_factory.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.plant.interface import Plant, Snapshot
from digital_factory.policies.base import Decision, Policy


def rule_tick(plant: Plant, policy: Policy, decisions: DecisionLog | None = None) -> Decision:
    """One tick of `policy` running `plant`, in closed-loop control.

    Takes a snapshot and the forecast, asks the rule for its decision, applies
    its actions in order, records the decision in `decisions` if given
    (`who` = "rule:<name>", mode closed-loop, no prompt, each action with the
    plant's answer), then ticks the plant. Returns the rule's decision.
    """
    snapshot = plant.snapshot()
    forecast = plant.forecast()
    decision = policy.decide(snapshot, forecast, plant.config)
    actions = [
        action_entry(action, plant.apply(action), plant.applies_actions)
        for action in decision.actions
    ]
    if decisions is not None:
        record = DecisionRecord(
            who=f"rule:{policy.name}",
            mode="closed-loop",
            snapshot=snapshot,
            note=decision.note,
            forecast=forecast,
            actions=actions,
        )
        decisions.record(record)
    plant.tick()
    return decision


def run_policy(
    plant: Plant, policy: Policy, ticks: int, decisions: DecisionLog | None = None
) -> Snapshot:
    """Let `policy` run `plant` for `ticks` ticks, recording each decision in `decisions`.

    Returns the plant's state after the last tick. Raises ValueError before
    the first tick if the plant can't run that long (`Plant.check_run`).
    """
    plant.check_run(ticks)
    for _ in range(ticks):
        rule_tick(plant, policy, decisions)
    return plant.snapshot()
