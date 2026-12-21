"""Running a planner on a plant: the planner plans, the plant acts and ticks."""

from digital_factory.decision_log import DecisionLog
from digital_factory.plant.interface import Plant, Snapshot
from digital_factory.policies.base import Planner, PlannerSettings, planner_tick


def run_planner(
    plant: Plant, planner: Planner, ticks: int, decisions: DecisionLog | None = None
) -> Snapshot:
    """Let `planner` run `plant` alone for `ticks` ticks, recording each plan in `decisions`.

    Each tick is a `policies.base.planner_tick` with the config's planner
    settings, then the plant's tick. Returns the plant's state after the last
    tick. Raises ValueError before the first tick if the plant can't run that
    long (`Plant.check_run`).
    """
    plant.check_run(ticks)
    settings = PlannerSettings.default(plant.config)
    for _ in range(ticks):
        planner_tick(plant, planner, settings, decisions)
        plant.tick()
    return plant.snapshot()
