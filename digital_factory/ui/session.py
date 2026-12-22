"""How a user interface starts a session: which plant it runs, and the agent that runs it."""

import os

from digital_factory.agent.control import FactoryAgent
from digital_factory.decision_log import DecisionLog
from digital_factory.plant.config import DEFAULT_CONFIG_PATH, PlantConfig
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.planners import DEFAULT_PLANNER, PLANNERS

# The plant's history and the decision log, in the working directory.
DB_PATH = "factory.db"

# The environment variable that names the plant's config file.
CONFIG_VARIABLE = "DIGITAL_FACTORY_CONFIG"


def config_path() -> str:
    """The plant's config file when the user names none: the one in DIGITAL_FACTORY_CONFIG, or
    configs/small.toml."""
    return os.environ.get(CONFIG_VARIABLE) or str(DEFAULT_CONFIG_PATH)


def new_agent(
    config: PlantConfig, planner: str = DEFAULT_PLANNER, seed: int | None = None
) -> FactoryAgent:
    """An agent on a new emulated plant at tick 0, reviewing the schedule of the planner of this
    name. Without a `seed` the plant draws one.

    The plant's history and the decision log go to DB_PATH. A file there of
    another schema version is renamed first, never deleted (`plant/history.py`).
    """
    plant = EmulatedPlant(config, seed, History(DB_PATH))
    settings = PlannerSettings.default(config)
    return FactoryAgent(plant, PLANNERS[planner], settings, DecisionLog(DB_PATH))
