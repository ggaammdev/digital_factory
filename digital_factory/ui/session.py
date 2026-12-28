"""How a user interface starts a session: which plant it runs, and the agent that runs it."""

import os
import shutil
import tempfile
import weakref
from collections.abc import Mapping

from digital_factory.agent.control import FactoryAgent
from digital_factory.decision_log import DecisionLog
from digital_factory.plant.config import DEFAULT_CONFIG_PATH, PlantConfig
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History, TickLog
from digital_factory.plant.interface import Plant
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.registry import REVIEWED_PLANNER, make_planner

# The plant's history and the decision log, in the working directory.
DB_PATH = "factory.db"

# The environment variable that names the plant's config file.
CONFIG_VARIABLE = "DIGITAL_FACTORY_CONFIG"


class SessionHistory(History):
    """A plant's history in `db_path`, and once more in a file of its own (`own_path`), which
    holds this session's rows alone.

    Metrics of a session in progress must come from `own_path`. DB_PATH is shared: each session
    starts again at tick 0 and replaces only the rows with the same key, so an order that an
    earlier session, or one in another browser tab, had at a tick where this one has fewer stays
    between this session's own. The file is temporary: it is deleted with this object.
    """

    def __init__(self, db_path: str) -> None:
        super().__init__(db_path)
        folder = tempfile.mkdtemp(prefix="digital-factory-")
        weakref.finalize(self, shutil.rmtree, folder, ignore_errors=True)
        self._own = History(os.path.join(folder, "session.db"))
        self.own_path = self._own.db_path

    def log_run_info(self, info: Mapping[str, object]) -> None:
        self._own.log_run_info(info)
        super().log_run_info(info)

    def log_tick(self, log: TickLog) -> bool:
        self._own.log_tick(log)
        return super().log_tick(log)


def config_path() -> str:
    """The plant's config file when the user names none: the one in DIGITAL_FACTORY_CONFIG, or
    configs/small.toml."""
    return os.environ.get(CONFIG_VARIABLE) or str(DEFAULT_CONFIG_PATH)


def new_agent(
    config: PlantConfig,
    planner: str = REVIEWED_PLANNER,
    seed: int | None = None,
    history: History | None = None,
) -> FactoryAgent:
    """An agent on a new emulated plant at tick 0, reviewing the schedule of the planner of this
    name. Without a `seed` the plant draws one.

    The plant's history and the decision log go to DB_PATH, or the plant's history to `history`
    if given. A file there of another schema version is renamed first, never deleted
    (`plant/history.py`).
    """
    plant = EmulatedPlant(config, seed, history or History(DB_PATH))
    settings = PlannerSettings.default(config)
    return FactoryAgent(plant, make_planner(planner, config), settings, DecisionLog(DB_PATH))


def no_tick_reason(plant: Plant) -> str | None:
    """Why the plant can't run another tick, or None if it can: an order history ends at its last
    tick.

    Ask before sending a message, which is a tick too: Claude's turn would be paid for, and then
    the plant's tick would fail.
    """
    try:
        plant.check_run(1)
    except ValueError as error:
        return str(error)
    return None
