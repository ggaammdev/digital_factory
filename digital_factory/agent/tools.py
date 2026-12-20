from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict

from digital_factory.decision_log import action_entry
from digital_factory.plant.config import PlantConfig, dollars, plain_number, plural
from digital_factory.plant.interface import Action, MarketPoint, Plant, Snapshot


@dataclass
class TurnActivity:
    """What the agent saw and did in one turn, for the decision log.

    `snapshot` is the plant's state when the turn began, `reads` the read
    tools called, in order, `forecast` the forecast last returned (None if
    none was asked for), and `actions` each write action with what became of
    it, as `decision_log.action_entry` gives it.
    """

    snapshot: Snapshot
    reads: list[str] = field(default_factory=list)
    forecast: dict[str, Any] | None = None
    actions: list[dict[str, Any]] = field(default_factory=list)


class PlantTools:
    """
    The 8 tools of the Digital Factory agent: its only access to
    the plant, through the `Plant` interface.

    get_status, get_financials and get_market_forecast are the state feed.
    start_job, cancel_job, repair_machine and change_shift are the write-back
    path: the control signals the agent sends. log_issue records a request
    the agent can't carry out.

    `descriptions` holds the description Claude reads for each tool, written
    for the model in plain language with the plant's own numbers (see
    `tool_descriptions`); each method's docstring describes its arguments to
    Claude. Each write tool sends the plant an `Action` and returns the
    plant's message about it.

    `turn` collects what the current turn read and did, for the decision log;
    `begin_turn` starts a new one.
    """

    def __init__(self, plant: Plant) -> None:
        self.plant = plant
        self.descriptions = tool_descriptions(plant.config)
        self.begin_turn()

    def begin_turn(self) -> None:
        """Start collecting a new turn, from the plant's state now."""
        self.turn = TurnActivity(self.plant.snapshot())

    def _act(self, kind: str, **args: Any) -> str:
        action = Action(kind, args)
        result = self.plant.apply(action)
        self.turn.actions.append(action_entry(action, result, self.plant.applies_actions))
        return result.message

    def start_job(self, order_id: str, qty: int) -> str:
        """
        Starts a production job.

        Args:
            order_id: Unique identifier for the order.
            qty: Quantity to produce.
        """
        return self._act("start_job", order_id=order_id, qty=qty)

    def cancel_job(self, order_id: str) -> str:
        """
        Stops a running job.

        Args:
            order_id: The ID of the job to cancel.
        """
        return self._act("cancel_job", order_id=order_id)

    def repair_machine(self) -> str:
        """Repairs the machine."""
        return self._act("repair_machine")

    def change_shift(self) -> str:
        """Toggles between the DAY and NIGHT crews."""
        new_shift = "NIGHT" if self.plant.snapshot().shift == "DAY" else "DAY"
        return self._act("change_shift", shift=new_shift)

    def get_status(self) -> str:
        """The plant's one-line status."""
        self.turn.reads.append("get_status")
        return self.plant.status_text()

    def get_financials(self) -> Dict[str, float]:
        """The cash balance and the plant's cost structure."""
        self.turn.reads.append("get_financials")
        return self.plant.financials()

    def get_market_forecast(self) -> Dict[str, Dict[str, Any]]:
        """The market forecast, keyed by tick number."""
        forecast = {
            str(tick): _forecast_entry(points) for tick, points in self.plant.forecast().items()
        }
        self.turn.reads.append("get_market_forecast")
        self.turn.forecast = forecast
        return forecast

    def log_issue(self, category: str, description: str) -> str:
        """
        Records a request the agent can't carry out.

        Args:
            category: The category of the issue (e.g., "ACCESS_DENIED").
            description: Details about the issue.
        """
        return self.plant.log_issue(category, description)


def tool_descriptions(config: PlantConfig) -> dict[str, str]:
    """The description Claude reads for each tool, by name, with the plant's own numbers.

    The line breaks are part of what Claude reads.
    """
    product, machine = config.products[0], config.machines[0]
    day, night = (plain_number(machine.wear_per_unit[shift]) for shift in ("DAY", "NIGHT"))
    demand = product.demand
    return {
        "start_job": (
            "Starts a production job; its units are finished "
            f"{plural(product.job_duration, 'tick')} later and go into stock.\n"
            f"Materials cost {dollars(product.unit_cost)} per unit, paid up front. "
            f"The line holds at most {plural(machine.capacity, 'unit')} in\n"
            "production at once, across all jobs. "
            f"Each unit wears the machine by {plural(day, 'health point')}\n"
            f"on the DAY shift, {night} on NIGHT."
        ),
        "cancel_job": "Stops a running job immediately. Its cost is not refunded.",
        "repair_machine": (
            f"Fixes the machine ({dollars(machine.repair_cost)} cost).\n"
            "Resets machine_health to 100."
        ),
        "change_shift": (
            "Toggles between the DAY and NIGHT crews.\nOn the night shift each unit started "
            f"wears the machine by {plural(night, 'health point')} instead of {day}."
        ),
        "get_status": (
            "Returns a snapshot: tick, shift, cash, unsold stock, units in production against the"
            "\nline's capacity, machine health, active jobs, and the last tick's sales and costs."
        ),
        "get_financials": (
            "Returns the cash balance and the cost structure: unit cost, typical price, running "
            "cost\nper tick, storage cost per unsold unit, repair cost and line capacity."
        ),
        "get_market_forecast": (
            "Returns the forecast demand (units buyers will take) and unit price for each of the"
            f"\nnext {plural(config.forecast_horizon, 'tick')}, keyed by tick number. Example: "
            f'{{"1": {{"demand": {demand.base}, "price": {demand.base_price}}}, ...}}'
        ),
        "log_issue": "Use for requests you cannot fulfill or to report issues.",
    }


def _forecast_entry(points: Mapping[str, MarketPoint]) -> Dict[str, Any]:
    """One tick of the forecast, as the forecast tool shows it: one product, unnested."""
    (point,) = points.values()
    return {"demand": point.demand, "price": point.price}
