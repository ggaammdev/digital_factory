from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict

from digital_factory.v1.decision_log import action_entry
from digital_factory.v1.plant.config import (
    MachineConfig,
    PlantConfig,
    ProductConfig,
    dollars,
    names,
    plain_number,
    plural,
)
from digital_factory.v1.plant.interface import Action, ActionResult, MarketPoint, Plant, Snapshot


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


# How the message of an action the write-back limits refuse starts.
REFUSED_BY_LIMITS = "Refused by the write-back limits: "


class WriteBackLimits:
    """A plant config's write-back limits, and what the agent's actions used of them in a tick.

    Only actions the plant accepted count, and they count in the tick the
    plant was at: a turn that fails leaves the clock where it was, so the
    next turn's actions count in the same tick. An action that would pass a
    limit is refused whole. The spend of an action is what the plant charges
    for it: a job's materials (its product's unit cost times its units) or a
    repair's cost; cancelling a job and changing shift cost nothing.
    """

    def __init__(self, config: PlantConfig) -> None:
        self.config = config
        self.tick: int | None = None  # the tick counted
        self.units = 0  # units the agent started in it
        self.spend = 0.0  # $ its actions cost in it

    def refusal(self, action: Action, tick: int) -> str | None:
        """Why the limits refuse `action` at `tick`, or None if they allow it."""
        if tick != self.tick:
            self.tick, self.units, self.spend = tick, 0, 0.0
        limits = self.config.limits
        allowed, units, spend = (
            limits.allowed_actions,
            limits.max_units_started_per_tick,
            limits.max_spend_per_tick,
        )
        if allowed is not None and action.kind not in allowed:
            return f"{REFUSED_BY_LIMITS}the allowed actions are {names(allowed)}."
        if units is not None and self.units + _units(action) > units:
            return (
                f"{REFUSED_BY_LIMITS}at most {plural(units, 'unit')} started per tick, "
                f"and {self.units} already started this tick."
            )
        cost = self._cost(action)
        if spend is not None and self.spend + cost > spend:
            return (
                f"{REFUSED_BY_LIMITS}at most {dollars(spend)} spent per tick, and "
                f"{dollars(self.spend)} already spent this tick; this would cost {dollars(cost)}."
            )
        return None

    def count(self, action: Action) -> None:
        """Count an action the plant accepted, in the tick of the last `refusal` check."""
        self.units += _units(action)
        self.spend += self._cost(action)

    def _cost(self, action: Action) -> float:
        """What the plant charges for `action`. Nothing when its product or machine can't be told
        from it: the plant refuses such an action."""
        if action.kind == "start_job":
            product = _named(self.config.products, action.args.get("product"))
            return product.unit_cost * action.args.get("qty", 0) if product else 0.0
        if action.kind == "repair_machine":
            machine = _named(self.config.machines, action.args.get("machine"))
            return machine.repair_cost if machine else 0.0
        return 0.0


def _units(action: Action) -> int:
    """The units an action starts: a job's quantity, none for other kinds."""
    return action.args.get("qty", 0) if action.kind == "start_job" else 0


def _named(items: Sequence[ProductConfig | MachineConfig], name: str | None) -> Any:
    """The product or machine called `name`, or with none given, the only one; else None."""
    if name is None:
        return items[0] if len(items) == 1 else None
    return next((item for item in items if item.name == name), None)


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
    plant's message about it. `functions` gives the methods Claude is given.

    start_job takes a product and a machine, and repair_machine a machine,
    which a plant with one product or one machine lets it leave out. A plant
    with one product and one machine is offered the tools without them, as
    they always were.

    `turn` collects what the current turn read and did, for the decision log;
    `begin_turn` starts a new one.

    A plant whose config has write-back limits gets `limits`, which the write
    tools check before an action reaches the plant (None for a plant without).
    """

    def __init__(self, plant: Plant) -> None:
        self.plant = plant
        self.descriptions = tool_descriptions(plant.config)
        self.limits = WriteBackLimits(plant.config) if plant.config.limited else None
        self.begin_turn()

    def begin_turn(self) -> None:
        """Start collecting a new turn, from the plant's state now."""
        self.turn = TurnActivity(self.plant.snapshot())

    def functions(self) -> dict[str, Callable[..., Any]]:
        """The tool functions Claude is given, by tool name, in order."""
        one_of_each = self.plant.config.one_of_each
        return {
            "start_job": self._start_job_on_the_line if one_of_each else self.start_job,
            "cancel_job": self.cancel_job,
            "repair_machine": self._repair_the_machine if one_of_each else self.repair_machine,
            "change_shift": self.change_shift,
            "get_status": self.get_status,
            "get_financials": self.get_financials,
            "get_market_forecast": self.get_market_forecast,
            "log_issue": self.log_issue,
        }

    def _act(self, kind: str, **args: Any) -> str:
        """Send the plant an action, with the arguments given (None means left out).

        On a plant with write-back limits, an action that would pass one is
        refused here and never reaches the plant.
        """
        action = Action(kind, {name: value for name, value in args.items() if value is not None})
        limits = self.limits
        refusal = limits.refusal(action, self.plant.snapshot().tick) if limits is not None else None
        result = ActionResult(False, refusal) if refusal else self.plant.apply(action)
        if limits is not None and result.ok:
            limits.count(action)
        self.turn.actions.append(action_entry(action, result, self.plant.applies_actions))
        return result.message

    def start_job(
        self, order_id: str, qty: int, product: str | None = None, machine: str | None = None
    ) -> str:
        """
        Starts a production job.

        Args:
            order_id: Unique identifier for the order.
            qty: Quantity to produce.
            product: The product to make. It may be left out when the plant makes just one.
            machine: The machine to make it on, one that makes the product. It may be left
                out when the plant has just one.
        """
        return self._act("start_job", order_id=order_id, qty=qty, product=product, machine=machine)

    def _start_job_on_the_line(self, order_id: str, qty: int) -> str:
        """
        Starts a production job.

        Args:
            order_id: Unique identifier for the order.
            qty: Quantity to produce.
        """
        return self.start_job(order_id, qty)

    def cancel_job(self, order_id: str) -> str:
        """
        Stops a running job.

        Args:
            order_id: The ID of the job to cancel.
        """
        return self._act("cancel_job", order_id=order_id)

    def repair_machine(self, machine: str | None = None) -> str:
        """
        Repairs a machine.

        Args:
            machine: The machine to repair. It may be left out when the plant has just one.
        """
        return self._act("repair_machine", machine=machine)

    def _repair_the_machine(self) -> str:
        """Repairs the machine."""
        return self.repair_machine()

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
        """The market forecast, keyed by tick number, then by product if the plant has several."""
        nested = len(self.plant.config.products) > 1
        forecast = {
            str(tick): _forecast_entry(points, nested)
            for tick, points in self.plant.forecast().items()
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

    The line breaks are part of what Claude reads. A plant whose machines can
    break down says so in the repair and status tools.
    """
    if not config.one_of_each:
        return _plant_descriptions(config)
    product, machine = config.products[0], config.machines[0]
    day, night = (plain_number(machine.wear_per_unit[shift]) for shift in ("DAY", "NIGHT"))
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
        "cancel_job": CANCEL_JOB,
        "repair_machine": (
            f"Fixes the machine ({dollars(machine.repair_cost)} cost).\n"
            "Resets machine_health to 100."
            + (
                "\nIt also ends a breakdown, so the paused jobs resume."
                if config.breakdowns
                else ""
            )
        ),
        "change_shift": (
            "Toggles between the DAY and NIGHT crews.\nOn the night shift each unit started "
            f"wears the machine by {plural(night, 'health point')} instead of {day}."
        ),
        "get_status": (
            "Returns a snapshot: tick, shift, cash, unsold stock, units in production against the"
            "\nline's capacity, machine health"
            + (" and whether the machine has broken down" if config.breakdowns else "")
            + ", active jobs, and the last tick's sales and costs."
        ),
        "get_financials": (
            "Returns the cash balance and the cost structure: unit cost, typical price, running "
            "cost\nper tick, storage cost per unsold unit, repair cost and line capacity."
        ),
        "get_market_forecast": _forecast_description(config),
        "log_issue": LOG_ISSUE,
    }


CANCEL_JOB = "Stops a running job immediately. Its cost is not refunded."
LOG_ISSUE = "Use for requests you cannot fulfill or to report issues."


def _plant_descriptions(config: PlantConfig) -> dict[str, str]:
    """The tool descriptions of a plant that names its products and machines."""
    products, machines = config.products, config.machines
    return {
        "start_job": _start_job_description(config),
        "cancel_job": CANCEL_JOB,
        "repair_machine": (
            "Fixes a machine ("
            + ", ".join(f"{m.name} {dollars(m.repair_cost)}" for m in machines)
            + ").\nResets its health to 100"
            + (" and ends a breakdown, so its paused jobs resume" if config.breakdowns else "")
            + ". Name the machine; it may be left out only when the plant has just one."
        ),
        "change_shift": (
            "Toggles between the DAY and NIGHT crews, for the whole plant.\nOn the night shift "
            "each unit started wears its machine more: "
            + ", ".join(
                f"{m.name} {plural(m.wear_per_unit['NIGHT'], 'health point')} instead of "
                f"{plain_number(m.wear_per_unit['DAY'])}"
                for m in machines
            )
            + "."
        ),
        "get_status": (
            "Returns a snapshot: tick, shift, cash, unsold stock of each product, each machine's"
            "\nunits in production against its capacity, its health"
            + (", whether it has broken down" if config.breakdowns else "")
            + " and the product it last made,\nactive jobs, and the last tick's sales of each "
            "product and costs."
        ),
        "get_financials": (
            "Returns the cash balance and the cost structure: running cost per tick; for each "
            f"product\n({names(p.name for p in products)}) its unit cost, typical price, storage "
            "cost per unsold unit and job\nduration; for each machine "
            f"({names(m.name for m in machines)}) the products it makes, its capacity,\nunits "
            "in production, repair cost and changeover time."
        ),
        "get_market_forecast": _forecast_description(config),
        "log_issue": LOG_ISSUE,
    }


def _start_job_description(config: PlantConfig) -> str:
    durations = ", ".join(f"{p.name} {plural(p.job_duration, 'tick')}" for p in config.products)
    costs = ", ".join(f"{p.name} {dollars(p.unit_cost)}" for p in config.products)
    machines = "".join(
        f"\n- {m.name} makes {names(m.products)}, holds {plural(m.capacity, 'unit')}, wears "
        f"{plain_number(m.wear_per_unit['DAY'])} per unit on DAY and "
        f"{plain_number(m.wear_per_unit['NIGHT'])} on NIGHT"
        + (f", changes over in {plural(m.changeover_ticks, 'tick')}" if m.changeover_ticks else "")
        + "."
        for m in config.machines
    )
    return (
        "Starts a production job of one product on one machine. Its units are finished after "
        f"the\nproduct's job duration ({durations}), plus the machine's changeover time if its "
        "last job\nmade another product, and go into the product's stock. Materials cost per "
        f"unit, paid up\nfront: {costs}. Each machine makes only its products and holds at most "
        "its capacity in\nproduction at once, across its jobs; each unit started wears it by "
        f"health points:{machines}\nName the product and the machine; either may be left out "
        "only when the plant has just one."
    )


def _forecast_description(config: PlantConfig) -> str:
    """The forecast tool's description: one product's points by tick, or several by product."""
    horizon = plural(config.forecast_horizon, "tick")
    if len(config.products) == 1:
        demand = config.products[0].demand
        return (
            "Returns the forecast demand (units buyers will take) and unit price for each of the"
            f"\nnext {horizon}, keyed by tick number. Example: "
            f'{{"1": {{"demand": {demand.base}, "price": {demand.base_price}}}, ...}}'
        )
    example = ", ".join(
        f'"{p.name}": {{"demand": {p.demand.base}, "price": {p.demand.base_price}}}'
        for p in config.products
    )
    return (
        "Returns the forecast demand (units buyers will take) and unit price of each product for"
        f"\neach of the next {horizon}, keyed by tick number, then by product. Example: "
        f'{{"1": {{{example}}}, ...}}'
    )


def _forecast_entry(points: Mapping[str, MarketPoint], nested: bool) -> Dict[str, Any]:
    """One tick of the forecast, as the forecast tool shows it: by product, or one product's."""
    if nested:
        return {name: {"demand": p.demand, "price": p.price} for name, p in points.items()}
    (point,) = points.values()
    return {"demand": point.demand, "price": point.price}
