import copy
import logging
import os
import random
from datetime import datetime
from typing import Any, Dict, List

from digital_factory.v1.plant.config import (
    DEFAULT_CONFIG_PATH,
    MachineConfig,
    PlantConfig,
    ProductConfig,
    dollars,
    load,
    plain_number,
    plural,
)
from digital_factory.v1.plant.demand import DemandSource, demand_source
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import (
    ACTION_KINDS,
    Action,
    ActionResult,
    JobView,
    MachineView,
    MarketPoint,
    Snapshot,
)
from digital_factory.v1.plant.rules_text import rules_text


class _Refused(Exception):
    """An action the plant refuses: the message says why."""


def _choose(kind: str, name: str | None, names: list[str]) -> str:
    """The `kind` called `name` among `names`, or with no name given, the only one.

    Raises _Refused, listing the names, when no name is given and there are
    several, or when `name` isn't one of them.
    """
    if name is None and len(names) == 1:
        return names[0]
    if name is None:
        raise _Refused(f"Name the {kind}: one of {', '.join(names)}.")
    if name not in names:
        raise _Refused(f"Unknown {kind} {name!r}: the {kind}s are {', '.join(names)}.")
    return name


def _made_on(product: str, machines: list[str]) -> str:
    """Where a product is made, in words: 'A is made on M1, M2', or 'no machine makes A'."""
    return (
        f"{product} is made on {', '.join(machines)}" if machines else f"no machine makes {product}"
    )


class EmulatedPlant:
    """
    The emulated plant: machines making products, their stock and the cash.

    This simulation stands in for a physical factory, so that the agent's
    control loop has a plant to observe and act on. It is not yet a digital
    twin: no real plant feeds it data or receives its decisions.

    Every tick (about an hour) the running jobs move on and finished units go
    into their product's stock. Each product's stock sells only as far as that
    hour's demand for it goes, at that hour's price; what doesn't sell waits
    in stock and costs storage. Then the factory pays its running costs
    (wages, power, rent), whether or not its machines are busy. Given a
    `History`, it logs its state and jobs there; given none, it writes nothing.

    Its numbers come from its config (`configs/simple.toml` by default): any
    number of machines and products. Each machine has its own capacity,
    health, wear, repair cost and products; each product its own cost, job
    duration, storage cost and demand. The shift is plant-wide. A job runs on
    one machine and makes one product; when a machine starts a job for
    another product than the last one it started, the job takes the machine's
    changeover time longer.

    A machine whose config allows breakdowns may break down at the start of a
    tick, the likelier the lower its health below its threshold. A broken
    machine's jobs are paused and it starts no job until a repair, which also
    restores its health. A machine worn to 0 health is not broken: it starts
    no job until a repair, but its jobs carry on.

    An action that would break one of the plant's hard constraints (cash, a
    machine's capacity, its health, the products it makes) is refused, with a
    message saying why. A plant with one product may be sent actions that
    name none, and one with one machine actions that name no machine; with
    several, an action that leaves one out is refused, with the valid names.

    Its demand comes from the source its config names (`plant/demand.py`):
    each product's daily cycle and noise, or a file replayed tick by tick,
    which ends at its last row (`check_run` says whether a run fits).

    Its seed fixes everything random about it: the same seed gives the same
    demand, prices and breakdowns, however often anyone asks for a forecast.
    Given no seed, it takes one from `os.urandom` and keeps it in `seed`.

    A plant with one product and one machine (`PlantConfig.one_of_each`), such
    as the simple plant, speaks of "the line" and "the machine" and names
    neither; `product`, `machine`, `inventory` and `machine_health` are
    shorthands for its only product and machine.
    """

    applies_actions = True

    def __init__(
        self,
        config: PlantConfig | None = None,
        seed: int | None = None,
        history: History | None = None,
    ):
        self.config = config or load(DEFAULT_CONFIG_PATH)
        self.seed = seed if seed is not None else int.from_bytes(os.urandom(4), "big")
        self.products: Dict[str, ProductConfig] = {p.name: p for p in self.config.products}
        self.machines: Dict[str, MachineConfig] = {m.name: m for m in self.config.machines}
        self.demand: DemandSource = demand_source(self.config, self.seed)

        # --- Core State Variables ---
        self.stock = {name: 0 for name in self.products}  # finished units not yet sold
        self.cash_balance = self.config.starting_cash
        self.health = {name: 100.0 for name in self.machines}  # % (0-100), by machine
        # Whether each machine has broken down: its jobs wait for a repair.
        self.broken = {name: False for name in self.machines}
        # The product of the last job started on each machine, if any.
        self.last_made: Dict[str, str | None] = {name: None for name in self.machines}

        # --- Time & Workforce ---
        self.factory_clock = 0  # Ticks (1 tick = 1 hour approx)
        self.current_shift = "DAY"  # DAY or NIGHT, for the whole plant

        # --- Job Queue ---
        # Jobs currently running: id, product, machine, qty, start_tick, duration
        # (ticks left) and cost.
        self.active_jobs: List[Dict] = []

        # What happened in the most recent tick: sales and costs.
        self.last_tick: Dict[str, Any] = {}
        # The machine and cost of each repair made since the most recent tick,
        # and the machine of each changeover started since then.
        self.repairs_since_tick: List[tuple[str, float]] = []
        self.changeovers_since_tick: List[str] = []

        # --- History: None for a plant that writes nothing ---
        self.history = history
        if history is not None:
            started_at = datetime.now().astimezone().isoformat(timespec="seconds")
            history.log_run_info(
                {
                    "seed": self.seed,
                    "config": self.config.name,
                    "started_at": started_at,
                    "starting_cash": self.config.starting_cash,
                    "capacity": sum(machine.capacity for machine in self.config.machines),
                }
            )

        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
        self.logger = logging.getLogger(__name__)

    # --- Shorthands for a plant with one product and one machine ---
    @property
    def product(self) -> ProductConfig:
        """The plant's only product."""
        (product,) = self._only(self.products, "products")
        return product

    @property
    def machine(self) -> MachineConfig:
        """The plant's only machine."""
        (machine,) = self._only(self.machines, "machines")
        return machine

    @property
    def inventory(self) -> int:
        """The stock of the plant's only product."""
        return self.stock[self.product.name]

    @inventory.setter
    def inventory(self, units: int) -> None:
        self.stock[self.product.name] = units

    @property
    def machine_health(self) -> float:
        """The health of the plant's only machine."""
        return self.health[self.machine.name]

    @machine_health.setter
    def machine_health(self, health: float) -> None:
        self.health[self.machine.name] = health

    @staticmethod
    def _only(items: Dict[str, Any], kind: str) -> list[Any]:
        if len(items) != 1:
            raise ValueError(f"The plant has {len(items)} {kind}, not one: name one.")
        return list(items.values())

    # A job records its product and machine. One without them, as jobs were
    # before plants had several, makes the first product on the first machine.
    def _job_product(self, job: Dict) -> str:
        return job.get("product", self.config.products[0].name)

    def _job_machine(self, job: Dict) -> str:
        return job.get("machine", self.config.machines[0].name)

    def _log_state(self) -> None:
        """Log the state at the end of a tick to the history, if there is one."""
        if self.history is not None:
            self.history.log_state(self.snapshot())

    def _log_job(self, job: Dict, status: str) -> None:
        """Log a job's new status to the history, if there is one."""
        if self.history is not None:
            self.history.log_job(
                job["id"], job["start_tick"], self.factory_clock, status, job["cost"]
            )

    # --- Actions: the write-back path ---
    def apply(self, action: Action) -> ActionResult:
        """Perform an action, or refuse it with a message saying why.

        Each kind of action is handled by the method of the same name with a
        leading underscore, called with the action's arguments.
        """
        if action.kind not in ACTION_KINDS:
            return ActionResult(False, f"Unknown action: {action.kind}.")
        try:
            return getattr(self, f"_{action.kind}")(**action.args)
        except _Refused as refusal:
            return ActionResult(False, str(refusal))

    def _machine_label(self, machine: MachineConfig) -> str:
        """How a message names a machine: 'Machine', or 'Machine M1' in a plant that names them."""
        return "Machine" if self.config.one_of_each else f"Machine {machine.name}"

    # --- 1. Maintenance Logic ---
    def _repair_machine(self, machine: str | None = None) -> ActionResult:
        fixed = self.machines[_choose("machine", machine, list(self.machines))]
        cost = fixed.repair_cost
        if self.cash_balance < cost:
            if self.config.one_of_each:
                return ActionResult(False, "Insufficient funds for repair.")
            return ActionResult(False, f"Insufficient funds to repair {fixed.name}.")
        self.cash_balance -= cost
        self.health[fixed.name] = 100.0
        self.broken[fixed.name] = False
        self.repairs_since_tick.append((fixed.name, cost))
        return ActionResult(
            True,
            f"{self._machine_label(fixed)} repaired. Cost: ${plain_number(cost)}. Health: 100%.",
        )

    # --- 2. Production Logic ---
    def units_in_production(self, machine: str | None = None) -> int:
        """Units in production: on every machine, or on the one named."""
        return sum(
            job["qty"]
            for job in self.active_jobs
            if machine is None or self._job_machine(job) == machine
        )

    def _placement(
        self, product: str | None, machine: str | None
    ) -> tuple[ProductConfig, MachineConfig]:
        """The product of a job and the machine it runs on.

        Raises _Refused when either is left out and the plant has several,
        when either is unknown, or when the machine doesn't make the product.
        """
        made = self.products[_choose("product", product, list(self.products))]
        makers = [m.name for m in self.machines.values() if made.name in m.products]
        if machine is None and len(self.machines) > 1:
            raise _Refused(f"Name the machine: {_made_on(made.name, makers)}.")
        used = self.machines[_choose("machine", machine, list(self.machines))]
        if made.name not in used.products:
            raise _Refused(
                f"{used.name} can't make {made.name}: it makes {', '.join(used.products)}, "
                f"and {_made_on(made.name, makers)}."
            )
        return made, used

    def _start_refusal(
        self, product: ProductConfig, machine: MachineConfig, qty: int
    ) -> str | None:
        """Why a job of `qty` units of `product` can't start on `machine` now, or None if it can."""
        if qty < 1:
            return "Quantity must be at least 1."
        refusal = self._capacity_refusal(machine, qty)
        if refusal:
            return refusal
        if self.cash_balance < product.unit_cost * qty:
            return "Insufficient funds to start job."
        return self._health_refusal(machine, qty)

    def _capacity_refusal(self, machine: MachineConfig, qty: int) -> str | None:
        in_production = self.units_in_production(machine.name)
        capacity = machine.capacity
        free = capacity - in_production
        if qty <= free:
            return None
        if self.config.one_of_each:
            return (
                f"Not enough line capacity: {in_production} of {capacity} units "
                f"are already in production, so at most {free} more can start now."
            )
        return (
            f"Not enough capacity on {machine.name}: {in_production} of {capacity} units "
            f"are already in production on it, so at most {free} more can start there now."
        )

    def _health_refusal(self, machine: MachineConfig, qty: int) -> str | None:
        health, label = self.health[machine.name], self._machine_label(machine)
        if self.broken[machine.name]:
            return f"{label} has broken down: its jobs are paused. Repair it to start a job."
        if health <= 0:
            # A plant that names its machines tells a worn-out one from a broken one.
            worn_out = "broken" if self.config.one_of_each else "worn out"
            return f"{label} {worn_out}. Cannot start job."
        # The machine wears with every unit it makes, more on the night shift.
        wear = self._wear(machine, qty)
        if wear > health:
            return (
                f"{label} health too low: {qty} units would wear it by {wear:g} points "
                f"and it has {health:g} left. Repair it or start fewer units."
            )
        return None

    def _wear(self, machine: MachineConfig, qty: int) -> float:
        return round(qty * machine.wear_per_unit[self.current_shift], 1)

    def _changeover(self, machine: MachineConfig, product: ProductConfig) -> int:
        """The extra ticks of a job of `product` on `machine`: its changeover time, if the last
        job started on it made another product."""
        last = self.last_made[machine.name]
        return machine.changeover_ticks if last is not None and last != product.name else 0

    def _start_job(
        self, order_id: str, qty: int, product: str | None = None, machine: str | None = None
    ) -> ActionResult:
        made, used = self._placement(product, machine)
        refusal = self._start_refusal(made, used, qty)
        if refusal:
            return ActionResult(False, refusal)

        changeover = self._changeover(used, made)
        job = {
            "id": order_id,
            "product": made.name,
            "machine": used.name,
            "qty": qty,
            "start_tick": self.factory_clock,
            "duration": made.job_duration + changeover,
            "cost": made.unit_cost * qty,
        }
        self.cash_balance -= job["cost"]
        self.health[used.name] = round(self.health[used.name] - self._wear(used, qty), 1)
        self.last_made[used.name] = made.name
        if changeover:
            self.changeovers_since_tick.append(used.name)
        self.active_jobs.append(job)
        self._log_job(job, "STARTED")
        return ActionResult(True, self._started(job, changeover))

    def _started(self, job: Dict, changeover: int) -> str:
        """What the plant says about a job it started."""
        if self.config.one_of_each:
            return (
                f"Job {job['id']} started. Cost: ${plain_number(job['cost'])}. "
                f"Est. Duration: {job['duration']} ticks."
            )
        including = (
            f", including a changeover of {plural(changeover, 'tick')}" if changeover else ""
        )
        return (
            f"Job {job['id']} started: {job['qty']} {job['product']} on {job['machine']}. "
            f"Cost: {dollars(job['cost'])}. "
            f"Est. Duration: {plural(job['duration'], 'tick')}{including}."
        )

    def _cancel_job(self, order_id: str) -> ActionResult:
        for job in self.active_jobs:
            if job["id"] == order_id:
                self.active_jobs.remove(job)
                # No refund in this strict model
                self._log_job(job, "CANCELLED")
                return ActionResult(True, f"Job {order_id} cancelled.")
        return ActionResult(False, "Job not found.")

    # --- 3. Workforce Logic ---
    def _change_shift(self, shift: str) -> ActionResult:
        if shift in ["DAY", "NIGHT"]:
            self.current_shift = shift
            return ActionResult(True, f"Shift changed to {shift}.")
        return ActionResult(False, "Invalid shift. Use DAY or NIGHT.")

    # --- 4. Market Logic (Dynamic) ---
    def _market(self, product: ProductConfig, tick: int) -> MarketPoint:
        """What the market actually does for a product at a tick, from the demand source.

        It is the same whenever it is asked for, so asking never changes it.
        """
        return self.demand.actual(tick)[product.name]

    def forecast(self) -> dict[int, dict[str, MarketPoint]]:
        """Forecast demand (units buyers will take) and unit price for the coming ticks.

        A forecast differs a little from what the market will do, like a real
        one, and asking twice in a tick gives the same numbers. Demand replayed
        from a file has no forecast past the file's last tick.
        """
        ticks = range(self.factory_clock + 1, self.factory_clock + self.config.forecast_horizon + 1)
        forecasts = {tick: self.demand.forecast(self.factory_clock, tick) for tick in ticks}
        return {tick: points for tick, points in forecasts.items() if points}

    def check_run(self, ticks: int) -> None:
        """Raise DemandError (a ValueError) if the demand ends before `ticks` more ticks."""
        self.demand.check_run(self.factory_clock, ticks)

    def clone(self) -> "EmulatedPlant":
        """An independent copy of the plant as it is now, that writes no history.

        It has the same seed, tick and state, so given the same actions its
        future matches this plant's: the market and breakdowns come from the
        same seeded generators. It shares the config and the demand source,
        which never change; everything else is copied.
        """
        # deepcopy uses what its memo already maps an object to: so the copy
        # gets no history, and this plant's own config and demand source.
        shared = {
            id(self.history): None,
            id(self.config): self.config,
            id(self.demand): self.demand,
        }
        return copy.deepcopy(self, shared)

    # --- Core Simulation Loop ---
    def tick(self) -> None:
        """
        Advances the simulation by one time step: machines may break down,
        the jobs of the others progress, finished units go into stock, each
        product's stock sells up to this tick's demand for it, costs are paid,
        and the state is logged.

        Past the end of demand replayed from a file it raises DemandError and
        changes nothing.
        """
        markets = {
            name: self._market(product, self.factory_clock + 1)
            for name, product in self.products.items()
        }
        self.factory_clock += 1

        self._break_down()
        finished = self._finish_jobs()
        sales = {
            name: self._sell(product, markets[name], finished)
            for name, product in self.products.items()
        }

        # Running costs are due every tick; storage for what is left unsold.
        running_cost = self.config.running_cost_per_tick
        holding_cost = sum(sale["holding_cost"] for sale in sales.values())
        self.cash_balance -= running_cost + holding_cost

        self.last_tick = self._tick_report(sales, finished, running_cost)
        self.repairs_since_tick = []
        self.changeovers_since_tick = []
        self._log_state()

    def _break_down(self) -> None:
        """Each machine that isn't broken may break down, by its config's chance at its health.

        The draw for a machine and tick comes from a generator of its own, so it
        doesn't depend on anything else drawn.
        """
        for name, machine in self.machines.items():
            chance = machine.breakdown.chance(self.health[name])
            if self.broken[name] or chance <= 0:
                continue
            draw = random.Random(f"{self.seed}:breakdown:{name}:{self.factory_clock}").random()
            if draw < chance:
                self.broken[name] = True
                self.logger.info(f"{name} broke down at {self.health[name]:g}% health.")

    def _finish_jobs(self) -> List[Dict]:
        """Move every job on a machine that isn't broken on by a tick.

        Finished jobs put their units into stock; returns them.
        """
        finished = []
        for job in list(self.active_jobs):
            if self.broken[self._job_machine(job)]:
                continue  # paused until its machine is repaired
            job["duration"] -= 1
            if job["duration"] <= 0:
                self.active_jobs.remove(job)
                self.stock[self._job_product(job)] += job["qty"]
                finished.append(job)
                self._log_job(job, "COMPLETED")
                self.logger.info(f"Job {job['id']} completed: {job['qty']} units into stock.")
        return finished

    def _sell(self, product: ProductConfig, market: MarketPoint, finished: List[Dict]) -> Dict:
        """Sell a product for a tick: what it sold and finished, and the storage of what is left.

        Buyers take what they want this tick, as far as the stock goes; the
        rest of the demand is lost.
        """
        name = product.name
        sold = min(self.stock[name], market.demand)
        revenue = round(sold * market.price, 2)
        self.stock[name] -= sold
        self.cash_balance += revenue
        return {
            "demand": market.demand,
            "price": market.price,
            "units_sold": sold,
            "revenue": revenue,
            "holding_cost": product.holding_cost_per_tick * self.stock[name],
            "units_finished": sum(job["qty"] for job in finished if self._job_product(job) == name),
        }

    def _tick_report(
        self, sales: Dict[str, Dict], finished: List[Dict], running_cost: float
    ) -> Dict:
        """The tick's sales and costs, as `last_tick` holds them.

        With one product and one machine, that product's figures. Otherwise
        the totals, and the figures per product and per machine.
        """
        repair_costs = [cost for _, cost in self.repairs_since_tick]
        repairs = {"repairs": len(repair_costs), "repair_cost": sum(repair_costs)}
        if self.config.one_of_each:
            (sale,) = sales.values()
            return {
                "tick": self.factory_clock,
                "demand": sale["demand"],
                "price": sale["price"],
                "units_sold": sale["units_sold"],
                "revenue": sale["revenue"],
                "running_cost": running_cost,
                "holding_cost": sale["holding_cost"],
                "units_finished": sale["units_finished"],
                # Repairs made since the previous tick, already paid.
                **repairs,
            }
        return {
            "tick": self.factory_clock,
            "demand": sum(sale["demand"] for sale in sales.values()),
            "units_sold": sum(sale["units_sold"] for sale in sales.values()),
            "revenue": round(sum(sale["revenue"] for sale in sales.values()), 2),
            "running_cost": running_cost,
            "holding_cost": sum(sale["holding_cost"] for sale in sales.values()),
            "units_finished": sum(job["qty"] for job in finished),
            **repairs,
            "products": sales,
            "machines": {name: self._machine_report(name, finished) for name in self.machines},
        }

    def _machine_report(self, machine: str, finished: List[Dict]) -> Dict:
        """What a machine did in the tick: units finished, repairs and changeovers."""
        costs = [cost for name, cost in self.repairs_since_tick if name == machine]
        return {
            "units_finished": sum(
                job["qty"] for job in finished if self._job_machine(job) == machine
            ),
            "repairs": len(costs),
            "repair_cost": sum(costs),
            "changeovers": self.changeovers_since_tick.count(machine),
        }

    # --- State feed ---
    def snapshot(self) -> Snapshot:
        """The plant's current state."""
        machines = tuple(
            MachineView(
                name=name,
                health=self.health[name],
                in_production=self.units_in_production(name),
                capacity=machine.capacity,
                broken=self.broken[name],
                current_product=self.last_made[name],
            )
            for name, machine in self.machines.items()
        )
        jobs = tuple(
            JobView(
                id=job["id"],
                product=self._job_product(job),
                machine=self._job_machine(job),
                qty=job["qty"],
                ticks_left=job["duration"],
                cost=job["cost"],
            )
            for job in self.active_jobs
        )
        return Snapshot(
            tick=self.factory_clock,
            shift=self.current_shift,
            cash=self.cash_balance,
            stock=dict(self.stock),
            machines=machines,
            jobs=jobs,
            last_tick=dict(self.last_tick),
        )

    def status_text(self) -> str:
        """The one-line status Claude and the command line read."""
        if self.config.one_of_each:
            return self._line_status()
        stock = ", ".join(f"{units} {name}" for name, units in self.stock.items())
        status = (
            f"Tick: {self.factory_clock} | Shift: {self.current_shift} | "
            f"Cash: ${self.cash_balance:.2f} | Stock: {stock} unsold | "
            + " | ".join(self._machine_status(machine) for machine in self.machines.values())
            + f" | Active Jobs: {len(self.active_jobs)}"
        )
        last = self.last_tick
        if last:
            sold = ", ".join(
                f"{sale['units_sold']} of {sale['demand']} {name} wanted at "
                f"${sale['price']:.2f} (${sale['revenue']:.2f})"
                for name, sale in last["products"].items()
            )
            status += (
                f" | Last tick: sold {sold}; costs "
                f"${last['running_cost'] + last['holding_cost']:.2f}"
            )
        return status

    def _machine_status(self, machine: MachineConfig) -> str:
        name = machine.name
        status = (
            f"{name}: {self.units_in_production(name)} of {machine.capacity} units in production, "
            f"health {self.health[name]:g}%"
        )
        if self.broken[name]:
            status += ", broken down (its jobs are paused until it is repaired)"
        made = self.last_made[name]
        return status + (f", last made {made}" if made else "")

    def _line_status(self) -> str:
        """The status of a plant with one product and one machine."""
        status = (
            f"Tick: {self.factory_clock} | Shift: {self.current_shift} | "
            f"Cash: ${self.cash_balance:.2f} | Stock: {self.inventory} units unsold | "
            f"In production: {self.units_in_production()} of {self.machine.capacity} units | "
            f"Health: {self.machine_health:g}%{self._broken_note()} | "
            f"Active Jobs: {len(self.active_jobs)}"
        )
        last = self.last_tick
        if last:
            status += (
                f" | Last tick: sold {last['units_sold']} of {last['demand']} wanted "
                f"at ${last['price']:.2f} (${last['revenue']:.2f}); costs "
                f"${last['running_cost'] + last['holding_cost']:.2f}"
            )
        return status

    def _broken_note(self) -> str:
        """What the line's status adds when its machine has broken down: nothing otherwise."""
        if not self.broken[self.machine.name]:
            return ""
        return " (broken down: its jobs are paused until it is repaired)"

    def financials(self) -> Dict[str, Any]:
        """Returns the cash balance and the factory's cost structure.

        With several products or machines, the costs of each, by name.
        """
        if not self.config.one_of_each:
            return {
                "Cash Balance": self.cash_balance,
                "Running Cost per Tick": plain_number(self.config.running_cost_per_tick),
                "Units in Production": self.units_in_production(),
                "Products": {p.name: self._product_costs(p) for p in self.products.values()},
                "Machines": {m.name: self._machine_costs(m) for m in self.machines.values()},
            }
        return {
            "Cash Balance": self.cash_balance,
            "Unit Cost": plain_number(self.product.unit_cost),
            "Typical Unit Price": self.product.demand.base_price,
            "Running Cost per Tick": plain_number(self.config.running_cost_per_tick),
            "Holding Cost per Unsold Unit per Tick": plain_number(
                self.product.holding_cost_per_tick
            ),
            "Repair Cost": plain_number(self.machine.repair_cost),
            "Line Capacity (units in production at once)": self.machine.capacity,
            "Units in Production": self.units_in_production(),
        }

    @staticmethod
    def _product_costs(product: ProductConfig) -> Dict[str, Any]:
        return {
            "Unit Cost": plain_number(product.unit_cost),
            "Typical Unit Price": product.demand.base_price,
            "Holding Cost per Unsold Unit per Tick": plain_number(product.holding_cost_per_tick),
            "Job Duration (ticks)": product.job_duration,
        }

    def _machine_costs(self, machine: MachineConfig) -> Dict[str, Any]:
        return {
            "Makes": list(machine.products),
            "Capacity (units in production at once)": machine.capacity,
            "Units in Production": self.units_in_production(machine.name),
            "Repair Cost": plain_number(machine.repair_cost),
            "Changeover (ticks)": machine.changeover_ticks,
        }

    def rules_text(self) -> str:
        """How the plant works, in words, with the numbers of its config and its demand."""
        return rules_text(self.config, self.demand)

    def log_issue(self, category: str, description: str) -> str:
        """Logs an issue."""
        entry = f"[{category}] {description}"
        self.logger.warning(entry)
        return "LOGGED"
