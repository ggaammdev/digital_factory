import logging
import sqlite3
import math
import random
from typing import Dict, List, Any

from digital_factory.plant.config import MachineConfig, PlantConfig, ProductConfig
from digital_factory.plant.interface import (
    ACTION_KINDS,
    Action,
    ActionResult,
    JobView,
    MachineView,
    MarketPoint,
    Snapshot,
)


class EmulatedPlant:
    """
    The emulated plant: one production line, its stock and its cash.

    This simulation stands in for a physical factory, so that the agent's
    control loop has a plant to observe and act on. It is not yet a digital
    twin: no real plant feeds it data or receives its decisions.

    Every tick (about an hour) the running jobs move on and finished units go
    into stock. The stock sells only as far as that hour's demand goes, at that
    hour's price; what doesn't sell waits in stock and costs storage. Then the
    factory pays its running costs (wages, power, rent), whether or not the
    line is busy. State is logged to a SQLite history database.

    An action that would break one of the plant's hard constraints (cash, line
    capacity, machine health) is refused, with a message saying why.

    Its numbers come from its config (`PlantConfig.simple()` by default). It
    runs one machine and one product for now.
    """

    applies_actions = True

    def __init__(self, config: PlantConfig | None = None, db_path: str = "factory.db"):
        self.config = config or PlantConfig.simple()
        if len(self.config.products) != 1 or len(self.config.machines) != 1:
            raise ValueError("The emulated plant runs exactly one product and one machine.")
        self.product: ProductConfig = self.config.products[0]
        self.machine: MachineConfig = self.config.machines[0]

        # --- Core State Variables ---
        self.inventory = 0  # Finished units in stock, not yet sold
        self.cash_balance = self.config.starting_cash
        self.machine_health = 100.0  # % (0-100)
        self.last_product: str | None = None  # the product of the last job started

        # --- Time & Workforce ---
        self.factory_clock = 0  # Ticks (1 tick = 1 hour approx)
        self.current_shift = "DAY"  # DAY or NIGHT

        # --- Job Queue ---
        self.active_jobs: List[Dict] = []  # List of jobs currently running

        # What happened in the most recent tick: sales and costs.
        self.last_tick: Dict[str, Any] = {}

        # --- Database ---
        self.db_path = db_path
        self._init_db()

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

    def _init_db(self):
        """Initialize the SQLite database and tables."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # History Table: Logs state at every tick
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS factory_history (
                        tick INTEGER PRIMARY KEY,
                        cash_balance REAL,
                        inventory INTEGER,
                        machine_health REAL,
                        active_jobs_count INTEGER,
                        shift TEXT
                    )
                ''')

                # Jobs Table: Logs job details. Units are sold from the shared
                # stock, so a job's revenue isn't tracked: see sales_history.
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS job_history (
                        job_id TEXT PRIMARY KEY,
                        start_tick INTEGER,
                        end_tick INTEGER,
                        status TEXT,
                        revenue REAL,
                        cost REAL
                    )
                ''')

                # Sales Table: what each tick's market wanted, sold and cost
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS sales_history (
                        tick INTEGER PRIMARY KEY,
                        demand INTEGER,
                        price REAL,
                        units_sold INTEGER,
                        revenue REAL,
                        running_cost REAL,
                        holding_cost REAL
                    )
                ''')
                conn.commit()
        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")

    def _log_state(self):
        """Logs the current state to the database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # Every run restarts the clock at 0, so a tick logged by an
                # earlier run is replaced rather than rejected as a duplicate.
                cursor.execute('''
                    INSERT OR REPLACE INTO factory_history (tick, cash_balance, inventory, machine_health, active_jobs_count, shift)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (self.factory_clock, self.cash_balance, self.inventory, self.machine_health, len(self.active_jobs), self.current_shift))
                cursor.execute('''
                    INSERT OR REPLACE INTO sales_history (tick, demand, price, units_sold, revenue, running_cost, holding_cost)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', tuple(self.last_tick[key] for key in (
                    "tick", "demand", "price", "units_sold", "revenue", "running_cost", "holding_cost")))
                conn.commit()
        except Exception as e:
            self.logger.error(f"Failed to log state: {e}")

    def _log_job(self, job: Dict, status: str):
        """Logs a job update to the database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # Upsert job (Insert or Replace if exists)
                cursor.execute('''
                    INSERT OR REPLACE INTO job_history (job_id, start_tick, end_tick, status, revenue, cost)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (job['id'], job['start_tick'], self.factory_clock, status, job.get('revenue', 0), job.get('cost', 0)))
                conn.commit()
        except Exception as e:
            self.logger.error(f"Failed to log job: {e}")

    # --- Actions: the write-back path ---
    def apply(self, action: Action) -> ActionResult:
        """Perform an action, or refuse it with a message saying why.

        Each kind of action is handled by the method of the same name with a
        leading underscore, called with the action's arguments.
        """
        if action.kind not in ACTION_KINDS:
            return ActionResult(False, f"Unknown action: {action.kind}.")
        return getattr(self, f"_{action.kind}")(**action.args)

    # --- 1. Maintenance Logic ---
    def _repair_machine(self) -> ActionResult:
        cost = self.machine.repair_cost
        if self.cash_balance >= cost:
            self.cash_balance -= cost
            self.machine_health = 100.0
            return ActionResult(True, f"Machine repaired. Cost: ${cost}. Health: 100%.")
        else:
            return ActionResult(False, "Insufficient funds for repair.")

    # --- 2. Production Logic ---
    def units_in_production(self) -> int:
        return sum(job["qty"] for job in self.active_jobs)

    def _start_refusal(self, qty: int) -> str | None:
        """Why a job of `qty` units can't start now, or None if it can."""
        if qty < 1:
            return "Quantity must be at least 1."

        in_production = self.units_in_production()
        capacity = self.machine.capacity
        free = capacity - in_production
        if qty > free:
            return (
                f"Not enough line capacity: {in_production} of {capacity} units "
                f"are already in production, so at most {free} more can start now."
            )

        if self.cash_balance < self.product.unit_cost * qty:
            return "Insufficient funds to start job."
        if self.machine_health <= 0:
            return "Machine broken. Cannot start job."

        # The machine wears with every unit it makes, more on the night shift.
        wear = self._wear(qty)
        if wear > self.machine_health:
            return (
                f"Machine health too low: {qty} units would wear it by {wear:g} points "
                f"and it has {self.machine_health:g} left. Repair it or start fewer units."
            )
        return None

    def _wear(self, qty: int) -> float:
        return round(qty * self.machine.wear_per_unit[self.current_shift], 1)

    def _start_job(self, order_id: str, qty: int) -> ActionResult:
        refusal = self._start_refusal(qty)
        if refusal:
            return ActionResult(False, refusal)

        total_cost = self.product.unit_cost * qty
        duration = self.product.job_duration
        self.cash_balance -= total_cost
        self.machine_health = round(self.machine_health - self._wear(qty), 1)
        self.last_product = self.product.name
        job = {
            "id": order_id,
            "qty": qty,
            "start_tick": self.factory_clock,
            "duration": duration,
            "cost": total_cost,
        }
        self.active_jobs.append(job)
        self._log_job(job, "STARTED")
        return ActionResult(
            True, f"Job {order_id} started. Cost: ${total_cost}. Est. Duration: {duration} ticks."
        )

    def _cancel_job(self, order_id: str) -> ActionResult:
        for job in self.active_jobs:
            if job['id'] == order_id:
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
        """Demand and price of a product at one tick: the daily cycle plus some noise.

        Each call draws its own noise, so a forecast and what the market
        actually does at that tick differ a little, like a real forecast.
        """
        d = product.demand
        cycle = math.sin(tick * (2 * math.pi / d.cycle_ticks))
        demand = round(d.base + cycle * d.swing + random.randint(-d.noise, d.noise))
        price = d.base_price + cycle * d.price_swing + random.uniform(-d.price_noise, d.price_noise)
        return MarketPoint(demand=max(0, demand), price=round(price, 2))

    def forecast(self) -> dict[int, dict[str, MarketPoint]]:
        """Forecast demand (units buyers will take) and unit price for the coming ticks."""
        ticks = range(self.factory_clock + 1, self.factory_clock + self.config.forecast_horizon + 1)
        products = self.config.products
        return {tick: {p.name: self._market(p, tick) for p in products} for tick in ticks}

    # --- Core Simulation Loop ---
    def tick(self) -> None:
        """
        Advances the simulation by one time step: jobs progress, finished units
        go into stock, stock sells up to this tick's demand, costs are paid,
        and the state is logged.
        """
        self.factory_clock += 1

        # Finished jobs put their units into stock.
        for job in list(self.active_jobs):
            job['duration'] -= 1
            if job['duration'] <= 0:
                self.active_jobs.remove(job)
                self.inventory += job['qty']
                self._log_job(job, "COMPLETED")
                self.logger.info(f"Job {job['id']} completed: {job['qty']} units into stock.")

        # Buyers take what they want this tick, as far as the stock goes; the
        # rest of the demand is lost.
        market = self._market(self.product, self.factory_clock)
        sold = min(self.inventory, market.demand)
        revenue = round(sold * market.price, 2)
        self.inventory -= sold
        self.cash_balance += revenue

        # Running costs are due every tick; storage for what is left unsold.
        running_cost = self.config.running_cost_per_tick
        holding_cost = self.product.holding_cost_per_tick * self.inventory
        self.cash_balance -= running_cost + holding_cost

        self.last_tick = {
            "tick": self.factory_clock,
            "demand": market.demand,
            "price": market.price,
            "units_sold": sold,
            "revenue": revenue,
            "running_cost": running_cost,
            "holding_cost": holding_cost,
        }
        self._log_state()

    # --- State feed ---
    def snapshot(self) -> Snapshot:
        """The plant's current state."""
        machine = MachineView(
            name=self.machine.name,
            health=self.machine_health,
            in_production=self.units_in_production(),
            capacity=self.machine.capacity,
            broken=self.machine_health <= 0,
            current_product=self.last_product,
        )
        jobs = tuple(
            JobView(
                id=job["id"],
                product=self.product.name,
                machine=self.machine.name,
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
            stock={self.product.name: self.inventory},
            machines=(machine,),
            jobs=jobs,
            last_tick=dict(self.last_tick),
        )

    def status_text(self) -> str:
        """The one-line status Claude and the command line read."""
        status = (
            f"Tick: {self.factory_clock} | Shift: {self.current_shift} | "
            f"Cash: ${self.cash_balance:.2f} | Stock: {self.inventory} units unsold | "
            f"In production: {self.units_in_production()} of {self.machine.capacity} units | "
            f"Health: {self.machine_health:g}% | Active Jobs: {len(self.active_jobs)}"
        )
        last = self.last_tick
        if last:
            status += (
                f" | Last tick: sold {last['units_sold']} of {last['demand']} wanted "
                f"at ${last['price']:.2f} (${last['revenue']:.2f}); costs "
                f"${last['running_cost'] + last['holding_cost']:.2f}"
            )
        return status

    def financials(self) -> Dict[str, float]:
        """Returns the cash balance and the factory's cost structure."""
        return {
            "Cash Balance": self.cash_balance,
            "Unit Cost": self.product.unit_cost,
            "Typical Unit Price": self.product.demand.base_price,
            "Running Cost per Tick": self.config.running_cost_per_tick,
            "Holding Cost per Unsold Unit per Tick": self.product.holding_cost_per_tick,
            "Repair Cost": self.machine.repair_cost,
            "Line Capacity (units in production at once)": self.machine.capacity,
            "Units in Production": self.units_in_production(),
        }

    def log_issue(self, category: str, description: str) -> str:
        """Logs an issue."""
        entry = f"[{category}] {description}"
        self.logger.warning(entry)
        return "LOGGED"
