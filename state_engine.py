import logging
import sqlite3
import math
import random
from typing import Dict, List, Any


class FactoryState:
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
    """

    STARTING_CASH = 5000.0
    UNIT_COST = 50  # $ of materials per unit, paid when a job starts
    JOB_DURATION = 5  # ticks from starting a job to its finished units
    LINE_CAPACITY = 30  # units the line can have in production at once
    RUNNING_COST = 300  # $ per tick for wages, power and rent, busy or idle
    HOLDING_COST = 2  # $ per unsold unit in stock, per tick
    REPAIR_COST = 200  # $ per machine repair, back to 100% health
    WEAR_PER_UNIT = {"DAY": 1.0, "NIGHT": 1.6}  # machine health lost per unit started
    FORECAST_HORIZON = 8  # ticks covered by the market forecast

    # The market follows a daily cycle: demand and price rise and fall together.
    CYCLE_TICKS = 24
    BASE_PRICE = 150.0
    PRICE_SWING = 20.0
    BASE_DEMAND = 4  # units per tick
    DEMAND_SWING = 2

    def __init__(self, db_path: str = "factory.db"):
        # --- Core State Variables ---
        self.inventory = 0  # Finished units in stock, not yet sold
        self.cash_balance = self.STARTING_CASH
        self.machine_health = 100.0  # % (0-100)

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

    # --- 1. Maintenance Logic ---
    def repair_machine(self) -> str:
        cost = self.REPAIR_COST
        if self.cash_balance >= cost:
            self.cash_balance -= cost
            self.machine_health = 100.0
            return f"Machine repaired. Cost: ${cost}. Health: 100%."
        else:
            return "Insufficient funds for repair."

    # --- 2. Production Logic ---
    def units_in_production(self) -> int:
        return sum(job["qty"] for job in self.active_jobs)

    def start_job(self, job_id: str, qty: int) -> str:
        if qty < 1:
            return "Quantity must be at least 1."

        in_production = self.units_in_production()
        free = self.LINE_CAPACITY - in_production
        if qty > free:
            return (
                f"Not enough line capacity: {in_production} of {self.LINE_CAPACITY} units "
                f"are already in production, so at most {free} more can start now."
            )

        total_cost = self.UNIT_COST * qty
        if self.cash_balance < total_cost:
            return "Insufficient funds to start job."
        if self.machine_health <= 0:
            return "Machine broken. Cannot start job."

        # The machine wears with every unit it makes, more on the night shift.
        wear = round(qty * self.WEAR_PER_UNIT[self.current_shift], 1)
        if wear > self.machine_health:
            return (
                f"Machine health too low: {qty} units would wear it by {wear:g} points "
                f"and it has {self.machine_health:g} left. Repair it or start fewer units."
            )

        self.cash_balance -= total_cost
        self.machine_health = round(self.machine_health - wear, 1)
        job = {
            "id": job_id,
            "qty": qty,
            "start_tick": self.factory_clock,
            "duration": self.JOB_DURATION,
            "cost": total_cost,
        }
        self.active_jobs.append(job)
        self._log_job(job, "STARTED")
        return f"Job {job_id} started. Cost: ${total_cost}. Est. Duration: {self.JOB_DURATION} ticks."

    def cancel_job(self, job_id: str) -> str:
        for job in self.active_jobs:
            if job['id'] == job_id:
                self.active_jobs.remove(job)
                # No refund in this strict model
                self._log_job(job, "CANCELLED")
                return f"Job {job_id} cancelled."
        return "Job not found."

    # --- 3. Workforce Logic ---
    def change_shift(self, new_shift: str) -> str:
        if new_shift in ["DAY", "NIGHT"]:
            self.current_shift = new_shift
            return f"Shift changed to {new_shift}."
        return "Invalid shift. Use DAY or NIGHT."

    # --- 4. Market Logic (Dynamic) ---
    def _market(self, tick: int) -> Dict[str, Any]:
        """Demand and price for one tick: the daily cycle plus some noise.

        Each call draws its own noise, so a forecast and what the market
        actually does at that tick differ a little, like a real forecast.
        """
        cycle = math.sin(tick * (2 * math.pi / self.CYCLE_TICKS))
        demand = round(self.BASE_DEMAND + cycle * self.DEMAND_SWING + random.randint(-1, 1))
        price = self.BASE_PRICE + cycle * self.PRICE_SWING + random.uniform(-5, 5)
        return {"demand": max(0, demand), "price": round(price, 2)}

    def get_market_forecast(self, horizon: int = None) -> Dict[str, Dict[str, Any]]:
        """Forecast demand (units buyers will take) and unit price for the coming ticks."""
        horizon = horizon or self.FORECAST_HORIZON
        # Tick numbers as strings, for JSON.
        return {
            str(self.factory_clock + t): self._market(self.factory_clock + t)
            for t in range(1, horizon + 1)
        }

    # --- Core Simulation Loop ---
    def tick(self):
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
        market = self._market(self.factory_clock)
        sold = min(self.inventory, market["demand"])
        revenue = round(sold * market["price"], 2)
        self.inventory -= sold
        self.cash_balance += revenue

        # Running costs are due every tick; storage for what is left unsold.
        holding_cost = self.HOLDING_COST * self.inventory
        self.cash_balance -= self.RUNNING_COST + holding_cost

        self.last_tick = {
            "tick": self.factory_clock,
            "demand": market["demand"],
            "price": market["price"],
            "units_sold": sold,
            "revenue": revenue,
            "running_cost": self.RUNNING_COST,
            "holding_cost": holding_cost,
        }
        self._log_state()

    def get_status(self) -> str:
        status = (
            f"Tick: {self.factory_clock} | Shift: {self.current_shift} | "
            f"Cash: ${self.cash_balance:.2f} | Stock: {self.inventory} units unsold | "
            f"In production: {self.units_in_production()} of {self.LINE_CAPACITY} units | "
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

    def get_financials(self) -> Dict[str, float]:
        """Returns the cash balance and the factory's cost structure."""
        return {
            "Cash Balance": self.cash_balance,
            "Unit Cost": self.UNIT_COST,
            "Typical Unit Price": self.BASE_PRICE,
            "Running Cost per Tick": self.RUNNING_COST,
            "Holding Cost per Unsold Unit per Tick": self.HOLDING_COST,
            "Repair Cost": self.REPAIR_COST,
            "Line Capacity (units in production at once)": self.LINE_CAPACITY,
            "Units in Production": self.units_in_production(),
        }

    def log_issue(self, category: str, description: str) -> str:
        """Logs an issue."""
        entry = f"[{category}] {description}"
        self.logger.warning(entry)
        return "LOGGED"
