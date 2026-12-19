from typing import List, Dict, Any
from digital_factory.plant.emulated import FactoryState

class AFMTools:
    """
    The 8 tools of the Autonomous Factory Manager agent: its only access to
    the emulated plant (`FactoryState`).

    get_status, get_financials and get_market_forecast are the state feed.
    start_job, cancel_job, repair_machine and change_shift are the write-back
    path: the control signals the agent sends. log_issue records a request
    the agent can't carry out.

    Each method's docstring is the tool description Claude reads, so those
    are written for the model, in plain language.
    """

    def __init__(self, state: FactoryState):
        self.state = state

    def start_job(self, order_id: str, qty: int) -> str:
        """
        Starts a production job; its units are finished 5 ticks later and go into stock.
        Materials cost $50 per unit, paid up front. The line holds at most 30 units in
        production at once, across all jobs. Each unit wears the machine by 1 health point
        on the DAY shift, 1.6 on NIGHT.
        
        Args:
            order_id: Unique identifier for the order.
            qty: Quantity to produce.
        """
        return self.state.start_job(order_id, qty)

    def cancel_job(self, order_id: str) -> str:
        """
        Stops a running job immediately. Its cost is not refunded.

        Args:
            order_id: The ID of the job to cancel.
        """
        return self.state.cancel_job(order_id)

    def repair_machine(self) -> str:
        """
        Fixes the machine ($200 cost).
        Resets machine_health to 100.
        """
        return self.state.repair_machine()

    def change_shift(self) -> str:
        """
        Toggles between the DAY and NIGHT crews.
        On the night shift each unit started wears the machine by 1.6 health points instead of 1.
        """
        new_shift = "NIGHT" if self.state.current_shift == "DAY" else "DAY"
        return self.state.change_shift(new_shift)

    def get_status(self) -> str:
        """
        Returns a snapshot: tick, shift, cash, unsold stock, units in production against the
        line's capacity, machine health, active jobs, and the last tick's sales and costs.
        """
        return self.state.get_status()

    def get_financials(self) -> Dict[str, float]:
        """
        Returns the cash balance and the cost structure: unit cost, typical price, running cost
        per tick, storage cost per unsold unit, repair cost and line capacity.
        """
        return self.state.get_financials()

    def get_market_forecast(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns the forecast demand (units buyers will take) and unit price for each of the
        next 8 ticks, keyed by tick number. Example: {"1": {"demand": 4, "price": 150.0}, ...}
        """
        return self.state.get_market_forecast()

    def log_issue(self, category: str, description: str) -> str:
        """
        Use for requests you cannot fulfill or to report issues.
        
        Args:
            category: The category of the issue (e.g., "ACCESS_DENIED").
            description: Details about the issue.
        """
        return self.state.log_issue(category, description)
