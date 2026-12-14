from typing import List, Dict, Any
from state_engine import FactoryState

class AFMTools:
    """
    Defines the 8 strict tools for the Autonomous Factory Manager agent.
    These tools interact directly with the FactoryState (Digital Twin).
    """

    def __init__(self, state: FactoryState):
        self.state = state

    def start_job(self, order_id: str, qty: int) -> str:
        """
        Starts a production job, which takes 5 ticks to complete.
        Costs $50 per unit up front and wears the machine (5 health on the DAY shift, 8 on NIGHT).
        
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
        On the night shift each job start wears the machine by 8 health instead of 5.
        """
        new_shift = "NIGHT" if self.state.current_shift == "DAY" else "DAY"
        return self.state.change_shift(new_shift)

    def get_status(self) -> str:
        """
        Returns a snapshot: tick, shift, cash, inventory, machine health and active job count.
        """
        return self.state.get_status()

    def get_financials(self) -> Dict[str, float]:
        """
        Returns Cash, Unit Cost ($50), and Unit Revenue ($150).
        """
        return self.state.get_financials()

    def get_market_forecast(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns the forecast demand and unit price for each of the next 5 ticks, keyed by tick number.
        Example: {"1": {"demand": 10, "price": 150}, ...}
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
