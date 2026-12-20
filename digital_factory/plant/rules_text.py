"""The emulated plant's rules in words, written from its config and its demand.

This is what Claude is told about how the plant works (`Plant.rules_text()`,
which the system instruction includes), so it states the numbers the
emulated plant uses. Like the emulated plant, it covers one machine and one
product for now.
"""

from digital_factory.plant.config import (
    MachineConfig,
    PlantConfig,
    ProductConfig,
    dollars,
    plain_number,
    plural,
)
from digital_factory.plant.demand import CsvDemand, DemandSource

DAY_TICKS = 24  # a tick is about an hour


def rules_text(config: PlantConfig, demand: DemandSource) -> str:
    """The plant's rules, a paragraph each: production, sales, running costs, market, wear.

    The market paragraph describes the product's cycle, or for demand
    replayed from a file, the file's span and ranges.
    """
    product, machine = config.products[0], config.machines[0]
    return "\n\n".join(
        (
            _production(product, machine),
            _sales(product),
            _running_costs(config),
            _market(config, product, demand),
            _wear(machine),
        )
    )


def _production(product: ProductConfig, machine: MachineConfig) -> str:
    return (
        f"The factory has one production line. Starting a job costs "
        f"{dollars(product.unit_cost)} per unit in materials, paid up front, and its units "
        f"are finished {plural(product.job_duration, 'tick')} later. The line can hold at most "
        f"{plural(machine.capacity, 'unit')} in production at once, across all jobs. "
        "Cancelling a job does not refund its cost."
    )


def _sales(product: ProductConfig) -> str:
    return (
        "Finished units go into stock. Each tick, buyers take up to that tick's demand from "
        "stock, at that tick's price. Demand that the stock can't meet is lost, and units left "
        f"unsold stay in stock at a storage cost of {dollars(product.holding_cost_per_tick)} "
        "per unit per tick."
    )


def _running_costs(config: PlantConfig) -> str:
    return (
        f"Running the factory costs {dollars(config.running_cost_per_tick)} per tick for "
        "wages, power and rent, whether or not the line is busy. An idle factory loses money, "
        "and cash can fall below zero."
    )


def _market(config: PlantConfig, product: ProductConfig, demand: DemandSource) -> str:
    if isinstance(demand, CsvDemand):
        opening = _replayed(demand, product.name)
    else:
        opening = _cycle(product)
    return (
        f"{opening} The forecast covers the next "
        f"{plural(config.forecast_horizon, 'tick')} and includes some random noise. Units "
        f"started now are ready to sell {plural(product.job_duration, 'tick')} from now, so the "
        "later part of the forecast is what they will sell into."
    )


def _cycle(product: ProductConfig) -> str:
    d = product.demand
    cycle = "a daily cycle" if d.cycle_ticks == DAY_TICKS else "a cycle"
    spread = d.price_swing + d.price_noise
    return (
        f"Demand and price follow {cycle} of {plural(d.cycle_ticks, 'tick')} and rise and fall "
        f"together: demand between about {max(0, d.base - d.swing - d.noise)} and "
        f"{d.base + d.swing + d.noise} units per tick, the price roughly between "
        f"{dollars(d.base_price - spread)} and {dollars(d.base_price + spread)}, around "
        f"{dollars(d.base_price)}."
    )


def _replayed(demand: CsvDemand, product: str) -> str:
    points = [ticks[product] for ticks in demand.points.values()]
    units = [point.demand for point in points]
    prices = [point.price for point in points]
    return (
        f"Demand and price are replayed from a file that ends at tick {demand.last_tick}: "
        f"demand between {min(units)} and {max(units)} units per tick, the price between "
        f"{dollars(min(prices))} and {dollars(max(prices))}. The plant can't run past that "
        "tick, and the forecast doesn't reach beyond it."
    )


def _wear(machine: MachineConfig) -> str:
    day, night = machine.wear_per_unit["DAY"], machine.wear_per_unit["NIGHT"]
    return (
        f"Every unit started wears the machine: {plural(day, 'health point')} on the day shift, "
        f"{plain_number(night)} on the night shift. A job can't start if it would wear the "
        f"machine below 0. A repair costs {dollars(machine.repair_cost)} and restores health "
        "to 100%."
    )
