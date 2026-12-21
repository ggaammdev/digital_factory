"""The emulated plant's rules in words, written from its config and its demand.

This is what Claude is told about how the plant works (`Plant.rules_text()`,
which the system instruction includes), so it states the numbers the
emulated plant uses. A plant with one product and one machine is described
as one production line, naming neither; any other names each product and
each machine with its own numbers.
"""

from digital_factory.v1.plant.config import (
    ACTION_KINDS,
    BreakdownConfig,
    MachineConfig,
    PlantConfig,
    ProductConfig,
    dollars,
    names,
    plain_number,
    plural,
)
from digital_factory.v1.plant.demand import CsvDemand, DemandSource

DAY_TICKS = 24  # a tick is about an hour


def rules_text(config: PlantConfig, demand: DemandSource) -> str:
    """The plant's rules, a paragraph each: production, sales, running costs, market, wear.

    The wear paragraph also tells of breakdowns, for a plant whose machines
    can break down.

    The market paragraph describes each product's cycle, or for demand
    replayed from a file, the file's span and ranges.

    A plant with write-back limits has a last paragraph, on its limits.
    """
    if not config.one_of_each:
        paragraphs = (
            _plant_production(config),
            _plant_sales(config),
            _running_costs(config, "the machines are"),
            _plant_market(config, demand),
            _plant_wear(config),
        )
    else:
        product, machine = config.products[0], config.machines[0]
        paragraphs = (
            _production(product, machine),
            _sales(product),
            _running_costs(config, "the line is"),
            _market(config, product, demand),
            _wear(machine),
        )
    return "\n\n".join(paragraphs + ((_limits(config),) if config.limited else ()))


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


def _running_costs(config: PlantConfig, busy: str) -> str:
    return (
        f"Running the factory costs {dollars(config.running_cost_per_tick)} per tick for "
        f"wages, power and rent, whether or not {busy} busy. An idle factory loses money, "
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
    return (
        f"Demand and price are replayed from a file that ends at tick {demand.last_tick}: "
        f"{_replayed_ranges(demand, product)}. The plant can't run past that tick, and the "
        "forecast doesn't reach beyond it."
    )


def _replayed_ranges(demand: CsvDemand, product: str) -> str:
    points = [ticks[product] for ticks in demand.points.values()]
    units = [point.demand for point in points]
    prices = [point.price for point in points]
    return (
        f"demand between {min(units)} and {max(units)} units per tick, the price between "
        f"{dollars(min(prices))} and {dollars(max(prices))}"
    )


def _wear(machine: MachineConfig) -> str:
    day, night = machine.wear_per_unit["DAY"], machine.wear_per_unit["NIGHT"]
    return (
        f"Every unit started wears the machine: {plural(day, 'health point')} on the day shift, "
        f"{plain_number(night)} on the night shift. A job can't start if it would wear the "
        f"machine below 0. A repair costs {dollars(machine.repair_cost)} and restores health "
        f"to 100%.{_breakdown(machine.breakdown)}"
    )


def _breakdown(breakdown: BreakdownConfig) -> str:
    """The breakdown sentences of a plant's one machine, if it can break down."""
    if not breakdown.possible:
        return ""
    return (
        f" Below {plain_number(breakdown.below_health)} health the machine may break down at "
        "the start of a tick, the likelier the lower its health: up to a "
        f"{_percent(breakdown.max_probability)} chance per tick at 0 health. While it is broken "
        "down its jobs are paused and no job can start; a repair ends the breakdown."
    )


def _percent(chance: float) -> str:
    return f"{plain_number(round(chance * 100, 2))}%"


# --- A plant that names its products and machines ---


def _plant_production(config: PlantConfig) -> str:
    products, machines = config.products, config.machines
    jobs = "; ".join(
        f"{p.name} {dollars(p.unit_cost)} per unit, finished {plural(p.job_duration, 'tick')} later"
        for p in products
    )
    holds = "; ".join(
        f"{m.name} makes {names(m.products)} and holds {plural(m.capacity, 'unit')}"
        for m in machines
    )
    return (
        f"The factory has {plural(len(machines), 'machine')} and makes "
        f"{plural(len(products), 'product')}: {names(p.name for p in products)}. A job makes one "
        "product on one machine, so starting a job names both, and a repair names its machine. "
        "Starting a job costs the product's materials per unit, paid up front, and its units are "
        f"finished after the product's job duration: {jobs}. Each machine makes only the "
        "products listed for it and holds at most its capacity in production at once, across "
        f"its jobs: {holds}. {_changeovers(config)}Cancelling a job does not refund its cost."
    )


def _changeovers(config: PlantConfig) -> str:
    """The changeover sentence, if any machine that makes several products has one."""
    times = [
        f"{plural(m.changeover_ticks, 'tick')} on {m.name}"
        for m in config.machines
        if m.changeover_ticks and len(m.products) > 1
    ]
    if not times:
        return ""
    return (
        "When a machine starts a job for another product than its last job made, the job takes "
        f"longer by the machine's changeover time: {names(times)}. "
    )


def _plant_sales(config: PlantConfig) -> str:
    storage = ", ".join(f"{dollars(p.holding_cost_per_tick)} for {p.name}" for p in config.products)
    return (
        "Finished units go into their product's stock. Each tick, buyers take up to that tick's "
        "demand for each product from its stock, at that tick's price. Demand that the stock "
        "can't meet is lost, and units left unsold stay in stock at a storage cost per unit per "
        f"tick: {storage}."
    )


def _plant_market(config: PlantConfig, demand: DemandSource) -> str:
    if isinstance(demand, CsvDemand):
        ranges = " ".join(f"{p.name}: {_replayed_ranges(demand, p.name)}." for p in config.products)
        opening = (
            "Each product's demand and price are replayed from a file that ends at tick "
            f"{demand.last_tick}. {ranges} The plant can't run past that tick, and the forecast "
            "doesn't reach beyond it."
        )
    else:
        cycles = " ".join(_product_cycle(p) for p in config.products)
        opening = f"Each product's demand and price rise and fall together. {cycles}"
    ready = ", ".join(f"{plural(p.job_duration, 'tick')} for {p.name}" for p in config.products)
    return (
        f"{opening} The forecast covers the next {plural(config.forecast_horizon, 'tick')} "
        "and includes some random noise. Units started now are ready to sell after the "
        f"product's job duration ({ready}, plus any changeover), so the later part of the "
        "forecast is what they will sell into."
    )


def _product_cycle(product: ProductConfig) -> str:
    d = product.demand
    cycle = "a daily cycle" if d.cycle_ticks == DAY_TICKS else "a cycle"
    spread = d.price_swing + d.price_noise
    peak = round((d.phase + d.cycle_ticks / 4) % d.cycle_ticks)
    return (
        f"{product.name}: demand between about {max(0, d.base - d.swing - d.noise)} and "
        f"{d.base + d.swing + d.noise} units per tick, the price roughly between "
        f"{dollars(d.base_price - spread)} and {dollars(d.base_price + spread)}, around "
        f"{dollars(d.base_price)}, on {cycle} of {plural(d.cycle_ticks, 'tick')} that peaks "
        f"around tick {peak} and every {plural(d.cycle_ticks, 'tick')} after."
    )


def _plant_wear(config: PlantConfig) -> str:
    wear = ", ".join(
        f"{m.name} {plain_number(m.wear_per_unit['DAY'])} and "
        f"{plain_number(m.wear_per_unit['NIGHT'])}"
        for m in config.machines
    )
    repairs = ", ".join(f"{dollars(m.repair_cost)} for {m.name}" for m in config.machines)
    return (
        "Every unit started wears its machine, by so many health points on the day shift and "
        f"on the night shift: {wear}. The shift is the same for the whole plant. A job can't "
        "start if it would wear its machine below 0. A repair restores a machine's health to "
        f"100% and costs {repairs}.{_plant_breakdowns(config)}"
    )


def _plant_breakdowns(config: PlantConfig) -> str:
    """The breakdown sentences, if any machine can break down."""
    breaking = [m for m in config.machines if m.breakdown.possible]
    if not breaking:
        return ""
    chances = "; ".join(
        f"{m.name} below {plain_number(m.breakdown.below_health)} health, up to "
        f"{_percent(m.breakdown.max_probability)}"
        for m in breaking
    )
    others = [m.name for m in config.machines if not m.breakdown.possible]
    never = (
        f" {names(others)} never {'breaks' if len(others) == 1 else 'break'} down."
        if others
        else ""
    )
    return (
        " A machine whose health is below its threshold may break down at the start of a tick, "
        "the likelier the lower its health, up to its chance per tick at 0 health: "
        f"{chances}.{never} A broken-down machine's jobs are paused and it can't start a job "
        "until it is repaired; a repair ends the breakdown."
    )


# --- Write-back limits ---


def _limits(config: PlantConfig) -> str:
    """The paragraph on the write-back limits: each limit the config sets."""
    limits = config.limits
    caps = []
    if limits.max_units_started_per_tick is not None:
        caps.append(
            f"at most {plural(limits.max_units_started_per_tick, 'unit')} started, across all jobs"
        )
    if limits.max_spend_per_tick is not None:
        caps.append(
            f"at most {dollars(limits.max_spend_per_tick)} spent on job materials and repairs"
        )
    if limits.allowed_actions is not None:
        caps.append(_allowed(limits.allowed_actions))
    return (
        f"Write-back limits cap your actions in each tick: {'; '.join(caps)}. Only actions the "
        "plant accepted count toward a tick's limits. An action that would pass a limit is "
        'refused whole and changes nothing; its message starts with "Refused by the write-back '
        'limits".'
    )


def _allowed(allowed: tuple[str, ...]) -> str:
    others = [kind for kind in ACTION_KINDS if kind not in allowed]
    refused = f" ({names(others)} {'is' if len(others) == 1 else 'are'} refused)" if others else ""
    return f"only {names(allowed)} may be used{refused}"
