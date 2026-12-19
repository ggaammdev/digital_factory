"""The numbers that define a plant: its products, its machines and its costs.

A config is plain, frozen data. It already holds lists of products and
machines, so a plant with several of each needs no new shape; the simple plant
has one product, `unit`, made on one machine, `line`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DemandConfig:
    """A product's market: a daily cycle of demand and price, plus noise.

    Demand is `base` units per tick, raised or lowered by up to `swing` over
    the cycle, plus a whole number of units between `-noise` and `noise`.
    The price moves with demand the same way, around `base_price`.
    """

    base: int
    swing: int
    noise: int
    base_price: float
    price_swing: float
    price_noise: float
    cycle_ticks: int


@dataclass(frozen=True)
class ProductConfig:
    name: str
    unit_cost: float  # $ of materials per unit, paid when a job starts
    job_duration: int  # ticks from starting a job to its finished units
    holding_cost_per_tick: float  # $ per unsold unit in stock, per tick
    demand: DemandConfig


@dataclass(frozen=True)
class MachineConfig:
    name: str
    capacity: int  # units the machine can have in production at once
    repair_cost: float  # $ per repair, back to 100% health
    products: tuple[str, ...]  # the products it can make
    wear_per_unit: dict[str, float]  # health lost per unit started, by shift


@dataclass(frozen=True)
class PlantConfig:
    name: str
    starting_cash: float
    running_cost_per_tick: float  # $ for wages, power and rent, busy or idle
    forecast_horizon: int  # ticks covered by the market forecast
    products: tuple[ProductConfig, ...]
    machines: tuple[MachineConfig, ...]

    @classmethod
    def simple(cls) -> "PlantConfig":
        """The simple plant: one production line making one product.

        Whole-dollar amounts stay ints, so messages read "$500", not "$500.0".
        """
        unit = ProductConfig(
            name="unit",
            unit_cost=50,
            job_duration=5,
            holding_cost_per_tick=2,
            demand=DemandConfig(
                base=4,
                swing=2,
                noise=1,
                base_price=150.0,
                price_swing=20.0,
                price_noise=5,
                cycle_ticks=24,
            ),
        )
        line = MachineConfig(
            name="line",
            capacity=30,
            repair_cost=200,
            products=("unit",),
            wear_per_unit={"DAY": 1.0, "NIGHT": 1.6},
        )
        return cls(
            name="simple",
            starting_cash=5000.0,
            running_cost_per_tick=300,
            forecast_horizon=8,
            products=(unit,),
            machines=(line,),
        )
