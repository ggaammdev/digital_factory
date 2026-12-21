"""The numbers that define a plant: its products, its machines and its costs.

A config is plain, frozen data, read from a TOML file by `load`; its fields
carry the names of the file's keys. It holds lists of products and machines:
each product has its own costs, job duration and market, each machine its
own capacity, wear, repair cost, changeover time and the products it makes.
`configs/simple.toml` is the simple plant: one product, `unit`, made on one
machine, `line`.

Its `[demand]` table says where demand comes from: "synthetic", each
product's own cycle and noise, or "csv", a file replayed tick by tick (see
`plant/demand.py`), whose path is relative to the config file.

An optional `[limits]` table caps the agent's write-back path (see
`LimitsConfig`). A config file may start with `extends = "<file>"`, a path
relative to it: it then takes every top-level key of that file, a table or
list of tables as a whole, except those it sets itself, which replace them.
Only one level: the file it extends can't extend another.
"""

import math
import os
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# The simple plant, in the repository's configs/ folder.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "simple.toml"

SHIFTS = ("DAY", "NIGHT")
DEMAND_SOURCES = ("synthetic", "csv")

# The kinds of action a plant accepts (their arguments are in `plant/interface.py`).
ACTION_KINDS = ("start_job", "cancel_job", "repair_machine", "change_shift")


class ConfigError(ValueError):
    """A plant config that can't be used: it names the file and the key at fault."""


@dataclass(frozen=True)
class DemandConfig:
    """A product's market: a daily cycle of demand and price, plus noise.

    Demand is `base` units per tick, raised or lowered by up to `swing` over
    the cycle, plus a whole number of units between `-noise` and `noise`.
    The price moves with demand the same way, around `base_price`. `phase`
    shifts the cycle that many ticks later.
    """

    base: int
    swing: int
    noise: int
    base_price: float
    price_swing: float
    price_noise: float
    cycle_ticks: int
    phase: int


@dataclass(frozen=True)
class ProductConfig:
    name: str
    unit_cost: float  # $ of materials per unit, paid when a job starts
    job_duration: int  # ticks from starting a job to its finished units
    holding_cost_per_tick: float  # $ per unsold unit in stock, per tick
    demand: DemandConfig


@dataclass(frozen=True)
class BreakdownConfig:
    """When a machine may break down: below `below_health`, more likely the lower its health.

    A machine whose health is below `below_health` breaks down in a tick with
    the chance `max_probability × (below_health − health) / below_health`:
    none at the threshold, `max_probability` at 0 health. Zero in either
    number means the machine never breaks down.
    """

    below_health: float
    max_probability: float

    @property
    def possible(self) -> bool:
        """Whether the machine can break down at all."""
        return self.below_health > 0 and self.max_probability > 0

    def chance(self, health: float) -> float:
        """The chance that a machine at `health` breaks down in a tick."""
        if not self.possible or health >= self.below_health:
            return 0.0
        return self.max_probability * (self.below_health - max(health, 0.0)) / self.below_health


@dataclass(frozen=True)
class MachineConfig:
    name: str
    capacity: int  # units the machine can have in production at once
    repair_cost: float  # $ per repair, back to 100% health
    products: tuple[str, ...]  # the products it can make
    changeover_ticks: int  # extra ticks for a job of another product than its last
    wear_per_unit: dict[str, float]  # health lost per unit started, by shift
    breakdown: BreakdownConfig


@dataclass(frozen=True)
class ForecastNoise:
    """The most a forecast of replayed demand is off, either way: units and $ of price."""

    demand: int
    price: float


@dataclass(frozen=True)
class DemandSourceConfig:
    """Where demand comes from.

    "synthetic" is each product's own cycle and noise, and has no other key.
    "csv" replays the file at `path` (absolute once loaded), and its forecast
    adds up to `forecast_noise` to the file's later rows.
    """

    source: str
    path: Path | None = None
    forecast_noise: ForecastNoise | None = None


@dataclass(frozen=True)
class LimitsConfig:
    """Write-back limits: caps on the actions the agent sends the plant, each optional.

    In each tick the agent may start at most `max_units_started_per_tick`
    units, across its jobs, and spend at most `max_spend_per_tick` dollars on
    what the plant charges for its actions (a job's materials, a repair), and
    it may send only the kinds of action in `allowed_actions`. None means no
    limit. Only the agent is limited: the benchmark rules, in every role,
    stand for the plant's existing control logic.
    """

    max_units_started_per_tick: int | None = None
    max_spend_per_tick: float | None = None
    allowed_actions: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PlantConfig:
    name: str
    starting_cash: float
    running_cost_per_tick: float  # $ for wages, power and rent, busy or idle
    forecast_horizon: int  # ticks covered by the market forecast
    products: tuple[ProductConfig, ...]
    machines: tuple[MachineConfig, ...]
    demand: DemandSourceConfig
    limits: LimitsConfig = field(default_factory=LimitsConfig)  # none by default

    @property
    def one_of_each(self) -> bool:
        """Whether the plant has one product and one machine, as the simple plant does.

        Such a plant is described without naming either: its tools take no
        product or machine, and its status, financials and rules speak of
        "the line" and "the machine".
        """
        return len(self.products) == 1 and len(self.machines) == 1

    @property
    def breakdowns(self) -> bool:
        """Whether any of the plant's machines can break down."""
        return any(machine.breakdown.possible for machine in self.machines)

    @property
    def limited(self) -> bool:
        """Whether the agent's write-back path has any limit."""
        return self.limits != LimitsConfig()


def plain_number(value: float) -> int | float:
    """A number as people write it: 200.0 as 200, 202.5 as it is.

    TOML gives amounts as floats; the plant states whole ones without ".0"
    ("Cost: $200"), in its messages and in what the tools report.
    """
    return int(value) if float(value).is_integer() else value


def dollars(amount: float) -> str:
    """An amount of money in words: '$200', '$202.5', to the cent."""
    return f"${plain_number(round(amount, 2))}"


def plural(number: float, noun: str) -> str:
    """A number of things in words: '1 tick', '5 ticks', '1.6 health points'."""
    return f"{plain_number(number)} {noun}{'' if number == 1 else 's'}"


def names(items: Iterable[str]) -> str:
    """Names in words: 'A', 'A and B', 'A, B and C'."""
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def load(path: str | os.PathLike[str]) -> PlantConfig:
    """Read a plant config from a TOML file.

    Raises ConfigError, naming the file and the key, for a file that can't be
    read or isn't TOML, an unknown or missing key, or a bad value: numbers
    must be positive, except those for which zero means none (noise, swings,
    phase, changeover and breakdowns); a breakdown's health threshold is at
    most 100 and its chance at most 1. Every product must be made on some
    machine, and the limits may allow only known kinds of action.

    A config that `extends` another is merged with it (see the module's
    docstring); the one it extends must be a complete config of its own.
    """
    try:
        data = _toml(Path(path))
        folder = Path(path).parent
        if "extends" in data:
            data, folder = _extended(data, folder)
        return _plant(data, folder)
    except (OSError, tomllib.TOMLDecodeError, ConfigError) as error:
        raise ConfigError(f"{path}: {_reason(error)}") from error


def _toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _reason(error: Exception) -> str:
    """What went wrong, in words: an OSError's own words, or the error's message."""
    return error.strerror if isinstance(error, OSError) and error.strerror else str(error)


def _extended(data: dict[str, Any], folder: Path) -> tuple[dict[str, Any], Path]:
    """A config that extends another, merged with it, and the folder its [demand] path is
    relative to: the folder of the file that sets the [demand] table.

    The merged config has every top-level key of the config extended, except
    those the extending one sets: its own replace them whole.
    """
    extends = data["extends"]
    if not _is_name(extends):
        raise ConfigError(f"'extends' must be a config file's path in quotes, not {extends!r}.")
    path = folder / extends
    try:
        parent = _toml(path)
        if "extends" in parent:
            raise ConfigError("It extends another config, and only one level is allowed.")
        _plant(parent, path.parent)  # a complete config of its own
    except (OSError, tomllib.TOMLDecodeError, ConfigError) as error:
        raise ConfigError(f"'extends' = {extends!r}: {_reason(error)}") from error
    own = {key: value for key, value in data.items() if key != "extends"}
    return {**parent, **own}, folder if "demand" in own else path.parent


def _keys(shape: type) -> tuple[str, ...]:
    """The keys of a config table: the field names of its dataclass."""
    return tuple(f.name for f in fields(shape))


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_number(value: Any) -> bool:
    """A finite int or float (TOML's true and false are not numbers)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


class _Table:
    """A TOML table being read: it has exactly the expected keys, and hands out checked values.

    Each of `keys` must be there, except those in `optional`, and no other key may be.
    """

    def __init__(
        self, data: Any, where: str, keys: Iterable[str], optional: Iterable[str] = ()
    ) -> None:
        self.where = where
        if not isinstance(data, dict):
            raise ConfigError(f"{where!r} must be a table.")
        keys, optional = tuple(keys), tuple(optional)
        for key in data:
            if key not in keys:
                raise ConfigError(f"Unknown key {self.name(key)!r}.")
        for key in keys:
            if key not in data and key not in optional:
                raise ConfigError(f"Missing key {self.name(key)!r}.")
        self.data = data

    def name(self, key: str) -> str:
        """The key's full name, such as 'machines[0].capacity'."""
        return f"{self.where}.{key}" if self.where else key

    def number(self, key: str, zero: bool = False, most: float | None = None) -> float:
        """A positive number (or zero, if `zero`), at most `most` if given, as a float."""
        value = self.data[key]
        if not _is_number(value):
            raise ConfigError(f"{self.name(key)!r} must be a number, not {value!r}.")
        if value < 0 or (value == 0 and not zero):
            least = "zero or more" if zero else "more than zero"
            raise ConfigError(f"{self.name(key)!r} must be {least}, not {value!r}.")
        if most is not None and value > most:
            raise ConfigError(
                f"{self.name(key)!r} must be at most {plain_number(most)}, not {value!r}."
            )
        return float(value)

    def whole(self, key: str, zero: bool = False) -> int:
        """A positive whole number (or zero, if `zero`)."""
        value = self.data[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{self.name(key)!r} must be a whole number, not {value!r}.")
        return int(self.number(key, zero))

    def text(self, key: str) -> str:
        value = self.data[key]
        if not _is_name(value):
            raise ConfigError(f"{self.name(key)!r} must be a name in quotes, not {value!r}.")
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        """A non-empty list of names."""
        values = self.data[key]
        if not isinstance(values, list) or not values or not all(_is_name(v) for v in values):
            raise ConfigError(f"{self.name(key)!r} must be a list of names, not {values!r}.")
        return tuple(values)

    def table(self, key: str, keys: Iterable[str]) -> "_Table":
        return _Table(self.data[key], self.name(key), keys)

    def tables(self, key: str, keys: Iterable[str]) -> list["_Table"]:
        """A non-empty array of tables, such as [[products]]."""
        items = self.data[key]
        if not isinstance(items, list) or not items:
            raise ConfigError(f"{self.name(key)!r} must hold at least one [[{key}]] table.")
        return [_Table(item, f"{self.name(key)}[{i}]", keys) for i, item in enumerate(items)]


def _plant(data: dict[str, Any], folder: Path) -> PlantConfig:
    table = _Table(data, "", _keys(PlantConfig), optional=("limits",))
    products = tuple(_product(t) for t in table.tables("products", _keys(ProductConfig)))
    names = _unique_names(products, "products")
    machines = tuple(_machine(t, names) for t in table.tables("machines", _keys(MachineConfig)))
    _unique_names(machines, "machines")
    _check_made(names, machines)
    return PlantConfig(
        name=table.text("name"),
        starting_cash=table.number("starting_cash"),
        running_cost_per_tick=table.number("running_cost_per_tick"),
        forecast_horizon=table.whole("forecast_horizon"),
        products=products,
        machines=machines,
        demand=_demand_source(table.data["demand"], table.name("demand"), folder),
        limits=_limits(table) if "limits" in table.data else LimitsConfig(),
    )


def _unique_names(items: Iterable[ProductConfig | MachineConfig], kind: str) -> list[str]:
    names = [item.name for item in items]
    for name in names:
        if names.count(name) > 1:
            raise ConfigError(f"Two of the {kind} are named {name!r}.")
    return names


def _check_made(products: list[str], machines: tuple[MachineConfig, ...]) -> None:
    """Every product is made on some machine: a product none makes could never be produced."""
    for product in products:
        if not any(product in machine.products for machine in machines):
            raise ConfigError(
                f"No machine makes the product {product!r}: list it in a machine's products."
            )


def _product(table: _Table) -> ProductConfig:
    return ProductConfig(
        name=table.text("name"),
        unit_cost=table.number("unit_cost"),
        job_duration=table.whole("job_duration"),
        holding_cost_per_tick=table.number("holding_cost_per_tick"),
        demand=_market(table.table("demand", _keys(DemandConfig))),
    )


def _market(table: _Table) -> DemandConfig:
    return DemandConfig(
        base=table.whole("base"),
        swing=table.whole("swing", zero=True),
        noise=table.whole("noise", zero=True),
        base_price=table.number("base_price"),
        price_swing=table.number("price_swing", zero=True),
        price_noise=table.number("price_noise", zero=True),
        cycle_ticks=table.whole("cycle_ticks"),
        phase=table.whole("phase", zero=True),
    )


def _machine(table: _Table, products: list[str]) -> MachineConfig:
    makes = table.texts("products")
    for product in makes:
        if product not in products:
            raise ConfigError(f"{table.name('products')!r} names an unknown product {product!r}.")
    wear = table.table("wear_per_unit", SHIFTS)
    breakdown = table.table("breakdown", _keys(BreakdownConfig))
    return MachineConfig(
        name=table.text("name"),
        capacity=table.whole("capacity"),
        repair_cost=table.number("repair_cost"),
        products=makes,
        changeover_ticks=table.whole("changeover_ticks", zero=True),
        wear_per_unit={shift: wear.number(shift) for shift in SHIFTS},
        breakdown=BreakdownConfig(
            below_health=breakdown.number("below_health", zero=True, most=100),
            max_probability=breakdown.number("max_probability", zero=True, most=1),
        ),
    )


def _limits(plant: _Table) -> LimitsConfig:
    """The [limits] table: each limit optional and positive, its actions known kinds."""
    keys = _keys(LimitsConfig)
    table = _Table(plant.data["limits"], plant.name("limits"), keys, optional=keys)
    given = table.data
    allowed = table.texts("allowed_actions") if "allowed_actions" in given else None
    for kind in allowed or ():
        if kind not in ACTION_KINDS:
            raise ConfigError(
                f"{table.name('allowed_actions')!r} names an unknown action {kind!r}: "
                f"the actions are {names(ACTION_KINDS)}."
            )
    units, spend = "max_units_started_per_tick", "max_spend_per_tick"
    return LimitsConfig(
        max_units_started_per_tick=table.whole(units) if units in given else None,
        max_spend_per_tick=table.number(spend) if spend in given else None,
        allowed_actions=allowed,
    )


def _demand_source(data: Any, where: str, folder: Path) -> DemandSourceConfig:
    """The [demand] table: `source` alone, or for "csv" also `path` and `forecast_noise`."""
    csv = isinstance(data, dict) and data.get("source") == "csv"
    table = _Table(data, where, _keys(DemandSourceConfig) if csv else ("source",))
    source = table.text("source")
    if source not in DEMAND_SOURCES:
        raise ConfigError(
            f"{table.name('source')!r} must be one of {DEMAND_SOURCES}, not {source!r}."
        )
    if not csv:
        return DemandSourceConfig(source=source)
    path = (folder / table.text("path")).resolve()
    if not path.is_file():
        raise ConfigError(f"{table.name('path')!r} names no file: {path}")
    noise = table.table("forecast_noise", _keys(ForecastNoise))
    return DemandSourceConfig(
        source=source,
        path=path,
        forecast_noise=ForecastNoise(
            demand=noise.whole("demand", zero=True),
            price=noise.number("price", zero=True),
        ),
    )
