"""The numbers that define an order-driven plant: its families of SKUs, machine groups and costs.

A config is plain, frozen data, read from a TOML file by `load`; its fields
carry the names of the file's keys.

- `[[groups]]`: the machine groups. Each family belongs to one group, and any
  machine of the group can make any of the family's SKUs.
- `[[machines]]`: each machine's group, rate (units made per tick),
  changeover, wear and breakdowns.
- `[[families]]`: each product family's SKUs, kind (`stock`: made to stock,
  `order`: made to order), costs, price and orders. A family's SKUs share all
  of its numbers. They are named `<family>-<nnn>` from `001`, so the config
  holds a count of SKUs per family, never one line per SKU.
- `[orders]`: where orders come from: "synthetic", drawn from each family's
  numbers, or "csv", an order history replayed (see `plant/orders.py`), whose
  `path` is relative to the config file.
- `[limits]`, optional: the write-back limits on Claude's changes (see
  `LimitsConfig`).
- `trained_planner`, optional: the name of the policy file the RL planner uses
  for this plant (`policies/policy_files.py`), a plain name without a path.
  Without it, the file is named after the config.
- `stock_cover`, optional: one stock cover for the whole plant, in ticks of
  expected demand, a whole number from 0. It replaces the `stock_cover` of
  every family made to stock as the file is read, so the config has no field
  of its own for it. `with_cover` does the same to a config already read.

A config file may start with `extends = "<file>"`, a path relative to it: it
then takes every top-level key of that file, a table or list of tables as a
whole, except those it sets itself, which replace them. Only one level: the
file it extends can't extend another.

`plant/generate.py` writes a config from a handful of shape settings;
`configs/small.toml` and `configs/large.toml` were written by it.
"""

import math
import os
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Any

# The small plant, in the repository's configs/ folder.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "small.toml"

ORDER_SOURCES = ("synthetic", "csv")
FAMILY_KINDS = ("stock", "order")

# The kinds of action a plant accepts (their arguments are in `plant/interface.py`).
ACTION_KINDS = ("queue_job", "cancel_job", "move_job", "hold_job", "release_job", "repair_machine")
# The changes Claude may make, in the chat or in a review: four plant actions and the planner's
# stock cover. A config's write-back limits may allow only some of them.
CHANGE_KINDS = ("move_job", "hold_job", "release_job", "repair_machine", "set_stock_cover")

# A family's keys for one kind only: made to order, and made to stock.
ORDER_KEYS = ("due_in", "rush_share", "rush_due_in", "rush_premium", "late_penalty", "cancel_after")
STOCK_KEYS = ("stock_cover",)

# How the name of a plant's config at another stock cover ends (`with_cover`).
_COVER_NAME = re.compile(r"_cover[0-9]+$")

# Leeway for a share of SKUs that floating point puts a hair above a whole number.
_ROUNDING = 1e-9


class ConfigError(ValueError):
    """A plant config that can't be used: it names the file and the key at fault."""


@dataclass(frozen=True)
class GroupConfig:
    name: str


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
    group: str  # the machine group it belongs to
    rate: int  # units made per tick
    changeover_ticks: int  # ticks before a job of another family than its last
    repair_cost: float  # $ per repair, back to 100 health
    wear_per_unit: float  # health points lost per unit made
    breakdown: BreakdownConfig


@dataclass(frozen=True)
class CycleConfig:
    """A family's daily cycle of orders: the mean rises and falls by `swing` of itself.

    The mean at a tick is `orders_per_tick × (1 + swing × sin(2π × (tick − phase) / ticks))`.
    """

    swing: float
    ticks: int
    phase: int


@dataclass(frozen=True)
class FamilyConfig:
    """A product family: SKUs that share its costs, price, orders and machine group.

    The first `top_skus` SKUs share `top_share` of its orders evenly, the
    others the rest. The keys after `cycle` belong to one kind each: those in
    ORDER_KEYS to kind "order" (None for "stock"), `stock_cover` to kind
    "stock" (None for "order").
    """

    name: str
    group: str
    kind: str  # "stock" (made to stock) or "order" (made to order)
    skus: int  # how many SKUs: <name>-001 to <name>-<skus>
    top_fraction: float  # this share of its SKUs ...
    top_share: float  # ... takes this share of its orders
    unit_cost: float  # $ of materials per unit, paid when a job starts
    price: float  # $ per unit shipped
    holding_cost_per_tick: float  # $ per unit in stock, per tick
    orders_per_tick: float  # mean arrivals
    qty: tuple[int, int]  # units per order, drawn evenly from this range
    cycle: CycleConfig
    due_in: tuple[int, int] | None = None  # ticks from placing to due
    rush_share: float | None = None  # the share of orders that are rush orders
    rush_due_in: tuple[int, int] | None = None
    rush_premium: float | None = None  # a rush order's price, as a multiple of the price
    late_penalty: float | None = None  # share of the order's revenue lost per tick late
    cancel_after: int | None = None  # ticks late at which an open order is cancelled
    stock_cover: int | None = None  # ticks of expected demand the planner keeps in stock

    @property
    def top_skus(self) -> int:
        """How many of its SKUs take `top_share` of its orders: `ceil(top_fraction × skus)`."""
        return min(self.skus, math.ceil(self.top_fraction * self.skus - _ROUNDING))


@dataclass(frozen=True)
class OrdersConfig:
    """Where orders come from: "synthetic", or "csv" with the history's `path` (absolute)."""

    source: str
    path: Path | None = None


@dataclass(frozen=True)
class LimitsConfig:
    """Write-back limits: caps on the changes Claude makes, in the chat or in a review,
    each optional.

    In each tick Claude may make at most `max_changes_per_tick` accepted
    changes, spend at most `max_spend_per_tick` dollars on repairs, and make
    only the kinds of change in `allowed_actions` (of CHANGE_KINDS). None
    means no limit. The planner is not limited.
    """

    max_changes_per_tick: int | None = None
    max_spend_per_tick: float | None = None
    allowed_actions: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PlantConfig:
    name: str
    starting_cash: float
    running_cost_per_tick: float  # $ for wages, power and rent, busy or idle
    forecast_horizon: int  # ticks the forecast covers
    forecast_noise: float  # the forecast is off by up to this share
    orders: OrdersConfig
    groups: tuple[GroupConfig, ...]
    machines: tuple[MachineConfig, ...]
    families: tuple[FamilyConfig, ...]
    limits: LimitsConfig = field(default_factory=LimitsConfig)  # none by default
    trained_planner: str | None = None  # see `policy_name`

    @property
    def policy_name(self) -> str:
        """The name of the plant's policy file: `trained_planner`, or else the config's name."""
        return self.trained_planner or self.name

    @property
    def sku_count(self) -> int:
        """How many SKUs the plant has, over all its families."""
        return sum(family.skus for family in self.families)

    @property
    def breakdowns(self) -> bool:
        """Whether any of the plant's machines can break down."""
        return any(machine.breakdown.possible for machine in self.machines)

    @property
    def limited(self) -> bool:
        """Whether Claude's write-back path has any limit."""
        return self.limits != LimitsConfig()

    def family(self, name: str) -> FamilyConfig:
        """The family named `name`; KeyError if there is none."""
        try:
            return self._families[name]
        except KeyError:
            raise KeyError(f"No family is named {name!r}.") from None

    def has_sku(self, sku: str) -> bool:
        """Whether the plant has the SKU `sku`."""
        return self._family_of(sku) is not None

    def family_of(self, sku: str) -> FamilyConfig:
        """The family of the SKU `sku`, from its name; KeyError if the plant has no such SKU."""
        family = self._family_of(sku)
        if family is None:
            raise KeyError(f"No SKU is named {sku!r}.")
        return family

    def skus(self, family: str) -> tuple[str, ...]:
        """The names of the family's SKUs, in order: `<family>-001` and on."""
        return tuple(sku_name(family, index) for index in range(1, self.family(family).skus + 1))

    def sku_share(self, sku: str) -> float:
        """The SKU's share of its family's orders.

        The first `top_skus` SKUs share `top_share` evenly and the others the
        rest; when all of a family's SKUs are top SKUs, they share all of it.
        """
        family = self.family_of(sku)
        top, index = family.top_skus, _sku_index(sku)
        if top == family.skus:
            return 1 / family.skus
        if index <= top:
            return family.top_share / top
        return (1 - family.top_share) / (family.skus - top)

    def machines_of(self, group: str) -> tuple[MachineConfig, ...]:
        """The machines of the group, in config order; none for an unknown group."""
        return self._machines_by_group.get(group, ())

    def _family_of(self, sku: str) -> FamilyConfig | None:
        """The SKU's family, or None: its name is `<family>-<nnn>`, nnn from 001 to its count."""
        name, _, number = sku.rpartition("-")
        family = self._families.get(name)
        if family is None or not number.isdigit():
            return None
        index = int(number)
        return family if 1 <= index <= family.skus and sku == sku_name(name, index) else None

    @cached_property
    def _families(self) -> dict[str, FamilyConfig]:
        return {family.name: family for family in self.families}

    @cached_property
    def _machines_by_group(self) -> dict[str, tuple[MachineConfig, ...]]:
        by_group: dict[str, list[MachineConfig]] = {}
        for machine in self.machines:
            by_group.setdefault(machine.group, []).append(machine)
        return {group: tuple(machines) for group, machines in by_group.items()}


def sku_name(family: str, index: int) -> str:
    """The name of a family's SKU number `index` (from 1): 'F001-007'."""
    return f"{family}-{index:03d}"


def _sku_index(sku: str) -> int:
    return int(sku.rpartition("-")[2])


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
    must be positive, except those for which zero means none; shares are at
    most 1; ranges are two whole numbers, the first not above the second.
    Every machine and family names a known group, every family's group has a
    machine, a family has only the keys of its kind, and the limits may allow
    only Claude's kinds of change.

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


def with_cover(config: PlantConfig, ticks: int) -> PlantConfig:
    """The same plant with `ticks` as the stock cover of every family made to stock.

    It is named `<name>_cover<ticks>` and keeps the plant's policy, so it equals
    what `load` reads from a file that extends this config's and sets those
    two and `stock_cover`. Raises ConfigError if `ticks` is negative, if the
    plant makes nothing to stock, or if the config has a cover in its name
    already.
    """
    if has_cover_name(config.name):
        raise ConfigError(
            f"The config {config.name!r} already has a stock cover in its name: "
            "start from the config without one."
        )
    if ticks < 0:
        raise ConfigError(f"The stock cover must be zero or more, not {ticks}.")
    return replace(
        config,
        name=f"{config.name}_cover{ticks}",
        families=_at_cover(config.families, ticks),
        trained_planner=config.policy_name,
    )


def has_cover_name(name: str) -> bool:
    """Whether a config's name says its stock cover, as `with_cover` names it."""
    return _COVER_NAME.search(name) is not None


def _at_cover(families: tuple[FamilyConfig, ...], ticks: int) -> tuple[FamilyConfig, ...]:
    """The families, with `ticks` as the stock cover of each one made to stock."""
    if all(family.kind != "stock" for family in families):
        raise ConfigError("'stock_cover' is for families made to stock, and the plant has none.")
    return tuple(
        replace(family, stock_cover=ticks) if family.kind == "stock" else family
        for family in families
    )


def _toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _reason(error: Exception) -> str:
    """What went wrong, in words: an OSError's own words, or the error's message."""
    return error.strerror if isinstance(error, OSError) and error.strerror else str(error)


def _extended(data: dict[str, Any], folder: Path) -> tuple[dict[str, Any], Path]:
    """A config that extends another, merged with it, and the folder its [orders] path is
    relative to: the folder of the file that sets the [orders] table.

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
    return {**parent, **own}, folder if "orders" in own else path.parent


def _keys(shape: type) -> tuple[str, ...]:
    """The keys of a config table: the field names of its dataclass."""
    return tuple(f.name for f in fields(shape))


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_number(value: Any) -> bool:
    """A finite int or float (TOML's true and false are not numbers)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class _Table:
    """A TOML table being read: it has exactly the expected keys, and hands out checked values.

    Each of `keys` must be there, except those in `optional`, and no other key may be.
    """

    def __init__(
        self, data: Any, where: str, keys: Iterable[str], optional: Iterable[str] = ()
    ) -> None:
        self.where = where
        _check_table(data, where)
        keys, optional = tuple(keys), tuple(optional)
        for key in data:
            if key not in keys:
                raise ConfigError(f"Unknown key {self.name(key)!r}.")
        for key in keys:
            if key not in data and key not in optional:
                raise ConfigError(f"Missing key {self.name(key)!r}.")
        self.data = data

    def name(self, key: str) -> str:
        """The key's full name, such as 'machines[0].rate'."""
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

    def share(self, key: str, zero: bool = False) -> float:
        """A share: more than zero (or zero, if `zero`), at most 1."""
        return self.number(key, zero, most=1)

    def whole(self, key: str, zero: bool = False) -> int:
        """A positive whole number (or zero, if `zero`)."""
        value = self.data[key]
        if not _is_whole(value):
            raise ConfigError(f"{self.name(key)!r} must be a whole number, not {value!r}.")
        return int(self.number(key, zero))

    def span(self, key: str) -> tuple[int, int]:
        """A range: two positive whole numbers [low, high], low not above high."""
        value = self.data[key]
        if not (isinstance(value, list) and len(value) == 2 and all(map(_is_whole, value))):
            raise ConfigError(
                f"{self.name(key)!r} must be two whole numbers, [low, high], not {value!r}."
            )
        low, high = value
        if low < 1:
            raise ConfigError(f"{self.name(key)!r} must start above zero, not {value!r}.")
        if low > high:
            raise ConfigError(f"{self.name(key)!r} starts above where it ends: {value!r}.")
        return low, high

    def text(self, key: str) -> str:
        value = self.data[key]
        if not _is_name(value):
            raise ConfigError(f"{self.name(key)!r} must be a name in quotes, not {value!r}.")
        return value

    def choice(self, key: str, options: tuple[str, ...]) -> str:
        """A name that is one of `options`."""
        value = self.text(key)
        if value not in options:
            raise ConfigError(f"{self.name(key)!r} must be one of {options}, not {value!r}.")
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        """A non-empty list of names."""
        values = self.data[key]
        if not isinstance(values, list) or not values or not all(_is_name(v) for v in values):
            raise ConfigError(f"{self.name(key)!r} must be a list of names, not {values!r}.")
        return tuple(values)

    def table(self, key: str, keys: Iterable[str]) -> "_Table":
        return _Table(self.data[key], self.name(key), keys)

    def items(self, key: str) -> list[tuple[Any, str]]:
        """A non-empty array of tables, such as [[machines]]: each table's data and name."""
        items = self.data[key]
        if not isinstance(items, list) or not items:
            raise ConfigError(f"{self.name(key)!r} must hold at least one [[{key}]] table.")
        return [(item, f"{self.name(key)}[{i}]") for i, item in enumerate(items)]


def _check_table(data: Any, where: str) -> None:
    if not isinstance(data, dict):
        raise ConfigError(f"{where!r} must be a table.")


def _plant(data: dict[str, Any], folder: Path) -> PlantConfig:
    optional = ("limits", "trained_planner", "stock_cover")
    table = _Table(data, "", (*_keys(PlantConfig), "stock_cover"), optional)
    groups = tuple(
        GroupConfig(name=_Table(item, where, _keys(GroupConfig)).text("name"))
        for item, where in table.items("groups")
    )
    known = _unique_names(groups, "groups")
    machines = tuple(
        _machine(_Table(i, w, _keys(MachineConfig))) for i, w in table.items("machines")
    )
    families = tuple(_family(item, where) for item, where in table.items("families"))
    _unique_names(machines, "machines")
    _unique_names(families, "families")
    _check_groups(known, machines, families)
    if "stock_cover" in table.data:
        families = _at_cover(families, table.whole("stock_cover", zero=True))
    return PlantConfig(
        name=table.text("name"),
        starting_cash=table.number("starting_cash"),
        running_cost_per_tick=table.number("running_cost_per_tick", zero=True),
        forecast_horizon=table.whole("forecast_horizon"),
        forecast_noise=table.share("forecast_noise", zero=True),
        orders=_orders(table.data["orders"], table.name("orders"), folder),
        groups=groups,
        machines=machines,
        families=families,
        limits=_limits(table) if "limits" in table.data else LimitsConfig(),
        trained_planner=_file_name(table, "trained_planner"),
    )


def _file_name(table: _Table, key: str) -> str | None:
    """An optional key that names a file without its path or ending."""
    if key not in table.data:
        return None
    value = table.text(key)
    if not re.fullmatch(r"[\w-]+", value):
        raise ConfigError(
            f"{table.name(key)!r} must be a plain name of letters, digits, '_' and '-', "
            f"not {value!r}."
        )
    return value


def _unique_names(items: Iterable[Any], kind: str) -> set[str]:
    seen: set[str] = set()
    for item in items:
        if item.name in seen:
            raise ConfigError(f"Two of the {kind} are named {item.name!r}.")
        seen.add(item.name)
    return seen


def _check_groups(
    groups: set[str], machines: tuple[MachineConfig, ...], families: tuple[FamilyConfig, ...]
) -> None:
    """Every machine and family names a known group, and every family's group has a machine."""
    for kind, items in (("machines", machines), ("families", families)):
        for i, item in enumerate(items):
            if item.group not in groups:
                raise ConfigError(f"'{kind}[{i}].group' names an unknown group {item.group!r}.")
    equipped = {machine.group for machine in machines}
    for i, family in enumerate(families):
        if family.group not in equipped:
            raise ConfigError(
                f"'families[{i}].group' names the group {family.group!r}, which has no machine: "
                "no machine could make the family."
            )


def _machine(table: _Table) -> MachineConfig:
    breakdown = table.table("breakdown", _keys(BreakdownConfig))
    return MachineConfig(
        name=table.text("name"),
        group=table.text("group"),
        rate=table.whole("rate"),
        changeover_ticks=table.whole("changeover_ticks", zero=True),
        repair_cost=table.number("repair_cost", zero=True),
        wear_per_unit=table.number("wear_per_unit", zero=True),
        breakdown=BreakdownConfig(
            below_health=breakdown.number("below_health", zero=True, most=100),
            max_probability=breakdown.share("max_probability", zero=True),
        ),
    )


def _family(data: Any, where: str) -> FamilyConfig:
    """A [[families]] table: the keys every family has, and those of its kind only."""
    kind = _kind(data, where)
    own, other, other_kind = (
        (ORDER_KEYS, STOCK_KEYS, "stock") if kind == "order" else (STOCK_KEYS, ORDER_KEYS, "order")
    )
    for key in other:
        if key in data:
            raise ConfigError(
                f"'{where}.{key}' is only for a family of kind {other_kind!r}, "
                f"and this one is of kind {kind!r}."
            )
    common = tuple(key for key in _keys(FamilyConfig) if key not in ORDER_KEYS + STOCK_KEYS)
    table = _Table(data, where, common + own)
    return FamilyConfig(
        name=table.text("name"),
        group=table.text("group"),
        kind=kind,
        skus=table.whole("skus"),
        top_fraction=table.share("top_fraction"),
        top_share=table.share("top_share"),
        unit_cost=table.number("unit_cost"),
        price=table.number("price"),
        holding_cost_per_tick=table.number("holding_cost_per_tick", zero=True),
        orders_per_tick=table.number("orders_per_tick"),
        qty=table.span("qty"),
        cycle=_cycle(table.table("cycle", _keys(CycleConfig))),
        **(_made_to_order(table) if kind == "order" else _made_to_stock(table)),
    )


def _kind(data: Any, where: str) -> str:
    """A family's kind, read first: it decides which other keys the family has."""
    _check_table(data, where)
    if "kind" not in data:
        raise ConfigError(f"Missing key '{where}.kind'.")
    kind = data["kind"]
    if kind not in FAMILY_KINDS:
        raise ConfigError(f"'{where}.kind' must be one of {FAMILY_KINDS}, not {kind!r}.")
    return kind


def _cycle(table: _Table) -> CycleConfig:
    return CycleConfig(
        swing=table.share("swing", zero=True),
        ticks=table.whole("ticks"),
        phase=table.whole("phase", zero=True),
    )


def _made_to_order(table: _Table) -> dict[str, Any]:
    return {
        "due_in": table.span("due_in"),
        "rush_share": table.share("rush_share", zero=True),
        "rush_due_in": table.span("rush_due_in"),
        "rush_premium": table.number("rush_premium"),
        "late_penalty": table.share("late_penalty", zero=True),
        "cancel_after": table.whole("cancel_after"),
    }


def _made_to_stock(table: _Table) -> dict[str, Any]:
    return {"stock_cover": table.whole("stock_cover", zero=True)}


def _limits(plant: _Table) -> LimitsConfig:
    """The [limits] table: each limit optional and positive, its changes Claude's kinds."""
    keys = _keys(LimitsConfig)
    table = _Table(plant.data["limits"], plant.name("limits"), keys, optional=keys)
    given = table.data
    allowed = table.texts("allowed_actions") if "allowed_actions" in given else None
    for kind in allowed or ():
        if kind not in CHANGE_KINDS:
            raise ConfigError(
                f"{table.name('allowed_actions')!r} names an unknown change {kind!r}: "
                f"the changes are {names(CHANGE_KINDS)}."
            )
    changes, spend = "max_changes_per_tick", "max_spend_per_tick"
    return LimitsConfig(
        max_changes_per_tick=table.whole(changes) if changes in given else None,
        max_spend_per_tick=table.number(spend) if spend in given else None,
        allowed_actions=allowed,
    )


def _orders(data: Any, where: str, folder: Path) -> OrdersConfig:
    """The [orders] table: `source` alone, or for "csv" also `path`."""
    csv = isinstance(data, dict) and data.get("source") == "csv"
    table = _Table(data, where, _keys(OrdersConfig) if csv else ("source",))
    source = table.choice("source", ORDER_SOURCES)
    if not csv:
        return OrdersConfig(source=source)
    path = (folder / table.text("path")).resolve()
    if not path.is_file():
        raise ConfigError(f"{table.name('path')!r} names no file: {path}")
    return OrdersConfig(source=source, path=path)
