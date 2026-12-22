"""A plant config's TOML text, generated from a handful of shape settings.

`generate(shape)` writes a config in the format `plant/config.py` reads, so
that another shape of plant needs no code change. The same shape gives the
same bytes: every draw comes from `random.Random(f"{seed}:generate:{name}")`.

How the shape becomes a plant:

- Families `F001`… go to groups `G1`… in contiguous blocks of nearly equal
  size, and machines `M01`… the same way, so each group has its share of both.
- The SKUs are spread evenly over the families; the first families take one
  more each when they don't divide evenly, so the total is exact. With
  `stock_skus`, the families made to stock share that many and the others
  the rest, so that a plant can keep stock of a few fast sellers.
- The `stock_families` families made to stock are spread evenly over the
  family numbers (family i is one when `(i+1)·stock // families` steps up),
  so each group has about its share of them. The others are made to order.
- The plant-wide `orders_per_tick` is shared evenly by the families. With
  `stock_order_share`, the families made to stock share that part of it.
- Each family draws its `unit_cost` (20 to 80), its price (1.6 to 2.2 times
  the unit cost), and its cycle's `swing` (0.2 to 0.4) and `phase` (0 to 23).
  Its other keys take fixed values, as do the machines' keys but `rate`.
- A group's expected work is the sum over its families of `orders_per_tick ×`
  the mean of `qty`, in units a tick. Each of its machines gets the rate
  `ceil(work / (machines × load))`, at least 1, so expected work is at most
  `load` of the group's capacity. Changeovers and breakdowns come on top of
  the work: the more families a group makes, the lower `load` must be for
  its machines to keep up.
- `starting_cash` is 20 ticks of expected materials cost, and
  `running_cost_per_tick` is `running_cost_share` of the expected revenue per
  tick, at list prices, both rounded to whole dollars.
"""

import math
import random
from dataclasses import dataclass, fields
from typing import Any

from digital_factory.plant.config import plain_number

UNIT_COST = (20.0, 80.0)
PRICE_FACTOR = (1.6, 2.2)  # price as a multiple of the unit cost
SWING = (0.2, 0.4)
CYCLE_TICKS = 24
QTY = {"order": [5, 40], "stock": [1, 10]}
CASH_TICKS = 20  # starting cash: this many ticks of expected materials cost

# The keys every generated config, family and machine shares.
PLANT = {"forecast_horizon": 10, "forecast_noise": 0.15}
SKU_SPREAD = {"top_fraction": 0.2, "top_share": 0.8}
HOLDING_COST = 0.2
MADE_TO_ORDER = {
    "rush_share": 0.1,
    "rush_due_in": [3, 6],
    "rush_premium": 1.25,
    "late_penalty": 0.05,
    "cancel_after": 12,
}
MADE_TO_STOCK = {"stock_cover": 6}
MACHINE = {"changeover_ticks": 1, "repair_cost": 300.0, "wear_per_unit": 0.2}
BELOW_HEALTH = 60


@dataclass(frozen=True)
class Shape:
    """The settings a plant config is generated from (the options of make_plant_config.py).

    `load`, `running_cost_share`, `due_in` and `max_probability` have
    defaults; they are settings so that tuning a plant needs no code change.
    A committed config's header holds the settings it was written with.
    """

    name: str
    skus: int
    families: int
    stock_families: int
    groups: int
    machines: int
    orders_per_tick: float  # plant-wide mean arrivals per tick
    load: float = 0.85  # expected work as a share of each group's capacity
    seed: int = 0
    running_cost_share: float = 0.25  # running cost per tick, as a share of expected revenue
    due_in: tuple[int, int] = (12, 30)  # ticks from placing to due, for made-to-order families
    max_probability: float = 0.15  # a machine's chance of breaking down in a tick at 0 health
    stock_skus: int | None = None  # SKUs of the stock families together; None: as the others'
    stock_order_share: float | None = None  # share of the orders for them; None: as the others'

    def __post_init__(self) -> None:
        share = self.stock_order_share
        checks = (
            (bool(self.name), "the name must not be empty"),
            (self.groups >= 1, "there must be at least one group"),
            (self.families >= self.groups, "there must be at least as many families as groups"),
            (self.machines >= self.groups, "there must be at least as many machines as groups"),
            (self.skus >= self.families, "there must be at least as many SKUs as families"),
            (0 <= self.stock_families <= self.families, "stock families must be 0 to families"),
            (self.orders_per_tick > 0, "orders per tick must be more than zero"),
            (0 < self.load <= 1, "the load must be more than zero and at most 1"),
            (self.running_cost_share >= 0, "the running cost share must be zero or more"),
            (1 <= self.due_in[0] <= self.due_in[1], "due_in must be [low, high], 1 <= low <= high"),
            (0 <= self.max_probability <= 1, "the breakdown probability must be 0 to 1"),
            (self._splits(), "stock SKUs and the stock order share need families of both kinds"),
            (self._stock_skus_fit(), "every family must have at least one SKU"),
            (share is None or 0 < share < 1, "the stock order share must be between 0 and 1"),
        )
        for ok, problem in checks:
            if not ok:
                raise ValueError(f"Shape {self.name!r}: {problem}.")

    def _splits(self) -> bool:
        """Whether what is set apart for the stock families leaves none of the two kinds out."""
        apart = self.stock_skus is not None or self.stock_order_share is not None
        return not apart or 0 < self.stock_families < self.families

    def _stock_skus_fit(self) -> bool:
        skus, families = self.stock_skus, self.stock_families
        return skus is None or families <= skus <= self.skus - (self.families - families)

    def command(self) -> str:
        """The options of scripts/make_plant_config.py that give this shape."""
        options = []
        for setting in fields(self):
            value = getattr(self, setting.name)
            if value is None:
                continue
            values = value if isinstance(value, tuple) else (value,)
            text = " ".join(str(plain_number(v) if isinstance(v, float) else v) for v in values)
            options.append(f"--{setting.name.replace('_', '-')} {text}")
        return " ".join(options)


def generate(shape: Shape) -> str:
    """The TOML text of the plant config of this shape; the same shape gives the same text."""
    rng = random.Random(f"{shape.seed}:generate:{shape.name}")
    families = [_family(shape, i, rng) for i in range(shape.families)]
    machines = _machines(shape, families)
    parts = [
        _header(shape),
        _table(None, _plant(shape, families)),
        _table("[orders]", {"source": "synthetic"}),
        *(_table("[[groups]]", {"name": _group(g)}) for g in range(shape.groups)),
        *(_table("[[machines]]", machine) for machine in machines),
        *(_table("[[families]]", family) for family in families),
    ]
    return "\n".join(parts)


def _header(shape: Shape) -> str:
    stock = shape.stock_families
    return (
        f"# The plant {shape.name!r}, written by scripts/make_plant_config.py. To change it, run\n"
        f"# the script again rather than editing this file:\n"
        f"#   venv/bin/python scripts/make_plant_config.py {shape.command()}\n"
        f"# {shape.skus} SKUs in {shape.families} families ({stock} made to stock), "
        f"{shape.machines} machines in {shape.groups} groups, "
        f"about {plain_number(shape.orders_per_tick)} orders a tick.\n"
        "# Money is in dollars; times are in ticks of about an hour.\n"
    )


def _plant(shape: Shape, families: list[dict[str, Any]]) -> dict[str, Any]:
    materials = sum(_units(f) * f["unit_cost"] for f in families)
    revenue = sum(_units(f) * f["price"] for f in families)
    return {
        "name": shape.name,
        "starting_cash": float(round(CASH_TICKS * materials)),
        "running_cost_per_tick": float(round(shape.running_cost_share * revenue)),
        **PLANT,
    }


def _family(shape: Shape, i: int, rng: random.Random) -> dict[str, Any]:
    """Family number i (from 0): its fixed keys, and the numbers it draws."""
    kind = "stock" if _picked(i, shape.stock_families, shape.families) else "order"
    skus, orders_per_tick = _share(shape, i, kind)
    unit_cost = round(rng.uniform(*UNIT_COST), 2)
    price = round(unit_cost * rng.uniform(*PRICE_FACTOR), 2)
    swing = round(rng.uniform(*SWING), 2)
    phase = rng.randint(0, CYCLE_TICKS - 1)
    own = MADE_TO_STOCK if kind == "stock" else {"due_in": list(shape.due_in), **MADE_TO_ORDER}
    return {
        "name": f"F{i + 1:03d}",
        "group": _group(_block(i, shape.groups, shape.families)),
        "kind": kind,
        "skus": skus,
        **SKU_SPREAD,
        "unit_cost": unit_cost,
        "price": price,
        "holding_cost_per_tick": HOLDING_COST,
        "orders_per_tick": round(orders_per_tick, 4),
        "qty": QTY[kind],
        "cycle": {"swing": swing, "ticks": CYCLE_TICKS, "phase": phase},
        **own,
    }


def _share(shape: Shape, i: int, kind: str) -> tuple[int, float]:
    """Family number i's SKUs, and its mean orders a tick."""
    # How many families of this kind there are, and how many of them come before this one.
    stock_before = i * shape.stock_families // shape.families
    count, before = shape.stock_families, stock_before
    if kind == "order":
        count, before = shape.families - count, i - stock_before

    skus, orders = _even(shape.skus, shape.families, i), shape.orders_per_tick / shape.families
    if shape.stock_skus is not None:
        total = shape.stock_skus if kind == "stock" else shape.skus - shape.stock_skus
        skus = _even(total, count, before)
    if shape.stock_order_share is not None:
        share = shape.stock_order_share if kind == "stock" else 1 - shape.stock_order_share
        orders = shape.orders_per_tick * share / count
    return skus, orders


def _machines(shape: Shape, families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The machines, each with the rate that puts its group's expected work at `load`."""
    groups = [_group(_block(j, shape.groups, shape.machines)) for j in range(shape.machines)]
    work = {group: 0.0 for group in groups}
    for family in families:
        work[family["group"]] += _units(family)
    rates = {g: max(1, math.ceil(work[g] / (groups.count(g) * shape.load))) for g in work}
    breakdown = {"below_health": BELOW_HEALTH, "max_probability": shape.max_probability}
    return [
        {
            "name": f"M{j + 1:02d}",
            "group": group,
            "rate": rates[group],
            **MACHINE,
            "breakdown": breakdown,
        }
        for j, group in enumerate(groups)
    ]


def _units(family: dict[str, Any]) -> float:
    """A family's expected units ordered per tick: its mean arrivals times the mean quantity."""
    low, high = family["qty"]
    return family["orders_per_tick"] * (low + high) / 2


def _even(total: int, parts: int, i: int) -> int:
    """Part i of `total` in `parts` nearly equal parts, the first ones larger: they add up to it."""
    return total // parts + (1 if i < total % parts else 0)


def _group(index: int) -> str:
    return f"G{index + 1}"


def _block(i: int, blocks: int, count: int) -> int:
    """Which of `blocks` contiguous blocks of nearly equal size item i of `count` is in."""
    return i * blocks // count


def _picked(i: int, chosen: int, count: int) -> bool:
    """Whether item i is one of `chosen` of `count` items spread evenly: exactly `chosen` are."""
    return (i + 1) * chosen // count > i * chosen // count


def _table(header: str | None, values: dict[str, Any]) -> str:
    lines = [header] if header else []
    lines += [f"{key} = {_value(value)}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def _value(value: Any) -> str:
    """A value in TOML: a string in quotes, a list, an inline table, or a number."""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, list | tuple):
        return f"[{', '.join(_value(v) for v in value)}]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_value(v)}" for k, v in value.items()) + " }"
    return repr(value)
