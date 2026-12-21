"""Where a plant's orders come from: customer orders arriving tick by tick, and their forecast.

An `OrderSource` gives the orders placed at a tick (`arrivals`) and the
forecast, made at one tick, of the units each product family will be ordered
at a later one (`expected`). A config's `[orders]` table picks one, through
`source`:

- `SyntheticOrders`: each family's orders drawn from its own numbers. The
  number of a family's orders at a tick is a Poisson draw (Knuth's method)
  with the mean `orders_per_tick × (1 + swing × sin(2π × (tick − phase) /
  cycle ticks))`. Each order has one SKU: the family's first `top_skus` SKUs
  take `top_share` of its orders evenly, the others the rest. Its quantity is
  drawn evenly from `qty`. An order of a `stock` family is due at once; one
  of an `order` family is due `due_in` ticks later, or, with the chance
  `rush_share`, it is a rush order, due `rush_due_in` ticks later at
  `rush_premium` times the price. It never ends.
- `CsvOrders`: an order history replayed from a CSV file with the columns
  `tick,sku,qty,due_in,price`, one row per order. A company's own order
  history would connect here.

An order's `price` is the price of one unit, the rush premium included, so
it pays `qty × price` when it ships on time. Orders are named `O<tick>-<n>`:
`n` counts a tick's orders from 1, in the order `arrivals` gives them (the
families in config order for synthetic orders, the file's rows for a replay).

Every random draw comes from a `random.Random` seeded with a string of the
plant's seed, the family and the ticks, so a seed gives the same orders and
the same forecasts whoever asks, however often and in whatever order.
"""

import csv
import math
import os
import random
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from digital_factory.plant.config import FamilyConfig, PlantConfig, plain_number, sku_name

COLUMNS = ("tick", "sku", "qty", "due_in", "price")


class OrderError(ValueError):
    """Orders that can't be used: a bad order history, or a tick past its end."""


@dataclass(frozen=True)
class Order:
    """A customer's order for units of one SKU, wanted by the tick `due_at`."""

    id: str  # O<tick>-<n>
    sku: str
    family: str
    kind: str  # its family's kind: "stock" (due at once) or "order" (due later)
    qty: int  # units ordered
    placed_at: int  # the tick it arrived
    due_at: int  # the tick it is wanted by; `placed_at` for a stock order
    price: float  # $ per unit, the rush premium included
    rush: bool  # a rush order: due sooner, at a premium


class OrderSource(Protocol):
    """The orders a plant receives, and their forecast."""

    last_tick: int | None  # the last tick with known orders; None when they never end

    def arrivals(self, tick: int) -> tuple[Order, ...]:
        """The orders placed at `tick`."""
        ...

    def expected(self, made_at: int, for_tick: int) -> dict[str, float]:
        """The forecast made at `made_at` of the units ordered at `for_tick`: family -> units."""
        ...


class _Line(NamedTuple):
    """An order before it has its id: what a draw or a row of a file gives."""

    family: FamilyConfig
    sku: str
    qty: int
    due_in: int
    price: float
    rush: bool


class SyntheticOrders:
    """Orders drawn from each family's numbers (see the module's docstring). They never end."""

    last_tick: int | None = None

    def __init__(self, config: PlantConfig, seed: int) -> None:
        self.config = config
        self.seed = seed

    def arrivals(self, tick: int) -> tuple[Order, ...]:
        """The orders placed at `tick`: each family's draws, the families in config order."""
        return _orders(tick, (line for f in self.config.families for line in self._draws(f, tick)))

    def expected(self, made_at: int, for_tick: int) -> dict[str, float]:
        """Each family's mean units ordered at `for_tick`, off by up to the forecast noise.

        The mean is the mean number of orders times the mean quantity. The noise
        depends on the tick the forecast is made at, so asking twice in a tick
        gives the same forecast, and asking never changes the orders.
        """
        units = {f.name: _mean_orders(f, for_tick) * sum(f.qty) / 2 for f in self.config.families}
        return _forecast(self.seed, self.config.forecast_noise, made_at, for_tick, units)

    def _draws(self, family: FamilyConfig, tick: int) -> list[_Line]:
        rng = random.Random(f"{self.seed}:orders:{family.name}:{tick}")
        return [_draw(family, rng) for _ in range(_poisson(_mean_orders(family, tick), rng))]


class CsvOrders:
    """An order history replayed from a CSV file; its forecast is the file's own units plus noise.

    The file has the columns `tick,sku,qty,due_in,price`, one row per order:
    the tick it is placed at (0 or more), a SKU of the plant, the units (1 or
    more), the ticks until it is due (0 for a stock SKU) and the price of a
    unit. An order of an `order` family is a rush order when its price is
    above the family's list price. Rows needn't be sorted; a tick's orders
    are named in the order of its rows. The file is read and checked once,
    when the source is made; a problem raises OrderError naming the file and
    the line. `seed` seeds the forecast's noise.
    """

    def __init__(self, path: str | os.PathLike[str], config: PlantConfig, seed: int = 0) -> None:
        self.path = Path(path)
        self.config = config
        self.seed = seed
        lines = _read(self.path, config)  # tick -> its orders' lines, in file order
        self.last_tick: int = max(lines)
        self._orders = {tick: _orders(tick, tick_lines) for tick, tick_lines in lines.items()}
        self._units = {tick: _units(orders) for tick, orders in self._orders.items()}

    def arrivals(self, tick: int) -> tuple[Order, ...]:
        """The file's orders for `tick`; OrderError past the file's last tick."""
        if tick > self.last_tick:
            raise OrderError(
                f"The order history {self.path} has no orders for tick {tick}: "
                f"it ends at tick {self.last_tick}."
            )
        return self._orders.get(tick, ())

    def expected(self, made_at: int, for_tick: int) -> dict[str, float]:
        """The file's units per family at `for_tick`, off by up to the forecast noise.

        Every family is there, with 0 when the file has no order of it at that
        tick; past the file's last tick the forecast is empty.
        """
        if for_tick > self.last_tick:
            return {}
        units = self._units.get(for_tick, {})
        units = {family.name: units.get(family.name, 0.0) for family in self.config.families}
        return _forecast(self.seed, self.config.forecast_noise, made_at, for_tick, units)


def source(
    config: PlantConfig, seed: int, base_dir: str | os.PathLike[str] | None = None
) -> OrderSource:
    """The order source the config's `[orders]` table names, for a plant with this seed.

    A file's path is taken as it is when absolute (`load` makes it so),
    else relative to `base_dir` (the current folder if None). Raises
    OrderError for an order history that can't be used.
    """
    orders = config.orders
    if orders.source == "synthetic":
        return SyntheticOrders(config, seed)
    if orders.path is None:
        raise OrderError('Orders from a file need its "path".')
    return CsvOrders(Path(base_dir or ".") / orders.path, config, seed)


def csv_text(orders: Iterable[Order]) -> str:
    """Orders as the text of an order history that `CsvOrders` replays, one row per order."""
    lines = [",".join(COLUMNS)]
    lines += [
        f"{o.placed_at},{o.sku},{o.qty},{o.due_at - o.placed_at},{plain_number(o.price)}"
        for o in orders
    ]
    return "\n".join(lines) + "\n"


# --- Drawing orders ---


def _mean_orders(family: FamilyConfig, tick: int) -> float:
    """The mean number of the family's orders at a tick, on its daily cycle."""
    cycle = family.cycle
    return family.orders_per_tick * (
        1 + cycle.swing * math.sin(2 * math.pi * (tick - cycle.phase) / cycle.ticks)
    )


def _poisson(mean: float, rng: random.Random) -> int:
    """A Poisson draw by Knuth's method: uniform draws multiplied until below e^-mean.

    Its work grows with the mean, which suits the few orders of one family in
    one tick (it would underflow for means above about 700).
    """
    limit = math.exp(-mean)
    count, product = 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def _draw(family: FamilyConfig, rng: random.Random) -> _Line:
    """One order of the family: its SKU, quantity and, if made to order, due time and price."""
    sku = sku_name(family.name, _sku_index(family, rng))
    qty = rng.randint(*family.qty)
    if family.kind == "stock":
        return _Line(family, sku, qty, 0, family.price, False)
    rush = rng.random() < family.rush_share
    due_in = rng.randint(*(family.rush_due_in if rush else family.due_in))
    price = round(family.price * family.rush_premium, 2) if rush else family.price
    return _Line(family, sku, qty, due_in, price, rush)


def _sku_index(family: FamilyConfig, rng: random.Random) -> int:
    """The number (from 1) of an order's SKU: top SKUs or the rest, then one evenly within.

    The first `top_skus` take `top_share` of the orders; when they are all of
    the family's SKUs, they take all of them.
    """
    top = family.top_skus
    if top < family.skus and rng.random() >= family.top_share:
        return top + 1 + rng.randrange(family.skus - top)
    return 1 + rng.randrange(top)


def _orders(tick: int, lines: Iterable[_Line]) -> tuple[Order, ...]:
    """The orders placed at a tick, named O<tick>-1, O<tick>-2, ... in the lines' order."""
    return tuple(
        Order(
            id=f"O{tick}-{n}",
            sku=line.sku,
            family=line.family.name,
            kind=line.family.kind,
            qty=line.qty,
            placed_at=tick,
            due_at=tick + line.due_in,
            price=line.price,
            rush=line.rush,
        )
        for n, line in enumerate(lines, start=1)
    )


def _units(orders: Iterable[Order]) -> dict[str, float]:
    """The units ordered per family."""
    units: dict[str, float] = {}
    for order in orders:
        units[order.family] = units.get(order.family, 0.0) + order.qty
    return units


def _forecast(
    seed: int, noise: float, made_at: int, for_tick: int, units: Mapping[str, float]
) -> dict[str, float]:
    """Each family's units, off by up to `noise` of themselves either way, to the hundredth.

    The noise of a family's forecast comes from a generator of its own,
    seeded with the ticks it is made at and for.
    """
    forecast = {}
    for family, mean in units.items():
        if mean > 0 and noise > 0:
            rng = random.Random(f"{seed}:forecast:{family}:{made_at}:{for_tick}")
            mean *= 1 + rng.uniform(-noise, noise)
        forecast[family] = round(mean, 2)
    return forecast


# --- Reading an order history ---


def _read(path: Path, config: PlantConfig) -> dict[int, list[_Line]]:
    """The file's orders, checked: tick -> its orders' lines, in file order."""
    lines: dict[int, list[_Line]] = {}
    for tick, line in _rows(path, config):
        lines.setdefault(tick, []).append(line)
    if not lines:
        raise OrderError(f"{path} has no orders.")
    return lines


def _rows(path: Path, config: PlantConfig) -> Iterator[tuple[int, _Line]]:
    """Each row of the file after its header, read into a tick and an order's line."""
    try:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None or [name.strip() for name in header] != list(COLUMNS):
                raise OrderError(f"{path}: the first line must be {','.join(COLUMNS)}.")
            for row in reader:
                if row:  # blank lines are skipped
                    yield _row(row, f"{path}, line {reader.line_num}", config)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise OrderError(f"{path}: {error}") from error


def _row(row: list[str], where: str, config: PlantConfig) -> tuple[int, _Line]:
    """A row's tick and order; OrderError, naming the line, for an unknown SKU or a bad number."""
    if len(row) != len(COLUMNS):
        raise OrderError(f"{where}: expected {len(COLUMNS)} values ({','.join(COLUMNS)}).")
    tick, sku, qty, due_in, price = (value.strip() for value in row)
    if not config.has_sku(sku):
        raise OrderError(f"{where}: the plant has no SKU {sku!r}.")
    family = config.family_of(sku)
    due = _whole(due_in, "due_in", where, least=0)
    if family.kind == "stock" and due != 0:
        raise OrderError(f"{where}: due_in must be 0 for {sku}, made to stock, not {due}.")
    cost = _price(price, where)
    rush = family.kind == "order" and cost > family.price
    line = _Line(family, sku, _whole(qty, "qty", where, least=1), due, cost, rush)
    return _whole(tick, "tick", where, least=0), line


def _whole(text: str, column: str, where: str, least: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise OrderError(f"{where}: {column} must be a whole number, not {text!r}.") from None
    if value < least:
        raise OrderError(f"{where}: {column} must be {least} or more, not {value}.")
    return value


def _price(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise OrderError(f"{where}: price must be a number, not {text!r}.") from None
    if not math.isfinite(value) or value < 0:
        raise OrderError(f"{where}: price must be 0 or more, not {text!r}.")
    return value
