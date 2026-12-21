"""Where a plant's demand comes from: what buyers want, and pay, tick by tick.

A `DemandSource` gives what the market actually does at a tick (`actual`)
and the forecast of a later tick made at an earlier one (`forecast`), as a
`MarketPoint` per product. A config's `[demand]` table picks one:

- `SyntheticDemand`: each product's daily cycle and noise, from its own
  `[products.demand]` table.
- `CsvDemand`: demand and prices replayed from a CSV file with the columns
  `tick,product,demand,price`, one row per tick and product from tick 1 on.
  Its forecast is the file's later rows plus seeded noise. A company's own
  demand data would connect here.

Every random draw comes from a `random.Random` seeded with a string of the
plant's seed, the product and the ticks, so a seed gives the same market and
the same forecasts however often anyone asks.
"""

import csv
import math
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Protocol

from digital_factory.v1.plant.config import DemandConfig, ForecastNoise, PlantConfig
from digital_factory.v1.plant.interface import MarketPoint

COLUMNS = ("tick", "product", "demand", "price")


class DemandError(ValueError):
    """Demand that can't be used: a bad demand file, or a run past its end."""


class DemandSource(Protocol):
    """The market a plant sells into."""

    def actual(self, tick: int) -> dict[str, MarketPoint]:
        """What the market does at `tick`: product -> demand and price."""
        ...

    def forecast(self, made_at: int, for_tick: int) -> dict[str, MarketPoint]:
        """The forecast made at tick `made_at` for `for_tick`; empty past the end of the data."""
        ...

    def check_run(self, start: int, ticks: int) -> None:
        """Raise DemandError if the market of ticks `start` + 1 to `start` + `ticks` is unknown."""
        ...


class SyntheticDemand:
    """Each product's daily cycle of demand and price, plus noise. It never ends."""

    def __init__(self, markets: Mapping[str, DemandConfig], seed: int) -> None:
        self.markets = dict(markets)  # product -> its cycle
        self.seed = seed

    def actual(self, tick: int) -> dict[str, MarketPoint]:
        return {
            name: _cycle_point(cycle, tick, random.Random(f"{self.seed}:actual:{name}:{tick}"))
            for name, cycle in self.markets.items()
        }

    def forecast(self, made_at: int, for_tick: int) -> dict[str, MarketPoint]:
        """The cycle at `for_tick`, with noise of its own: close to what happens, not equal.

        The noise depends on the tick the forecast is made at, so asking twice
        in a tick gives the same forecast, and asking never changes the market.
        """
        return {
            name: _cycle_point(cycle, for_tick, _forecast_rng(self.seed, name, made_at, for_tick))
            for name, cycle in self.markets.items()
        }

    def check_run(self, start: int, ticks: int) -> None:
        """Any run can be done: the cycle goes on."""


class CsvDemand:
    """Demand and prices replayed from a CSV file; forecasts are its later rows plus noise.

    The file has the columns `tick,product,demand,price` and a row for every
    product at every tick from 1 to its last. It is read and checked once,
    when the source is made; a problem raises DemandError naming the file
    and the line.
    """

    def __init__(self, path: str | Path, forecast_noise: ForecastNoise, seed: int) -> None:
        self.path = Path(path)
        self.forecast_noise = forecast_noise
        self.seed = seed
        self.points = _read(self.path)  # tick -> product -> point
        self.last_tick = max(self.points)
        self.products = tuple(self.points[1])

    def actual(self, tick: int) -> dict[str, MarketPoint]:
        if tick not in self.points:
            raise DemandError(
                f"The demand file {self.path} has no demand for tick {tick}: "
                f"it covers ticks 1 to {self.last_tick}."
            )
        return dict(self.points[tick])

    def forecast(self, made_at: int, for_tick: int) -> dict[str, MarketPoint]:
        """The file's row for `for_tick`, off by up to the forecast noise either way."""
        points = self.points.get(for_tick, {})
        return {
            name: self._noisy(point, _forecast_rng(self.seed, name, made_at, for_tick))
            for name, point in points.items()
        }

    def _noisy(self, point: MarketPoint, rng: random.Random) -> MarketPoint:
        noise = self.forecast_noise
        demand = point.demand + rng.randint(-noise.demand, noise.demand)
        price = point.price + rng.uniform(-noise.price, noise.price)
        return MarketPoint(demand=max(0, demand), price=round(max(0.0, price), 2))

    def check_run(self, start: int, ticks: int) -> None:
        if start + ticks > self.last_tick:
            raise DemandError(
                f"A run of {ticks} ticks from tick {start} is longer than the demand file "
                f"{self.path}, which ends at tick {self.last_tick}: "
                f"run at most {max(0, self.last_tick - start)} ticks."
            )


def demand_source(config: PlantConfig, seed: int) -> DemandSource:
    """The demand source the config's `[demand]` table names, for a plant with this seed.

    Raises DemandError for a demand file that can't be used, or whose
    products aren't the plant's.
    """
    demand = config.demand
    if demand.source == "synthetic":
        return SyntheticDemand({p.name: p.demand for p in config.products}, seed)
    if demand.path is None or demand.forecast_noise is None:
        raise DemandError('Demand from a file needs its "path" and "forecast_noise".')
    source = CsvDemand(demand.path, demand.forecast_noise, seed)
    products = [p.name for p in config.products]
    if sorted(source.products) != sorted(products):
        raise DemandError(
            f"The demand file {demand.path} has rows for the products {list(source.products)}, "
            f"but the plant's products are {products}."
        )
    return source


def _forecast_rng(seed: int, product: str, made_at: int, for_tick: int) -> random.Random:
    """The generator of a forecast's noise, the same whenever that forecast is made again."""
    return random.Random(f"{seed}:forecast:{product}:{made_at}:{for_tick}")


def _cycle_point(demand: DemandConfig, tick: int, rng: random.Random) -> MarketPoint:
    """Demand and price at a tick: the daily cycle plus noise drawn from `rng`."""
    cycle = math.sin((tick - demand.phase) * (2 * math.pi / demand.cycle_ticks))
    units = round(demand.base + cycle * demand.swing + rng.randint(-demand.noise, demand.noise))
    noise = rng.uniform(-demand.price_noise, demand.price_noise)
    price = demand.base_price + cycle * demand.price_swing + noise
    return MarketPoint(demand=max(0, units), price=round(price, 2))


# --- Reading a demand file ---


def _read(path: Path) -> dict[int, dict[str, MarketPoint]]:
    """The file's rows, checked: tick -> product -> point."""
    points: dict[int, dict[str, MarketPoint]] = {}
    for where, tick, product, point in _rows(path):
        if product in points.setdefault(tick, {}):
            raise DemandError(f"{where}: a second row for tick {tick} and product {product!r}.")
        points[tick][product] = point
    _check_complete(path, points)
    return points


def _rows(path: Path) -> Iterator[tuple[str, int, str, MarketPoint]]:
    """Each row of the file after its header, with where it is ('<path>, line <n>')."""
    try:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None or [name.strip() for name in header] != list(COLUMNS):
                raise DemandError(f"{path}: the first line must be {','.join(COLUMNS)}.")
            for row in reader:
                if row:  # blank lines are skipped
                    where = f"{path}, line {reader.line_num}"
                    yield (where, *_row(row, where))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise DemandError(f"{path}: {error}") from error


def _row(row: list[str], where: str) -> tuple[int, str, MarketPoint]:
    if len(row) != len(COLUMNS):
        raise DemandError(f"{where}: expected {len(COLUMNS)} values ({','.join(COLUMNS)}).")
    tick, product, demand, price = (value.strip() for value in row)
    if not product:
        raise DemandError(f"{where}: the product is missing.")
    point = MarketPoint(demand=_whole(demand, "demand", where, least=0), price=_price(price, where))
    return _whole(tick, "tick", where, least=1), product, point


def _whole(text: str, column: str, where: str, least: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise DemandError(f"{where}: {column} must be a whole number, not {text!r}.") from None
    if value < least:
        raise DemandError(f"{where}: {column} must be {least} or more, not {value}.")
    return value


def _price(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise DemandError(f"{where}: price must be a number, not {text!r}.") from None
    if not math.isfinite(value) or value < 0:
        raise DemandError(f"{where}: price must be 0 or more, not {text!r}.")
    return value


def _check_complete(path: Path, points: Mapping[int, Mapping[str, MarketPoint]]) -> None:
    """Every tick from 1 to the last has a row for each product of tick 1."""
    if not points:
        raise DemandError(f"{path} has no rows of demand.")
    for tick in range(1, max(points) + 1):
        if tick not in points:
            raise DemandError(f"{path} has no rows for tick {tick}: ticks must run 1, 2, 3, ...")
        if set(points[tick]) != set(points[1]):
            raise DemandError(
                f"{path}: tick {tick} has rows for {sorted(points[tick])}, but tick 1 for "
                f"{sorted(points[1])}. Every tick needs one row per product."
            )
