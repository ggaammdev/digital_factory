"""Write configs/demand/sample_week.csv: a synthetic week of demand to replay.

The file holds 168 ticks (a week of hourly ticks) for the product `unit`:
the simple plant's daily cycle of demand and price with its noise, half the
demand on the last two days of the week, and one three-tick spike of demand
in mid-week. The data is synthetic, from no company's records.

The noise comes from the plant's own demand generator with a fixed seed, so
running the script again reproduces the file byte for byte:

    venv/bin/python scripts/make_sample_demand.py [OUTPUT]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run as a file, the script still finds the package

from digital_factory.v1.plant.config import DemandConfig  # noqa: E402
from digital_factory.v1.plant.demand import COLUMNS, SyntheticDemand  # noqa: E402

OUTPUT = ROOT / "configs" / "demand" / "sample_week.csv"
SEED = 2026
PRODUCT = "unit"
WEEK_TICKS = 168
DAY_TICKS = 24
# The simple plant's cycle, as in configs/simple.toml.
CYCLE = DemandConfig(
    base=4,
    swing=2,
    noise=1,
    base_price=150.0,
    price_swing=20.0,
    price_noise=5.0,
    cycle_ticks=24,
    phase=0,
)
QUIET_DAYS = (5, 6)  # the last two days of the week (counting from 0): half the demand
SPIKE_TICKS = range(79, 82)  # mid-week, around the day's peak
SPIKE_UNITS = 8  # extra units wanted at each tick of the spike


def week_rows() -> list[tuple[int, str, int, float]]:
    """The week's rows: tick, product, demand, price, for ticks 1 to 168."""
    market = SyntheticDemand({PRODUCT: CYCLE}, SEED)
    rows = []
    for tick in range(1, WEEK_TICKS + 1):
        point = market.actual(tick)[PRODUCT]
        demand = point.demand
        if (tick - 1) // DAY_TICKS in QUIET_DAYS:
            demand //= 2
        if tick in SPIKE_TICKS:
            demand += SPIKE_UNITS
        rows.append((tick, PRODUCT, demand, point.price))
    return rows


def csv_text(rows: list[tuple[int, str, int, float]]) -> str:
    lines = [",".join(COLUMNS)]
    lines += [f"{tick},{product},{demand},{price:.2f}" for tick, product, demand, price in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the synthetic sample week of demand.")
    parser.add_argument("output", nargs="?", type=Path, default=OUTPUT, help="the CSV to write")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(csv_text(week_rows()), newline="\n")
    print(f"Wrote {WEEK_TICKS} ticks of demand for {PRODUCT!r} to {args.output}")


if __name__ == "__main__":
    main()
