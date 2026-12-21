"""Write configs/orders/sample_week.csv: a synthetic week of orders to replay.

The file holds the orders of 168 ticks (a week of hourly ticks, ticks 0 to
167) that `SyntheticOrders` draws for the small plant (`configs/small.toml`)
with seed 0, one row per order. The data is synthetic, from no company's
records. Replayed through `CsvOrders` on the small plant, it gives the same
orders it was written from; run the script again after the small plant's
families change.

The same plant and seed give the same file byte for byte:

    venv/bin/python scripts/make_sample_orders.py [OUTPUT]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run as a file, the script still finds the package

from digital_factory.plant.config import load  # noqa: E402
from digital_factory.plant.orders import Order, SyntheticOrders, csv_text  # noqa: E402

OUTPUT = ROOT / "configs" / "orders" / "sample_week.csv"
CONFIG = ROOT / "configs" / "small.toml"
SEED = 0
TICKS = 168  # ticks 0 to 167


def week_orders() -> list[Order]:
    """The orders of ticks 0 to 167 on the small plant with seed 0, in the order they arrive."""
    orders = SyntheticOrders(load(CONFIG), SEED)
    return [order for tick in range(TICKS) for order in orders.arrivals(tick)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the synthetic sample week of orders.")
    parser.add_argument("output", nargs="?", type=Path, default=OUTPUT, help="the CSV to write")
    args = parser.parse_args()
    orders = week_orders()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(csv_text(orders), newline="\n")
    print(f"Wrote {len(orders)} orders over {TICKS} ticks to {args.output}")


if __name__ == "__main__":
    main()
