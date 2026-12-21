"""Tests for the orders: synthetic arrivals, their forecast, and replay of an order history."""

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path

from digital_factory.plant.config import OrdersConfig, load
from digital_factory.plant.orders import (
    CsvOrders,
    OrderError,
    SyntheticOrders,
    csv_text,
    source,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SAMPLE = CONFIGS / "orders" / "sample_week.csv"
SMALL = load(CONFIGS / "small.toml")


class TestSyntheticOrders(unittest.TestCase):
    def test_the_same_seed_gives_the_same_orders_whatever_the_order_of_the_calls(self):
        forward = SyntheticOrders(SMALL, 0)
        backward = SyntheticOrders(SMALL, 0)
        early = backward.expected(5, 9)
        backward_orders = [backward.arrivals(tick) for tick in reversed(range(40))][::-1]

        self.assertEqual([forward.arrivals(tick) for tick in range(40)], backward_orders)
        self.assertEqual(forward.expected(5, 9), early)
        self.assertNotEqual(forward.expected(5, 9), forward.expected(6, 9))  # noise per made_at
        other = SyntheticOrders(SMALL, 1)
        self.assertNotEqual([other.arrivals(tick) for tick in range(40)], backward_orders)

    def test_orders_have_ids_due_ticks_and_prices_by_their_kind(self):
        orders = SyntheticOrders(SMALL, 0)
        for tick in range(200):
            arrived = orders.arrivals(tick)
            self.assertEqual(
                [o.id for o in arrived], [f"O{tick}-{n + 1}" for n in range(len(arrived))]
            )
            for order in arrived:
                family = SMALL.family(order.family)
                self.assertEqual((order.placed_at, order.kind), (tick, family.kind))
                self.assertTrue(family.qty[0] <= order.qty <= family.qty[1])
                if family.kind == "stock":
                    self.assertEqual(
                        (order.due_at, order.price, order.rush), (tick, family.price, False)
                    )
                    continue
                low, high = family.rush_due_in if order.rush else family.due_in
                self.assertTrue(low <= order.due_at - tick <= high)
                premium = family.rush_premium if order.rush else 1
                self.assertEqual(order.price, round(family.price * premium, 2))

    def test_over_2000_ticks_a_family_keeps_its_rate_and_its_top_skus_share(self):
        family, synthetic = SMALL.family("F001"), SyntheticOrders(SMALL, 0)
        orders = [
            order
            for tick in range(2000)
            for order in synthetic.arrivals(tick)
            if order.family == "F001"
        ]
        top = set(SMALL.skus("F001")[: family.top_skus])
        share = sum(order.sku in top for order in orders) / len(orders)

        self.assertLess(abs(share - family.top_share), 0.03)
        self.assertLess(abs(len(orders) / 2000 / family.orders_per_tick - 1), 0.05)
        self.assertEqual({order.sku for order in orders}, set(SMALL.skus("F001")))

    def test_50_ticks_of_arrivals_on_the_large_plant_take_under_2_seconds(self):
        large = load(CONFIGS / "large.toml")
        orders = SyntheticOrders(large, 0)
        start = time.perf_counter()
        count = sum(len(orders.arrivals(tick)) for tick in range(50))
        seconds = time.perf_counter() - start

        self.assertLess(seconds, 2.0)
        self.assertGreater(count, 50 * 20 * 0.8)
        self.assertEqual(len(orders.expected(0, 1)), 100)


class TestCsvOrders(unittest.TestCase):
    def test_the_sample_file_replays_to_the_orders_it_was_written_from(self):
        synthetic = SyntheticOrders(SMALL, 0)
        written = [order for tick in range(168) for order in synthetic.arrivals(tick)]
        csv_config = dataclasses.replace(SMALL, orders=OrdersConfig("csv", SAMPLE))
        replay = source(csv_config, 0)

        self.assertEqual(SAMPLE.read_text(), csv_text(written))  # the script's output
        self.assertIsInstance(replay, CsvOrders)
        self.assertEqual(replay.last_tick, 167)
        for tick in range(168):
            self.assertEqual(replay.arrivals(tick), synthetic.arrivals(tick), tick)
        self.assertEqual(set(replay.expected(3, 5)), {f.name for f in SMALL.families})
        self.assertEqual(replay.expected(160, 170), {})
        with self.assertRaisesRegex(OrderError, "ends at tick 167"):
            replay.arrivals(168)
        self.assertIsInstance(source(SMALL, 0), SyntheticOrders)

    def test_a_bad_row_raises_an_error_naming_its_line(self):
        cases = {
            "2,F009-001,5,12,80": r"line 3: the plant has no SKU 'F009-001'",
            "2,F001-001,five,12,80": r"line 3: qty must be a whole number, not 'five'",
            "2,F002-001,5,4,80": r"line 3: due_in must be 0 for F002-001",
            "2,F001-001,5,12,cheap": r"line 3: price must be a number",
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "orders.csv"
            for row, message in cases.items():
                path.write_text(f"tick,sku,qty,due_in,price\n1,F001-002,5,12,91.36\n{row}\n")
                with self.subTest(row=row), self.assertRaisesRegex(OrderError, message):
                    CsvOrders(path, SMALL)


if __name__ == "__main__":
    unittest.main()
