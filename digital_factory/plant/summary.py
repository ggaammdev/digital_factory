"""The bounded summary of a plant's state: its totals, a line per machine group and per family.

It is what the control logic is shown of the whole plant at once, and what
each row of the decision log keeps of the state a decider saw. It grows with
the machine groups and product families, never with the SKUs, orders or
jobs: on the large plant (5,000 SKUs) its JSON stays under 20,000
characters. Single orders, jobs and SKUs are for lookups.

`summarize` gives a dict of plain numbers and names, ready for JSON, with
money rounded to the cent and other fractions to a tenth:

- `totals`: the tick, the cash, the open orders, those unassigned (in no
  job), at risk, late and rush, the jobs queued and held, the machines
  broken, and the units in stock.
- `groups`, by machine group in config order: its machines and those broken,
  its ticks of queued work, and the open and late orders of its families.
- `families`, by product family in config order: its kind, units in stock,
  open and late orders, and the units it is expected to be ordered over the
  forecast's ticks.

An open order is late when its due tick has passed: it can no longer ship on
time. It is at risk when it isn't late yet and is expected to finish after
its due tick. An order with no expected finish (unassigned, or in a held
job) is not at risk; the unassigned ones have their own count.

A machine's ticks of queued work are the ticks until the last of its jobs
that isn't held is expected to finish, counted from the current tick: the
work left on its running job, its queued jobs and their changeovers, divided
by its rate and rounded up (0 when it has no such job). A group's are its
machines' mean: about how long the group's queues would take if they were
shared out evenly. Held jobs are left out; the totals count them.
"""

from collections.abc import Mapping
from typing import Any

from digital_factory.plant.config import PlantConfig
from digital_factory.plant.interface import OrderView, Snapshot


def is_late(order: OrderView, tick: int) -> bool:
    """Whether an open order is late at `tick`: its due tick has passed."""
    return order.due_at < tick


def is_at_risk(order: OrderView, tick: int) -> bool:
    """Whether an open order isn't late at `tick` but is expected to finish after its due
    tick."""
    finish = order.expected_finish
    return not is_late(order, tick) and finish is not None and finish > order.due_at


def queued_ticks(snapshot: Snapshot) -> dict[str, int]:
    """Each machine's ticks of queued work (see the module's docstring), by machine: one pass
    over the jobs."""
    last_finish: dict[str, int] = {}  # machine -> the expected finish of its last job not held
    for job in snapshot.jobs:
        if job.expected_finish is not None:
            last_finish[job.machine] = max(job.expected_finish, last_finish.get(job.machine, 0))
    return {
        machine.name: last_finish[machine.name] - snapshot.tick + 1
        if machine.name in last_finish
        else 0
        for machine in snapshot.machines
    }


def summarize(
    snapshot: Snapshot, forecast: Mapping[int, Mapping[str, float]], config: PlantConfig
) -> dict[str, Any]:
    """The summary of a state (see the module's docstring), from a snapshot of it, the
    forecast made at the same tick (tick -> family -> expected units ordered) and the
    plant's config.

    One pass over each of the snapshot's orders, jobs, machines and SKUs in stock,
    and over the forecast; nothing loops over the plant's SKUs.
    """
    totals = _totals(snapshot)
    groups = {group.name: _group() for group in config.groups}
    families = {family.name: _family(family.kind) for family in config.families}
    _add_orders(snapshot, config, totals, groups, families)
    _add_work(snapshot, totals, groups)
    _add_stock(snapshot, config, totals, families)
    _add_forecast(forecast, families)
    return {"totals": totals, "groups": groups, "families": families}


def _totals(snapshot: Snapshot) -> dict[str, Any]:
    return {
        "tick": snapshot.tick,
        "cash": round(snapshot.cash, 2),
        "open_orders": len(snapshot.orders),
        "unassigned_orders": 0,
        "at_risk_orders": 0,
        "late_orders": 0,
        "rush_orders": 0,
        "jobs_queued": 0,
        "jobs_held": 0,
        "machines_broken": 0,
        "units_in_stock": 0,
    }


def _group() -> dict[str, Any]:
    return {
        "machines": 0,
        "machines_broken": 0,
        "queued_work_ticks": 0.0,
        "open_orders": 0,
        "late_orders": 0,
    }


def _family(kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "units_in_stock": 0,
        "open_orders": 0,
        "late_orders": 0,
        "expected_units": 0.0,
    }


def _add_orders(
    snapshot: Snapshot,
    config: PlantConfig,
    totals: dict[str, Any],
    groups: dict[str, dict[str, Any]],
    families: dict[str, dict[str, Any]],
) -> None:
    """Count the open orders: in the totals, and by group and family."""
    tick = snapshot.tick
    for order in snapshot.orders:
        late = is_late(order, tick)
        totals["unassigned_orders"] += order.job is None
        totals["at_risk_orders"] += is_at_risk(order, tick)
        totals["late_orders"] += late
        totals["rush_orders"] += order.rush
        for line in (families[order.family], groups[config.family(order.family).group]):
            line["open_orders"] += 1
            line["late_orders"] += late


def _add_work(snapshot: Snapshot, totals: dict[str, Any], groups: dict[str, Any]) -> None:
    """Count the jobs queued and held and the machines broken, and each group's machines and
    ticks of queued work."""
    for job in snapshot.jobs:
        totals["jobs_queued"] += job.state == "queued"
        totals["jobs_held"] += job.state == "held"
    queued = queued_ticks(snapshot)
    work: dict[str, int] = {}  # group -> its machines' ticks of queued work, added up
    for machine in snapshot.machines:
        group = groups[machine.group]
        group["machines"] += 1
        group["machines_broken"] += machine.broken
        totals["machines_broken"] += machine.broken
        work[machine.group] = work.get(machine.group, 0) + queued[machine.name]
    for name, ticks in work.items():
        groups[name]["queued_work_ticks"] = round(ticks / groups[name]["machines"], 1)


def _add_stock(
    snapshot: Snapshot,
    config: PlantConfig,
    totals: dict[str, Any],
    families: dict[str, dict[str, Any]],
) -> None:
    """Add up the units in stock, in all and by family: only the SKUs that have stock."""
    for sku, units in snapshot.stock.items():
        totals["units_in_stock"] += units
        families[config.family_of(sku).name]["units_in_stock"] += units


def _add_forecast(
    forecast: Mapping[int, Mapping[str, float]], families: dict[str, dict[str, Any]]
) -> None:
    """Each family's expected units ordered, over all the forecast's ticks."""
    expected = {name: 0.0 for name in families}
    for units in forecast.values():
        for name, amount in units.items():
            expected[name] += amount
    for name, amount in expected.items():
        families[name]["expected_units"] = round(amount, 1)
