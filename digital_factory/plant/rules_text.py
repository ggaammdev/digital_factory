"""The emulated plant's rules in words, written from its config and its order source.

This is what Claude is told about how the plant works (`Plant.rules_text()`,
which the system instruction includes), so it states the numbers the
emulated plant uses. Its size must not grow with the catalog: it gives
plant-wide numbers, one line per machine group, and the families only as
counts and ranges, never a line per family or SKU, and it names no SKU.
"""

from collections.abc import Callable, Iterable, Sequence

from digital_factory.plant.config import (
    CHANGE_KINDS,
    FamilyConfig,
    GroupConfig,
    LimitsConfig,
    MachineConfig,
    PlantConfig,
    dollars,
    names,
    plain_number,
    plural,
)
from digital_factory.plant.orders import OrderSource


def rules_text(config: PlantConfig, orders: OrderSource) -> str:
    """The plant's rules, a paragraph each: catalog, orders, machines, jobs, money, wear and
    breakdowns, and the forecast. A plant with write-back limits has a last paragraph on them."""
    paragraphs = [
        _catalog(config),
        _orders(config, orders),
        _machines(config),
        _jobs(),
        _money(config),
        _wear(config.machines),
        _forecast(config, orders),
    ]
    if config.limited:
        paragraphs.append(_limits(config.limits))
    return "\n\n".join(paragraphs)


def _catalog(config: PlantConfig) -> str:
    families = config.families
    stock = sum(family.kind == "stock" for family in families)
    return (
        f"The plant makes {plural(config.sku_count, 'SKU')} in "
        f"{_families(len(families), 'product ')}: {stock} made to stock and "
        f"{len(families) - stock} made to order. Families are named F001 and on, and a "
        "family's SKUs <family>-001 and on. A family's SKUs share its costs, price, machine "
        "group and orders: the first "
        f"{_span(families, lambda f: f.top_fraction, _percent)} of its SKUs take "
        f"{_span(families, lambda f: f.top_share, _percent)} of its orders. Across the "
        f"families, materials cost {_span(families, lambda f: f.unit_cost, dollars)} a unit, "
        f"the price is {_span(families, lambda f: f.price, dollars)} a unit, and a unit in "
        f"stock costs {_span(families, lambda f: f.holding_cost_per_tick, dollars)} a tick "
        "to hold."
    )


def _orders(config: PlantConfig, orders: OrderSource) -> str:
    stock = [family for family in config.families if family.kind == "stock"]
    made = [family for family in config.families if family.kind == "order"]
    sentences = [_arrivals(config, orders)]
    if stock:
        sentences.append(
            f"An order of a made-to-stock family is for {_bounds(f.qty for f in stock)} units "
            "and is due at once: it is filled from the SKU's stock as far as the stock goes, "
            "and the rest of its units are lost."
        )
    if made:
        sentences.append(
            f"An order of a made-to-order family is for {_bounds(f.qty for f in made)} units "
            f"and is due {_bounds(f.due_in for f in made)} ticks after it is placed; "
            f"{_span(made, lambda f: f.rush_share, _percent)} of them are rush orders, due in "
            f"{_bounds(f.rush_due_in for f in made)} ticks at "
            f"{_span(made, lambda f: f.rush_premium, _number)} times the price. It ships at "
            "once if the SKU's stock covers all of it; otherwise it stays open until a job "
            "makes it."
        )
    return " ".join(sentences)


def _arrivals(config: PlantConfig, orders: OrderSource) -> str:
    if orders.last_tick is not None:
        return (
            f"Orders are replayed from an order history that ends at tick {orders.last_tick}: "
            "the plant can't run past that tick. Each order is for one SKU."
        )
    families = config.families
    rate = sum(family.orders_per_tick for family in families)
    return (
        f"About {_number(round(rate, 1))} orders arrive a tick in all. Each family's rate rises "
        f"and falls by {_span(families, lambda f: f.cycle.swing, _percent)} on a cycle of "
        f"{_span(families, lambda f: f.cycle.ticks, _number)} ticks. Each order is for one SKU."
    )


def _machines(config: PlantConfig) -> str:
    lines = [_group_line(config, group) for group in config.groups]
    return (
        f"The plant has {plural(len(config.machines), 'machine')} in "
        f"{plural(len(config.groups), 'machine group')}. Each family is made in one group, on "
        "any of its machines, and a job moves only within its group. By group:\n" + "\n".join(lines)
    )


def _group_line(config: PlantConfig, group: GroupConfig) -> str:
    machines = config.machines_of(group.name)
    families = [family for family in config.families if family.group == group.name]
    stock = sum(family.kind == "stock" for family in families)
    if not machines:
        return f"- {group.name}: no machine; {_families(len(families))}."
    return (
        f"- {group.name}: {names(m.name for m in machines)}, "
        f"{_span(machines, lambda m: m.rate, _number)} units a tick each, changeover "
        f"{_ticks(_span(machines, lambda m: m.changeover_ticks, _number))}; "
        f"{_families(len(families))}{_family_names(config, families)}, {stock} made to stock."
    )


def _family_names(config: PlantConfig, families: list[FamilyConfig]) -> str:
    """' (F001 to F020)' when the group's families come one after another in the config."""
    if not families:
        return ""
    first = config.families.index(families[0])
    if list(config.families[first : first + len(families)]) != families:
        return ""
    if len(families) == 1:
        return f" ({families[0].name})"
    return f" ({families[0].name} to {families[-1].name})"


def _jobs() -> str:
    return (
        "A job makes units of one SKU on one machine, for some open orders of that SKU or for "
        "stock. Each machine works on one job at a time, from its queue. Every tick it has its "
        "rate in units of capacity, spent in queue order: on its running job, and when that "
        "finishes, on the next job that isn't held. A job's materials (its units times the "
        "unit cost) are paid when it starts; when cash is short, the machine idles for the "
        "rest of the tick. A job of another family than the machine's last one first changes "
        "the machine over, which uses its changeover ticks' worth of capacity and may end "
        "mid-tick. A finished job's "
        "units go to its orders, earliest due first, and the rest to stock. Each job and order "
        "shows the tick it is expected to finish in, if nothing breaks and cash suffices (a "
        "broken machine counts as repaired now): an order is at risk when that is after its "
        "due tick, and late once its due tick has passed."
    )


def _money(config: PlantConfig) -> str:
    made = [family for family in config.families if family.kind == "order"]
    late = ""
    if made:
        late = (
            f" A late order loses {_span(made, lambda f: f.late_penalty, _percent)} of that "
            "for every tick it is late, down to nothing, and an order still open "
            f"{_span(made, lambda f: f.cancel_after, _number)} ticks after its due tick is "
            "cancelled and pays nothing."
        )
    return (
        f"A shipped order pays its units times its price.{late} Running the plant costs "
        f"{dollars(config.running_cost_per_tick)} a tick, busy or idle, and each unit in stock "
        "costs its family's holding cost a tick. Cash can fall below zero."
    )


def _wear(machines: Sequence[MachineConfig]) -> str:
    wear = (
        f"Each unit made wears its machine by {_span(machines, lambda m: m.wear_per_unit, _number)}"
        f" health points. A repair costs {_span(machines, lambda m: m.repair_cost, dollars)}, "
        "takes effect at once and restores health to 100."
    )
    breaking = [machine for machine in machines if machine.breakdown.possible]
    if not breaking:
        return f"{wear} Machines never break down."
    never = "" if len(breaking) == len(machines) else " The others never break down."
    return (
        f"{wear} Below {_span(breaking, lambda m: m.breakdown.below_health, _number)} health a "
        "machine may break down at the start of a tick, the likelier the lower its health: up "
        f"to {_span(breaking, lambda m: m.breakdown.max_probability, _percent)} a tick at 0 "
        "health. A broken machine makes nothing: its running job keeps its progress and "
        f"pauses, and it starts no job until it is repaired.{never}"
    )


def _forecast(config: PlantConfig, orders: OrderSource) -> str:
    beyond = (
        " It doesn't reach past the end of the order history."
        if orders.last_tick is not None
        else ""
    )
    return (
        "The forecast gives each family's expected units ordered for each of the next "
        f"{plural(config.forecast_horizon, 'tick')}, off by up to "
        f"{_percent(config.forecast_noise)}.{beyond}"
    )


def _limits(limits: LimitsConfig) -> str:
    """The paragraph on the write-back limits: each limit the config sets."""
    caps = []
    if limits.max_changes_per_tick is not None:
        caps.append(f"at most {plural(limits.max_changes_per_tick, 'change')}, of any kind")
    if limits.max_spend_per_tick is not None:
        caps.append(f"at most {dollars(limits.max_spend_per_tick)} spent on repairs")
    if limits.allowed_actions is not None:
        caps.append(_allowed(limits.allowed_actions))
    return (
        f"Write-back limits cap the changes you make in each tick: {'; '.join(caps)}. Only "
        "accepted changes count toward a tick's limits. A change that would pass a limit is "
        'refused whole and changes nothing; its message starts with "Refused by the write-back '
        'limits". The planner is not limited.'
    )


def _allowed(allowed: tuple[str, ...]) -> str:
    others = [kind for kind in CHANGE_KINDS if kind not in allowed]
    refused = f" ({names(others)} {'is' if len(others) == 1 else 'are'} refused)" if others else ""
    return f"only {names(allowed)} may be used{refused}"


# --- Numbers in words ---


def _span[T](items: Iterable[T], value: Callable[[T], float], words: Callable[[float], str]) -> str:
    """The values of the items as a range in words: '$20 to $80', or '$20' when all are equal."""
    values = [value(item) for item in items]
    low, high = min(values), max(values)
    return words(low) if low == high else f"{words(low)} to {words(high)}"


def _bounds(ranges: Iterable[tuple[int, int] | None]) -> str:
    """The span of some (low, high) ranges in words: '5 to 40'."""
    given = [span for span in ranges if span is not None]
    low, high = min(span[0] for span in given), max(span[1] for span in given)
    return str(low) if low == high else f"{low} to {high}"


def _families(count: int, kind: str = "") -> str:
    return f"{count} {kind}{'family' if count == 1 else 'families'}"


def _ticks(span: str) -> str:
    """A span of ticks in words: '1 tick', '2 ticks', '1 to 2 ticks'."""
    return f"{span} {'tick' if span == '1' else 'ticks'}"


def _number(value: float) -> str:
    return str(plain_number(value))


def _percent(share: float) -> str:
    return f"{plain_number(round(share * 100, 2))}%"
