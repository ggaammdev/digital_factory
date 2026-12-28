"""How the evaluation report writes numbers, seeds and tables."""

import math
from collections.abc import Callable, Iterable, Sequence

from digital_factory.plant.config import names, plural

HOURS = 24  # of a day; a tick is about an hour


def money(amount: float) -> str:
    """Whole dollars: '$1,235'."""
    return f"${round(amount):,}".replace("$-", "-$")


def price(amount: float) -> str:
    """What something on Claude cost, to the cent, and below ten cents to two digits: '$1.22',
    '$0.024', '$0.00037'."""
    return f"${amount:.{max(2, 1 - math.floor(math.log10(amount)))}f}"


def number(value: float) -> str:
    """One decimal, left out when it is zero: '13.8', '42'."""
    return f"{value:,.1f}".removesuffix(".0")


def pct(value: float) -> str:
    return f"{value:.1f}%"


def gap_words(gap: float) -> str:
    """'$5 more' or '$5 less'."""
    return f"{money(abs(gap))} {'less' if gap < 0 else 'more'}"


def span(values: Iterable[float], show: Callable[[float], str]) -> str:
    """The lowest and the highest as they are shown: '$0.013 to $0.015', or one if they agree."""
    found = sorted(values)
    low, high = show(found[0]), show(found[-1])
    return low if low == high else f"{low} to {high}"


def more(
    values: Sequence[float],
    up: str = "more",
    down: str = "less",
    show: Callable[[float], str] = pct,
) -> str:
    """Differences in words: '4.2% more', '22.2% to 37.4% more', '0.1% less to 14.3% more'."""
    if min(values) < 0 <= max(values):
        return f"{show(-min(values))} {down} to {show(max(values))} {up}"
    return f"{span(map(abs, values), show)} {up if values[0] >= 0 else down}"


def code(text: str) -> str:
    return f"`{text}`"


def length(ticks: int) -> str:
    """'50 ticks (about 2 days)'."""
    return f"{ticks} ticks (about {plural(round(ticks / HOURS), 'day')})"


def config_path(config: str) -> str:
    """The config file of a config's name, from the repository root."""
    return f"configs/{config}.toml"


def spans(seeds: Iterable[int]) -> list[str]:
    """Seeds as ranges: ['0-2', '7']."""
    found: list[list[int]] = []
    for seed in sorted(set(seeds)):
        if found and seed == found[-1][1] + 1:
            found[-1][1] = seed
        else:
            found.append([seed, seed])
    return [str(a) if a == b else f"{a}-{b}" for a, b in found]


def seeds_named(seeds: Iterable[int]) -> str:
    """'seed 0' or 'seeds 0-2 and 7'."""
    found = set(seeds)
    return f"seed{'' if len(found) == 1 else 's'} {names(spans(found))}"


def table(header: Sequence[str], rows: Iterable[Sequence[str]], left: int = 1) -> list[str]:
    """A Markdown table, its first `left` columns aligned left and the others right."""
    marks = ["---" if i < left else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(marks) + "|"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]
