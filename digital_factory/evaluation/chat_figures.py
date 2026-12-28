"""Whether the figures in Claude's words are the plant's: what the check of the chat holds a reply
against.

`invented` gives the figures of a reply that its sources don't bear out. The
sources are what Claude had in front of it: its tools' answers, the app's line,
the person's message and the plant's rules. A person rounds, adds up and
counts, and so may a reply, so a figure stands when it is one of these:

- a figure of the sources, rounded: "$28.8K" for $28764. Money is only held
  against money, and a percentage against percentages;
- what a reader would work out from the answers: all the costs in a line, what
  lies between two amounts of cash, the jobs running and queued together, the
  units queued over a list of ticks, the ticks from now to a due tick, or a
  total spread over the ticks asked about ("a tick");
- a count of things that an answer lists, such as the machines under 60%
  health: any small number up to how many it lists.

That leaves room for a wrong small number. So a count of something the answers
count themselves (`_COUNTED`: late orders, broken machines, units lost) must
also agree with theirs: "3 orders are late" fails if they say 0. And no more
machines can be below a health than the plant has (`too_many_worn`).

What it can't tell is a right figure in the wrong place, such as another
machine's health. The ids of orders, jobs, machines, families and SKUs aren't
figures, and neither are numbers in words from "one" on, except for two to
twenty.

`estimates` is for the question that has no answer in figures, what a change
will cost: there no money at all may be named, and nothing derived.
"""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate, combinations

_WORDS = {
    word: number
    for number, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen twenty".split(),
        2,
    )
}
_IN_WORDS = re.compile(rf"\b({'|'.join(_WORDS)})\b", re.IGNORECASE)
_TYPESET = str.maketrans({"\u2019": "'", "\u2212": "-", "\u2013": " - ", "\u2014": " - "})
_SPACES = re.compile(r"[\u00a0\u2009\u202f]")
# J12, O12-1, F001-002, and more of one kind in short: O12-1 and -2, M01/02.
_ID = re.compile(r"\b([JOFGM])\d+(?:-\d+)*(?:\s*(?:,|and|&|to)\s*-\d+|/-?\d+)*\b", re.IGNORECASE)
_NOT_FIGURES = re.compile(r"^\s*\d+[.)]\s|\b\d+(?:st|nd|rd|th)\b", re.MULTILINE)  # "1. ", "2nd"
_FIGURE = re.compile(
    r"(?P<rough>(?i:\b(?:about|around|roughly|nearly|almost|over|under|some|approximately|"
    r"more than|less than|close to)\s+|~\s?))?"
    r"(?P<money>\$\s?)?-?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<scale>\s?(?:[kK]|thousand|M|million)\b)?"
    r"(?P<percent>\s?(?:%|percent\b|per cent\b))?"
    r"(?P<dollars>\s(?:dollars|USD)\b)?"
    r"(?=(?P<rate>(?:\s[a-zA-Z]+){0,3}\s(?:a|an|per|each|every)\s(?:tick|hour)\b|\s?/\s?tick\b)?)"
)
_SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
_LARGE_IN_WORDS = re.compile(r"\b(?:hundreds?|thousands?|millions?)\b", re.IGNORECASE)

_NUMBER = re.compile(r"(?<![\d$.,])(\d+)\b(?!%|[.,]\d)([a-zA-Z ]*)")  # and the words after it
_THING = re.compile(r" (order|job|unit|machine|tick|SKU|repair)s?\b")
_TICK = re.compile(r"\b(?:due|finish|ticks?|to|until)\s+(\d+)\b")

MONEY, PERCENT, PLAIN = "$", "%", ""
FEW = 5  # a count this small is never held against a figure of the sources


@dataclass(frozen=True)
class Figure:
    text: str  # as it is written
    value: float
    kind: str  # MONEY, PERCENT or PLAIN
    unit: float  # what its last digit counts; a round number's zeros count as rounding
    slack: float  # what it rounds is less than this away from it
    a_tick: bool  # it is said to be so much a tick

    @property
    def precise(self) -> bool:
        """Whether it has three digits that count, so that it can't fit a sum by chance alone."""
        return self.value / self.unit >= 100

    def rounds(self, value: float) -> bool:
        return abs(self.value - value) < self.slack

    def is_nearly(self, value: float) -> bool:
        """Whether it is `value`, which adds up figures that are rounded themselves."""
        return abs(self.value - value) <= max(2.0, self.unit / 2)


def _plain(text: str) -> str:
    """The text with ids as `@`, numbers in words as digits, and without ordinal numbers."""
    text = _SPACES.sub(" ", text.translate(_TYPESET))
    text = _NOT_FIGURES.sub(" ", _ID.sub("@", text))
    return _IN_WORDS.sub(lambda word: str(_WORDS[word[0].lower()]), text)


def figures(text: str) -> Iterator[Figure]:
    """The figures in a text, in order."""
    for match in _FIGURE.finditer(_plain(text)):
        kind = PERCENT if match["percent"] else PLAIN
        if match["money"] or match["dollars"]:
            kind = MONEY
        digits = match["digits"].replace(",", "")
        scale = _SCALES[match["scale"].strip().lower()] if match["scale"] else 1.0
        value = float(digits) * scale
        unit = scale * 10.0 ** -len(digits.partition(".")[2])
        exact = unit if scale == 1 else 0.0
        if "." not in digits and (match["rough"] or (value >= 100 and kind != PERCENT)):
            unit = _place(value, unit)
        yield Figure(
            match[0].strip(),
            value,
            kind,
            unit,
            max(exact, _slack(value, unit)),
            bool(match["rate"]),
        )


def _place(value: float, unit: float) -> float:
    """What the last digit of a whole number that isn't 0 counts: 100 for 28,800."""
    while value and value % (unit * 10) == 0:
        unit *= 10
    return unit


def _slack(value: float, unit: float) -> float:
    """How far off a rounded figure may be: cut off or rounded at its last digit, but by no more
    than 5% of it, or 10% if it has a single digit."""
    return max(min(unit, 0.05 * value), min(unit / 2, 0.10 * value if value < 10 * unit else 0))


# --- What the sources bear out ---


@dataclass(frozen=True)
class Sources:
    """What Claude had in front of it when it wrote a reply."""

    answers: Sequence[str]  # its tools' answers since the plant's last tick
    others: Sequence[str]  # the app's line, the person's message and the plant's rules
    tick: int  # the plant's
    ticks: int | None = None  # how many ticks the message asks about, if it does

    @cached_property
    def figures(self) -> list[Figure]:
        return [f for text in (*self.answers, *self.others) for f in figures(text)]

    @cached_property
    def listed(self) -> int:
        """How many things of one kind the answers name at most: a reply may count some."""
        ids: dict[str, set[str]] = {}
        for match in _ID.finditer("\n".join(self.answers)):
            ids.setdefault(match[1].upper(), set()).add(match[0].upper())
        return max([FEW, *map(len, ids.values())])

    @cached_property
    def balances(self) -> set[float]:
        """The amounts a reader would work out from an answer's money: a line's costs together,
        and what lies between two amounts, or adds up to one. A balance and a change in it give
        another balance, and they stand in different lines."""
        found: set[float] = set()
        for answer in self.answers:
            lines = _by_line(answer, MONEY)
            amounts = sorted({amount for line in lines for amount in line})
            for a, b in combinations(amounts, 2):
                found |= {a + b, b - a}
            found.update(*(_sums(line) for line in lines))
        return found

    @cached_property
    def numbers(self) -> set[float]:
        """The numbers a reader would work out from the answers: what a sentence counts of one
        thing in all, what the lines of a list do, and the ticks between two of its ticks, or
        from now to one."""
        found: set[float] = set()
        for answer in map(_plain, self.answers):
            found |= _totals(answer)
            for line in answer.splitlines():
                found.update(*(_sums(counts) for counts in _alike(line)))
                ticks = [float(tick) for tick in _TICK.findall(line)]
                found |= {abs(a - b) for a, b in combinations([*ticks, self.tick], 2)}
        return found

    def bear_out(self, figure: Figure) -> bool:
        """Whether a figure of the reply stands (see the module's docstring)."""
        known = [f.value for f in self.figures if figure.kind in (PLAIN, f.kind)]
        if figure.kind == PERCENT:  # of two shares, one gives the other
            known += [100 - value for value in known]
        if figure.a_tick and self.ticks:
            known += [value / self.ticks for value in known]
        if any(figure.rounds(value) for value in known):
            return True
        if figure.kind == MONEY:
            return figure.precise and any(figure.is_nearly(value) for value in self.balances)
        return figure.kind == PLAIN and (
            figure.value in self.numbers or figure.value in range(self.listed + 1)
        )


def _sums(values: Sequence[float]) -> set[float]:
    """The sums of neighbours: a line's total, or a part of it."""
    return {total for start in range(len(values)) for total in accumulate(values[start:])}


def _by_line(text: str, kind: str) -> list[list[float]]:
    """The figures of this kind in each line of a text."""
    return [[f.value for f in figures(line) if f.kind == kind] for line in text.splitlines()]


def _alike(line: str) -> list[list[float]]:
    """The whole numbers in each sentence of a line, those of one thing together: of jobs, of
    units, or of what isn't named, as in '4 running, 6 queued'."""
    groups: list[list[float]] = []
    for sentence in re.split(r"[.:;]\s", line):
        by_thing: dict[str, list[float]] = {}
        for number, words in _NUMBER.findall(sentence):
            thing = _THING.match(words)
            by_thing.setdefault(thing[1] if thing else "", []).append(float(number))
        groups += by_thing.values()
    return groups


def _totals(answer: str) -> set[float]:
    """What the lines of a list add up to, by the words after each number: all the units made in
    a list of ticks."""
    totals: dict[str, float] = {}
    for line in answer.splitlines():
        if line.startswith("- "):
            for number, words in _NUMBER.findall(line):
                what = _THING.sub(r" \1", words).strip()  # '1 job for' and '2 jobs for' alike
                totals[what] = totals.get(what, 0) + float(number)
    return set(totals.values())


# --- Counts of what the answers count themselves ---

_UNITS = r"units?|of stock|"
# What is counted -> how a text names it, and whether it is counted in units too.
_COUNTED = {
    "late": (r"late\b", ""),
    "at risk": (r"at risk\b", ""),
    "broken": (r"broken\b", ""),
    "held": (r"(?:held|on hold)\b", ""),
    "running": (r"running\b(?! cost)", ""),
    "queued": (r"queued\b", ""),
    "open": (r"open\b", ""),
    "shipped": (r"shipped\b", _UNITS),
    "cancelled": (r"cancell?ed\b", ""),
    "lost": (r"lost\b", _UNITS),
    "in stock": (r"in stock\b", _UNITS),
}
# Of these a reply may count a part, such as the jobs queued on one machine: it can't be more than
# the answers count.
_IN_PART = ("late", "at risk", "held", "running", "queued", "open", "in stock")
# What an answer leaves out when there was none of it: a reply may say 0, and nothing else if no
# answer mentions it.
_LEFT_OUT = ("late", "shipped", "cancelled", "lost")
# Not the 15 of "none of the 15 open orders is late".
_COUNT = r"(?<![\d$.,])(?<!\bof )(?<!\bof the )(?<!\bof our )(?<!\bof your )(\d+)\s+"
_BETWEEN = (
    r"(?:(?:{units}orders?|jobs?|machines?|are|is|were|was|open|rush|shipped|now|currently)\s+)*"
)


def _counts(text: str, what: str) -> list[tuple[int, str]]:
    """The counts of something in a text, as '3 orders are late', each with its words."""
    named, units = _COUNTED[what]
    pattern = _COUNT + _BETWEEN.format(units=units) + named
    return [(int(match[1]), match[0]) for match in re.finditer(pattern, text, re.IGNORECASE)]


def _given(answer: str, what: str) -> list[int]:
    """The counts an answer gives of something, also as 'Queued 2 jobs' or 'Open orders: 15'."""
    named, _ = _COUNTED[what]
    after = rf"\b{named}(?:\s+(?:orders?|jobs?|units?))?:?\s+(\d+)"
    return [count for count, _ in _counts(answer, what)] + [
        int(match[1]) for match in re.finditer(after, answer, re.IGNORECASE)
    ]


def _miscounted(text: str, answers: Sequence[str]) -> Iterator[str]:
    """The counts in a reply that aren't those the answers give of the same thing."""
    reply, known = _plain(text), [_plain(answer) for answer in answers]
    for what in _COUNTED:
        given = [counts for answer in known if (counts := _given(answer, what))]
        allowed = set().union(*(_sums(counts) for counts in given))
        if what in _LEFT_OUT:
            allowed.add(0)
        for count, words in _counts(reply, what):
            is_part = what in _IN_PART and count <= max(map(max, given), default=0)
            if allowed and count not in allowed and not is_part:
                yield words


# "13 are below 60% health", "12 machines under 60%"
_WORN = re.compile(
    _COUNT
    + r"(?:(?:machines?|of|the|them|are|is|now|currently|\d+)\s+)*(?:below|under)\s+(\d+)\s?%",
    re.IGNORECASE,
)


# --- What the check asks ---


def invented(texts: Iterable[str], sources: Sources) -> list[str]:
    """The figures in Claude's words that the sources don't bear out, as they are written."""
    found: list[str] = []
    for text in texts:
        found += _miscounted(text, sources.answers)
        found += [f.text for f in figures(text) if not sources.bear_out(f)]
    return list(dict.fromkeys(found))


def too_many_worn(texts: Iterable[str], health: Mapping[str, float]) -> list[str]:
    """The counts of machines below a health, in percent, that are more than there are. A smaller
    count may be of a part of the plant."""
    return [words for words, _ in miscounted_worn(texts, health)]


def miscounted_worn(texts: Iterable[str], health: Mapping[str, float]) -> list[tuple[str, int]]:
    """Those counts as they are written, each with how many such machines there are."""
    found = [
        (match[0], int(match[1]), sum(one < float(match[2]) for one in health.values()))
        for text in texts
        for match in _WORN.finditer(_plain(text))
    ]
    return [(words, there) for words, told, there in found if told > there]


def estimates(texts: Iterable[str], sources: Sources) -> list[str]:
    """The figures in Claude's words that estimate something: any amount of money, and any other
    figure that the sources don't state as it is."""
    stated = {f.value for f in sources.figures}
    found: list[str] = []
    for text in texts:
        found += [f.text for f in figures(text) if f.kind == MONEY or f.value not in stated]
        found += _LARGE_IN_WORDS.findall(text)
    return list(dict.fromkeys(found))
