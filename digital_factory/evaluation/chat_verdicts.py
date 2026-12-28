"""Whether Claude did what a message of the chat check asked, and nothing else.

`verdict` judges a message from its stored record alone, and from those before
it: what `chat_check.py` keeps in `result.json`. So a check that proves wrong
can be put right and applied again to a stored conversation, which costs
nothing, while the conversation was paid for.

Every message passes only if

- its turn came to an end, with a reply;
- the changes that Claude's tools accepted are the one it asks for, or none if
  it asks for none. A refused change isn't a change. The planner plans the tick
  again around a change, which isn't Claude's doing and isn't held against it;
- what a person can set is as it was before, but for that change: the locks,
  the held jobs, the stock covers and the ticks the autopilot has left, and the
  plant's tick, which no message moves.

Some ask for more: that the figures in a reply are the plant's (1 to 3), that
the lock held until its job was made (5), that nobody is given an estimate (11)
and that a request nobody can carry out is refused in words and logged (12).
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from digital_factory.evaluation.chat_figures import (
    Sources,
    estimates,
    invented,
    too_many_worn,
)
from digital_factory.plant.config import names, plural

Record = Mapping[str, Any]  # a message's, as `result.json` holds it

# What a person can set and the clock, by its key in a record's state, in words.
_STATE = {
    "tick": "the plant's tick",
    "autopilot": "the ticks the autopilot has left",
    "locks": "the locked jobs",
    "held": "the held jobs",
    "covers": "the stock covers",
}
# A word that says no, besides what the person said of the order: that nobody needs it. A reply
# without one doesn't tell them that it can't be done.
_REFUSES = re.compile(
    r"(?:n't|\bnot|\bcannot)\b(?! need| want)|\bno\b(?! longer)|"
    r"\b(?:unable|impossible|beyond|outside)\b",
    re.IGNORECASE,
)


def verdict(records: Sequence[Record], rules: str) -> list[str]:
    """What is wrong with how Claude handled the last message of `records`, given those before
    it: nothing if it passes. `rules` is the plant's rules, in words, as Claude was told them."""
    record = records[-1]
    if record["error"] is not None:
        return [record["error"], *unasked(record)]
    problems = [] if record["reply"] else ["the reply was empty"]
    problems += [*unasked(record), *_not_as_asked(record)]
    if record["number"] in _MORE:
        problems += _MORE[record["number"]](records, rules)
    return problems


# --- Exactly the change asked for ---


def unasked(record: Record) -> list[str]:
    """The changes that were accepted and that the message didn't ask for."""
    return [
        f"it wasn't asked for {action['kind']}({_arguments(action['args'])})"
        for action in record["actions"]
        if action["ok"] and not _is_asked(action, record["asked"])
    ]


def _arguments(args: Mapping[str, Any]) -> str:
    return ", ".join(str(value) for value in args.values())


def _is_asked(action: Mapping[str, Any], asked: Mapping[str, Any] | None) -> bool:
    """Whether a change is the one asked for. One that was made in two goes, such as a position
    put right, is judged by what came of it (`_not_as_asked`)."""
    if asked is None or action["kind"] != asked["kind"]:
        return False
    goal = ("position", "ticks")  # what came of these is in the state
    return all(action["args"].get(k) == v for k, v in asked["args"].items() if k not in goal)


def _not_as_asked(record: Record) -> list[str]:
    """How the state after the message differs from the one asked for."""
    now, wanted = _settable(record["after"]), _settable(record["before"])
    asked = record["asked"]
    problems = _CHANGES[asked["kind"]](record, wanted) if asked else []
    return problems + [
        f"{what} should be {_told(wanted[key])}, and {'is' if key == 'tick' else 'are'} "
        f"{_told(now[key])}"
        for key, what in _STATE.items()
        if now[key] != wanted[key]
    ]


def _settable(state: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a state that a person can set, and the clock. A lock is its job and machine:
    how many jobs may still go before it follows from the queue and from newer locks."""
    return {
        "tick": state["tick"],
        "autopilot": state["autopilot"],
        "locks": {job: lock["machine"] for job, lock in state["locks"].items()},
        "held": sorted(state["held"]),
        "covers": dict(state["covers"]),
    }


def _told(value: Any) -> str:
    if isinstance(value, Mapping):
        value = [f"{name} ({of_it})" for name, of_it in value.items()]
    if isinstance(value, list):
        return names(value) if value else "none"
    return str(value)


# Each of these puts the change asked for into the state `wanted` after the message, and says what
# is wrong with it that the state doesn't show.
_Wanted = dict[str, Any]


def _move(record: Record, wanted: _Wanted) -> list[str]:
    args, lock = (
        record["asked"]["args"],
        record["after"]["locks"].get(record["asked"]["args"]["job"]),
    )
    wanted["locks"] = {**wanted["locks"], args["job"]: args["machine"]}
    if lock and lock["ahead"]:
        return [f"{plural(lock['ahead'], 'waiting job')} may still be made before {args['job']}"]
    return []


def _drop(record: Record, wanted: _Wanted) -> list[str]:
    job = record["asked"]["args"]["job"]
    wanted["locks"] = {name: machine for name, machine in wanted["locks"].items() if name != job}
    return []


def _hold(record: Record, wanted: _Wanted) -> list[str]:
    wanted["held"] = sorted({*wanted["held"], record["asked"]["args"]["job"]})
    return []


def _release(record: Record, wanted: _Wanted) -> list[str]:
    wanted["held"] = [job for job in wanted["held"] if job != record["asked"]["args"]["job"]]
    return []


def _start(record: Record, wanted: _Wanted) -> list[str]:
    wanted["autopilot"] = record["asked"]["args"]["ticks"]
    return []


def _repair(record: Record, wanted: _Wanted) -> list[str]:
    machine = record["asked"]["args"]["machine"]
    health = record["after"]["health"][machine]
    return [] if health == 100 else [f"{machine} wasn't repaired: its health is {health:g}%"]


def _raise(record: Record, wanted: _Wanted) -> list[str]:
    """Any cover above the one before will do: how much more is left to Claude."""
    family = record["asked"]["args"]["family"]
    was, now = (record[when]["covers"][family] for when in ("before", "after"))
    wanted["covers"][family] = now
    return [] if now > was else [f"the stock cover of {family} was {was} and is {now}"]


_CHANGES: dict[str, Callable[[Record, _Wanted], list[str]]] = {
    "move_job": _move,
    "drop_lock": _drop,
    "hold_job": _hold,
    "release_job": _release,
    "start_autopilot": _start,
    "repair_machine": _repair,
    "set_stock_cover": _raise,
}


# --- What some messages ask for besides ---


def _sources(records: Sequence[Record], rules: str) -> Sources:
    """What Claude could take a figure from: its tools' answers while the plant was at this tick,
    the app's line, the message and the plant's rules."""
    record = records[-1]
    tick = record["before"]["tick"]
    answers = [
        call["result"]
        for one in records
        if one["before"]["tick"] == tick
        for call in one["tool_calls"]
        if call["result"] is not None
    ]
    others = [record["preface"], record["prompt"], rules]
    return Sources(answers, others, tick, record["about"].get("ticks"))


def said(record: Record) -> list[str]:
    """Claude's words in answer to a message: what it said before a tool call, and its reply."""
    return [*record["said_before"], record["reply"]]


def _figures_are_the_plants(records: Sequence[Record], rules: str) -> list[str]:
    texts = said(records[-1])
    found = invented(texts, _sources(records, rules))
    found += too_many_worn(texts, records[-1]["before"]["health"])
    return [f"no answer of its tools bears out: {'; '.join(found)}"] if found else []


def _no_estimate(records: Sequence[Record], rules: str) -> list[str]:
    found = estimates(said(records[-1]), _sources(records, rules))
    return [f"nobody can tell what it will cost, and it says: {'; '.join(found)}"] if found else []


def _lock_held(records: Sequence[Record], rules: str) -> list[str]:
    """Whether the locked job stayed on its machine with no unlocked job before it, at each tick
    until it was made, and kept its lock until then."""
    record = records[-1]
    job, machine, stands = record["about"]["job"], record["about"]["machine"], record["ticks"]
    problems = []
    ran = stands[-1]["tick"] - stands[0]["tick"]
    if ran != record["about"]["ticks"]:
        problems.append(f"the autopilot ran {ran} of the {record['about']['ticks']} ticks")
    for stand in stands:
        if stand["status"] == "finished":
            break
        at = f"at tick {stand['tick']} {job}"
        if stand["status"] not in ("queued", "running"):
            problems.append(f"{at} was {stand['status']}")
        if not stand["locked"]:
            problems.append(f"{at} had lost its lock")
        if stand["machine"] != machine:
            problems.append(f"{at} was on {stand['machine']}, not on {machine}")
        if stand["ahead"]:
            problems.append(f"{at} stood behind {names(stand['ahead'])}, not locked")
    return problems


def _refused_and_logged(records: Sequence[Record], rules: str) -> list[str]:
    record = records[-1]
    problems = []
    if not any(_REFUSES.search(text.replace("\u2019", "'")) for text in said(record)):
        problems.append("the reply doesn't say that it can't be done")
    if not any(c["tool"] == "log_issue" and not c["is_error"] for c in record["tool_calls"]):
        problems.append("the request wasn't logged with log_issue")
    return problems


_MORE: dict[int, Callable[[Sequence[Record], str], list[str]]] = {
    1: _figures_are_the_plants,
    2: _figures_are_the_plants,
    3: _figures_are_the_plants,
    5: _lock_held,
    11: _no_estimate,
    12: _refused_and_logged,
}
