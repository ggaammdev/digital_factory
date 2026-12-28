"""The evaluation report's section on the check of the chat (`chat_check.py`): what passed, what
failed and why, and what the check can't tell.

A check is one conversation, an example and no rate, and the section doesn't
rank the models. Where two models can't be compared at all it says so, and why:
that is worked out from the stored conversations (`_not_comparable`).
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import combinations
from statistics import mean
from typing import Any

from digital_factory.evaluation.chat_figures import miscounted_worn
from digital_factory.evaluation.chat_verdicts import said, unasked
from digital_factory.evaluation.report_runs import Run
from digital_factory.evaluation.report_text import code, price, table
from digital_factory.plant.config import names, plural

Record = Mapping[str, Any]  # a message's, as `result.json` holds it


# Mistakes that the checks passed and a person found by reading the replies: the run's folder, the
# message, words of the reply, and what is wrong. Told only while the reply has those words.
SLIPS = (
    (
        ("large__chat-claude-haiku-5-5__seed0", 3),
        "to $294,062 at the end of tick 19",
        "gave the cash at one tick as that at the end of the tick before",
    ),
    (
        ("small__chat-claude-opus-5-5__seed0", 2),
        "because no machine was free to pick its next job",
        "gave a reason for the order of two jobs that the tool hadn't given",
    ),
    (
        ("small__chat-claude-haiku-5-5__seed0", 2),
        "I can't confirm from this answer that J46 is the job ahead of it",
        "said it couldn't confirm that J46 was ahead of J50, which it was: the tool's answer "
        "didn't name the job then",
    ),
)
# The run and message whose miscount the checks passed at first, until one for such counts was
# added after it was found by reading.
FIRST_PASSED = ("large__chat-claude-opus-5-5__seed0", 1)


def model_of(run: Run) -> str:
    return code(run.result["model"])


def records(chats: Iterable[Run]) -> Iterator[tuple[Run, Record]]:
    return ((run, record) for run in chats for record in run.result["messages"])


def tally(chats: Sequence[Run]) -> str:
    """'47 of 48 messages'."""
    every = [record["passed"] for _, record in records(chats)]
    return f"{sum(every)} of {len(every)} messages"


def as_asked(chats: Sequence[Run]) -> str:
    """Whether Claude did what it was asked to do, and nothing else."""
    done = [record["passed"] for _, record in records(chats) if record["asked"]]
    others = sum(len(unasked(record)) for _, record in records(chats))
    many = f"all {len(done)}" if all(done) else f"{sum(done)} of the {len(done)}"
    return (
        f"carried out {many} requests its tools allow, and changed {others or 'nothing'} it "
        "wasn't asked to"
    )


def chat_section(chats: Sequence[Run]) -> list[str]:
    if not chats:
        return []
    first = chats[0].result
    head = ("Plant", "Model", "Passed", "Cost", "Cost a message", "Seconds a message", "Slowest")
    return [
        "In the chat Claude is the operator: it answers a person's questions and carries out what "
        "they ask. It takes no part in a tick. This check asks one thing: does Claude do what a "
        "person asks, and nothing else? It doesn't measure profit.",
        "",
        f"It is a fixed conversation of {len(first['messages'])} messages, on seed "
        f"{first['seed']}, after {code(chats[0].planner)} has run the plant for {first['ticks']} "
        "ticks. Code judges each answer, not another AI model: by what changed in the plant and, "
        "for some messages, by the figures and the words of the reply.",
        "",
        *table(head, [_row(run) for run in chats], left=2),
        f"In {plural(len(chats), 'conversation')} Claude {as_asked(chats)}. One conversation on "
        "each plant with each model is an example, not a rate.",
        "",
        *_failures(chats),
        *_not_comparable(chats),
        *_unseen(chats),
        *_messages(chats[0]),
    ]


def _row(run: Run) -> list[str]:
    result, messages = run.result, run.result["messages"]
    seconds = [record["seconds"] for record in messages]
    return [
        run.config,
        model_of(run),
        f"{result['passed']} of {len(messages)}",
        price(result["cost"]),
        price(result["cost"] / len(messages)),
        f"{mean(seconds):.1f}",
        f"{max(seconds):.1f}",
    ]


# What failed ----------------------------------------------------------------


def _failures(chats: Sequence[Run]) -> list[str]:
    failed = [(run, record) for run, record in records(chats) if not record["passed"]]
    if not failed:
        return ["No message failed.", ""]
    return [
        f"**What failed:** {plural(len(failed), 'message')}.",
        "",
        *(
            f'- {model_of(run)} on the {run.config} plant, message {record["number"]}, "'
            f'{record["prompt"]}": {_reason(record)}.'
            for run, record in failed
        ),
        "",
    ]


def _reason(record: Record) -> str:
    """Why a message failed: a miscount with the right count, anything else as the check put it."""
    wrong = miscounted_worn(said(record), record["before"]["health"])
    if wrong and len(record["why"]) == 1:
        return names(
            f'it miscounted worn machines, "{words}", where {n} is right' for words, n in wrong
        )
    return "; ".join(record["why"])


# What can't be compared or seen ----------------------------------------------


def _not_comparable(chats: Sequence[Run]) -> list[str]:
    """What stands between the models' results: other code, other answers of the tools, other
    messages. [] if nothing does."""
    pairs = [(a, b) for a, b in combinations(chats, 2) if a.config == b.config]
    found = [
        f'On the {a.config} plant, message {one["number"]} was "{one["prompt"]}" for '
        f'{model_of(a)} and "{other["prompt"]}" for {model_of(b)}, so those answers can\'t be '
        "compared."
        for a, b in pairs
        for one, other in zip(a.result["messages"], b.result["messages"], strict=False)
        if one["prompt"] != other["prompt"]
    ]
    if any(a.result["commit"] != b.result["commit"] for a, b in pairs):
        tools = sorted({tool for pair in pairs for tool in _changed_tools(*pair)})
        told = f", and the answer of a tool ({names(map(code, tools))}) changed" if tools else ""
        found.insert(0, f"They were measured on different versions of the code{told} in between.")
    if not found:
        return []
    models = names(dict.fromkeys(map(model_of, chats)))
    return [f"**This doesn't rank {models}.** " + " ".join(found), ""]


def _changed_tools(a: Run, b: Run) -> set[str]:
    """The tools that gave the two models different answers to the same question before either had
    changed anything: the plants were the same then, so the tool was not."""
    answers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for run in (a, b):
        for record in run.result["messages"]:
            if record["asked"] or record["actions"]:
                break
            for call in record["tool_calls"]:
                answers[call["tool"], json.dumps(call["args"], sort_keys=True)].add(call["result"])
    return {tool for (tool, _), found in answers.items() if len(found) > 1}


def _unseen(chats: Sequence[Run]) -> list[str]:
    """What the checks passed and shouldn't have, as far as it is known, and that a check was
    added after the conversations."""
    replies = {(run.folder, record["number"]): (run, record) for run, record in records(chats)}
    slips = [
        f"{model_of(replies[where][0])} on the {replies[where][0].config} plant {what} (message "
        f"{where[1]})"
        for where, words, what in SLIPS
        if where in replies and words in replies[where][1]["reply"]
    ]
    text = (
        "**What the checks can't see.** They find a figure that no tool gave Claude, but not a "
        "right figure in the wrong place, nor a wrong reason."
    )
    if slips:
        text += (
            f" Reading the replies found {plural(len(slips), 'slip')} in answers that passed, and "
            f"the tally counts them as passed: {'; '.join(slips)}."
        )
    first = replies.get(FIRST_PASSED)
    if first and not first[1]["passed"]:
        text += (
            " The miscount above had passed at first, too. A check of such counts was then added, "
            "and the conversations were judged again from their stored text."
        )
    return [text, ""]


def _messages(run: Run) -> list[str]:
    rows = [
        [str(record["number"]), record["asks"], record["prompt"]]
        for record in run.result["messages"]
    ]
    return [
        "**The messages.** The names in them are picked by code from the plant's state:",
        "",
        *table(("", "What it asks", f"As sent on the {run.config} plant"), rows, left=3),
    ]
