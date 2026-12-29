"""The command line, `python -m digital_factory`: a planner runs the plant, and a person steps it,
sets the autopilot and talks to Claude, the operator.

What is typed at the prompt is one of the commands in `COMMANDS`, which are free
and need no credentials, or else a message to Claude. A message doesn't move the
plant's clock. If Claude set the autopilot, its ticks run once the reply is over.

With `--review` it is the command line of Claude's review instead
(`ui/review_cli.py`), in which Claude takes part in every tick.
"""

import logging
import re
import signal
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from types import FrameType

from digital_factory.agent import conversation
from digital_factory.agent.conversation import AgentEvent
from digital_factory.agent.operator import Operator
from digital_factory.agent.operator_answers import happened
from digital_factory.agent.operator_tools import CHANGING_TOOLS
from digital_factory.plant.config import PlantConfig, dollars, plural
from digital_factory.plant.interface import Snapshot
from digital_factory.plant.summary import is_at_risk, is_late
from digital_factory.policies.loop import MAX_AUTOPILOT_TICKS, ControlLoop, RecentTick
from digital_factory.policies.policy_files import TRAINING_COMMAND, check_policy, policy_path
from digital_factory.policies.registry import PLANNER_NAMES, RL_PLANNER, default_planner
from digital_factory.ui import review_cli
from digital_factory.ui.session import (
    NO_POLICY,
    new_operator,
    no_tick_reason,
    training_command,
)

COMMANDS = "status, step, autopilot N, locks, drop J12, exit"

# What failed is printed at the prompt, so its line in the log needn't be there too.
_NOT_ON_SCREEN = logging.NullHandler()


@contextmanager
def _on_ctrl_c(handler: Callable[[int, FrameType | None], None]) -> Iterator[None]:
    """Have Ctrl+C call `handler` for a while."""
    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


# --- The clock ---


@contextmanager
def _failure_ends_the_command(when: str) -> Iterator[None]:
    """Around what the planner and the plant do. No tick after a failure of theirs could be
    trusted, so it ends the command, with an exit status of 1 and a message that says what
    failed."""
    try:
        yield
    except Exception as error:
        # Any kind of failure, but none goes on from here: the command ends with it.
        raise SystemExit(
            f"Stopped {when}: the planner or the plant failed ({type(error).__name__}: {error})."
        ) from error


def tick_line(worked: RecentTick, now: Snapshot) -> str:
    """A worked tick in one line: the orders it shipped and cancelled, and the plant's cash and
    open orders after it."""
    late = sum(is_late(order, now.tick) for order in now.orders)
    at_risk = sum(is_at_risk(order, now.tick) for order in now.orders)
    shipped, shipped_late, cancelled = (
        worked.totals[f"orders_{what}"] for what in ("shipped", "shipped_late", "cancelled")
    )
    return (
        f"Tick {worked.tick:>3} | shipped {shipped:>2} ({shipped_late} late), {cancelled} cancelled"
        f" | cash {dollars(round(now.cash)):>8}"
        f" | open now {len(now.orders):>3} ({late} late, {at_risk} at risk)"
    )


def work_tick(loop: ControlLoop) -> RecentTick:
    """Work the planned tick and print its line."""
    with _failure_ends_the_command(f"in tick {loop.plant.snapshot().tick}"):
        loop.step()
    worked = loop.recent[-1]
    print(tick_line(worked, loop.plant.snapshot()), flush=True)
    return worked


def run_autopilot(loop: ControlLoop) -> None:
    """Work the ticks the autopilot has left, a line each, without a pause between them.

    Ctrl+C pauses it once the current tick is over: stopping in the middle would
    leave a tick worked and the next one not planned. So a second Ctrl+C, which
    stops at once, ends the command.
    """
    ticks, cash = loop.remaining, loop.plant.snapshot().cash
    worked: list[RecentTick] = []
    paused = False

    def request_pause(signum: int, frame: FrameType | None) -> None:
        nonlocal paused
        if paused:
            raise KeyboardInterrupt
        paused = True
        print("\n[Autopilot] Pausing after this tick. Press Ctrl+C again to quit now.", flush=True)

    print(f"[Autopilot] Running {plural(ticks, 'tick')}. Press Ctrl+C to pause.", flush=True)
    with _on_ctrl_c(request_pause):
        while loop.remaining:
            worked.append(work_tick(loop))
            if paused:
                loop.pause()
    print(f"[Autopilot] {_ending(loop, len(worked), ticks)}")
    now = loop.plant.snapshot().cash
    print(
        f"[Autopilot] In all: {happened(worked)}. Cash {'down' if now < cash else 'up'} "
        f"{dollars(round(abs(now - cash)))} to {dollars(round(now))}."
    )


def _ending(loop: ControlLoop, worked: int, ticks: int) -> str:
    """How a run of the autopilot ended, after `worked` of its `ticks`."""
    if worked == ticks:
        return f"Finished {plural(ticks, 'tick')}."
    why = f"Stopped after {worked} of {ticks} ticks. {loop.stopped}"
    return why if loop.stopped else f"Paused by you after {worked} of {ticks} ticks."


# --- The commands ---


def step(loop: ControlLoop) -> None:
    """Work one tick, if the plant has one left."""
    if reason := no_tick_reason(loop.plant):
        print(f"No tick was worked. {reason}")
        return
    work_tick(loop)


def start_autopilot(loop: ControlLoop, ticks: str) -> None:
    """Run as many ticks as was typed, or say why it can't."""
    if not ticks.isdecimal() or not 1 <= int(ticks) <= MAX_AUTOPILOT_TICKS:
        print(f"Type 'autopilot N', with N the ticks to run, from 1 to {MAX_AUTOPILOT_TICKS}.")
        return
    loop.start(int(ticks))
    if loop.stopped:
        print(f"The autopilot can't run a tick. {loop.stopped}")
        return
    run_autopilot(loop)


def drop(loop: ControlLoop, job: str) -> None:
    """Give a locked job back to the planner."""
    if all(lock.job != job for lock in loop.settings.locks):
        print(f"{job} isn't locked. Type 'locks' to see the jobs that are.")
        return
    with _failure_ends_the_command(f"while planning without the lock of {job}"):
        loop.drop_lock(job)
    print(f"Lock of {job} dropped: the planner treats it like any other job again.")


def carry_out(operator: Operator, text: str) -> None:
    """A line typed at the prompt: a command, in capitals or not, or a message to Claude."""
    loop, typed = operator.loop, text.lower().split()
    match typed:
        case ["status"]:
            print(operator.tools.status_text())
            review_cli.print_cover(loop.settings)
        case ["step"]:
            step(loop)
        case ["autopilot"] | ["autopilot", _]:
            start_autopilot(loop, "".join(typed[1:]))
        case ["locks"]:
            print(operator.tools.locks_text())
        case ["drop", *job] if re.fullmatch(r"j\d+", "".join(job)):
            drop(loop, "".join(job).upper())
        case ["drop"]:
            print("Type 'drop' and the job's id, such as 'drop J12'.")
        case _:
            send(operator, text)


# --- Messages to Claude ---


def send(operator: Operator, text: str) -> None:
    """Send a person's message to Claude and print its turn as it happens, then run the ticks that
    the autopilot has left.

    Ctrl+C breaks the turn off. That can leave a tool call without its answer,
    with which no later request of the conversation would be accepted, so the
    conversation ends there. What Claude had changed stands, but its ticks don't run.
    """
    loop = operator.loop

    def break_off(signum: int, frame: FrameType | None) -> None:
        print("\nBreaking off, once the request Claude is answering is over.", flush=True)
        raise KeyboardInterrupt

    try:
        # Closing the turn waits for what it still does, so that nothing of it goes on after.
        with _on_ctrl_c(break_off), closing(operator.stream_message(text)) as events:
            print_turn(events)
    except KeyboardInterrupt:
        _end_if_broken(loop)
        loop.pause()
        operator.end_session()
        print(
            f"Interrupted at tick {loop.plant.snapshot().tick}. A change Claude had made stands: "
            "'locks' and 'status' show it. This conversation is over: your next message starts a "
            "new one."
        )
        return
    _end_if_broken(loop)
    if loop.remaining:
        run_autopilot(loop)


def _end_if_broken(loop: ControlLoop) -> None:
    """End the command if the planner or the plant failed in a tool of Claude's, who was told of
    it instead of us."""
    if loop.broken is not None:
        with _failure_ends_the_command("during Claude's turn"):
            raise loop.broken


def print_turn(events: Iterable[AgentEvent]) -> None:
    """Print Claude's turn: its words as they are written, and its steps (`review_cli.print_step`),
    each on lines of their own."""
    writing = replied = False  # whether the last line is still being written, and any reply was
    for event in events:
        if writing and event.kind != "text":
            print()
            writing = False
        if event.kind == "text":
            print(event.text if writing else f"Claude: {event.text}", end="", flush=True)
            writing = replied = True
        elif event.kind == "error":
            print(f"Claude's turn failed: {event.text}")
            replied = True
        elif event.kind == "refusal":
            print(f"Claude: {event.text}")
            replied = True
        else:
            review_cli.print_step(event, CHANGING_TOOLS)
    if writing:
        print()
    elif not replied:  # such as after a change that says enough
        print("Claude: (no reply)")


# --- The start ---


def _parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="python -m digital_factory",
        description="Digital Factory: a planner runs an emulated plant, on autopilot or a tick at "
        "a time, and Claude answers questions and carries out what you ask for. Only your "
        "messages to Claude are billed and need credentials.",
        epilog=f"At the prompt: {COMMANDS}. Anything else is a message to Claude.",
    )
    review_cli.add_plant_options(parser)
    parser.add_argument(
        "--planner",
        choices=PLANNER_NAMES,
        help=f"the planner that runs the plant (default: {RL_PLANNER}, the reinforcement-learning "
        "planner, or family_batch for a plant without a trained policy)",
    )
    parser.add_argument(
        "--autopilot",
        type=int,
        metavar="TICKS",
        help=f"run this many ticks before the prompt, from 1 to {MAX_AUTOPILOT_TICKS}",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="have Claude review a planner's schedule at every tick instead, each of which is "
        "billed; it has its own options: see --review --help",
    )
    return parser


def _planner_name(parser: ArgumentParser, args: Namespace, config: PlantConfig) -> str:
    """The planner to run, or a usage error if it is the RL planner and the plant has no policy
    that it can use."""
    name = args.planner or default_planner(config)
    if name == RL_PLANNER:
        try:
            check_policy(policy_path(config))
        except ValueError as error:
            parser.error(str(error).replace(TRAINING_COMMAND, training_command(args.config)))
    return name


def _planner_line(args: Namespace, name: str) -> str:
    """Which planner runs the plant and, when nobody named it, why it isn't the RL planner."""
    if name == RL_PLANNER:
        return f"Planner: {name}, a reinforcement-learning planner."
    if args.planner:
        return f"Planner: {name}."
    return f"Planner: {name}, since {NO_POLICY}. To train one:\n  {training_command(args.config)}"


def _prompt(operator: Operator) -> None:
    """Carry out each line typed, until 'exit'."""
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit"):
            return
        if text:  # an empty line isn't a message: the API refuses one, and the turn would fail
            carry_out(operator, text)


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    review = ArgumentParser(add_help=False)
    review.add_argument("--review", action="store_true")
    chosen, rest = review.parse_known_args(argv)
    if chosen.review:
        review_cli.main(rest)
        return

    parser = _parser()
    args = parser.parse_args(argv)
    if args.autopilot is not None and not 1 <= args.autopilot <= MAX_AUTOPILOT_TICKS:
        parser.error(f"--autopilot takes 1 to {MAX_AUTOPILOT_TICKS} ticks")
    config = review_cli.plant_config(parser, args.config)
    name = _planner_name(parser, args, config)
    logging.getLogger(conversation.__name__).addHandler(_NOT_ON_SCREEN)

    print("--- Digital Factory ---", flush=True)
    with _failure_ends_the_command("at the start"):
        operator = new_operator(config, name, args.seed)
    print(f"Plant: {config.name}, an emulated plant. Seed: {operator.loop.plant.seed}.")
    review_cli.print_cover(operator.loop.settings)
    print(_planner_line(args, name))
    print(f"Commands: {COMMANDS}.")
    print(f"Anything else you type is a message to Claude ({operator.model_name}). Messages are")
    print("billed to your Claude account; the plant, its planner and the commands are free.")
    try:
        if args.autopilot:
            start_autopilot(operator.loop, str(args.autopilot))
        _prompt(operator)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
