"""The command line of Claude's review, `python -m digital_factory --review`: supervised mode at a
prompt, and closed-loop control for a number of ticks.

A dispatch planner schedules every tick, and Claude reviews the schedule. A line
typed at the prompt is a message to Claude, and each message is one tick of the
plant, except the commands `status`, `autopilot N` and `exit`. The command line
in which the planner runs the plant by itself is `ui/cli.py`; it shares the
options for the plant and the lines for Claude's steps with this one.
"""

import argparse
import json
import signal
import uuid
from collections.abc import Collection, Sequence
from types import FrameType

from digital_factory.agent.autopilot import (
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
    handover,
    start_run,
)
from digital_factory.agent.control import FactoryAgent
from digital_factory.agent.conversation import AgentEvent, Turn
from digital_factory.plant.config import (
    CHANGE_KINDS,
    ConfigError,
    PlantConfig,
    dollars,
    load,
    plural,
)
from digital_factory.plant.interface import Plant
from digital_factory.plant.orders import OrderError, source
from digital_factory.plant.summary import is_at_risk, is_late
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.registry import DISPATCH_PLANNERS, REVIEWED_PLANNER
from digital_factory.ui.formatting import stock_cover
from digital_factory.ui.session import config_path, new_agent, no_tick_reason


def print_step(event: AgentEvent, changes: Collection[str] = CHANGE_KINDS) -> None:
    """Print a step of Claude's turn as it happens: each tool call, and the first line of the
    plant's answer to one of the `changes` or of a tool's failure. What Claude looked up isn't
    printed: an overview alone would fill the screen every tick."""
    if event.kind == "tool_call":
        print(f"  -> {event.tool_name}({json.dumps(event.tool_args)})", flush=True)
    elif event.kind == "tool_result" and (event.is_error or event.tool_name in changes):
        print(f"  <- {event.text.partition('\n')[0]}", flush=True)


def print_cover(settings: PlannerSettings) -> None:
    """Print the stock cover in force, if the plant has one."""
    if cover := stock_cover(settings):
        print(cover)


def tick_outcome(turn: Turn) -> str:
    """What an autopilot tick's turn came to: Claude's note, or that the planner's schedule stood
    and why the turn failed."""
    last = turn.events[-1]
    if last.kind != "fallback":
        return f"Manager: {last.text or '(no note)'}"
    return f"[Fallback] {last.text} The turn failed: {turn.events[-2].text}"


def plant_line(plant: Plant) -> str:
    """The plant in one line: its tick, cash and open orders."""
    snapshot = plant.snapshot()
    late = sum(is_late(order, snapshot.tick) for order in snapshot.orders)
    at_risk = sum(is_at_risk(order, snapshot.tick) for order in snapshot.orders)
    return (
        f"Tick {snapshot.tick}. Cash {dollars(round(snapshot.cash))}. "
        f"{plural(len(snapshot.orders), 'open order')}, {late} late, {at_risk} at risk."
    )


def run_autopilot(agent: FactoryAgent, loop: ClosedLoop, ticks: int) -> None:
    """Closed-loop control: let Claude review the schedule for up to `ticks` ticks, one turn a
    tick. `loop` is the session's: a later run carries on this one's notes.

    When a turn fails or is refused, the planner's schedule stands for that
    tick, and the run stops after three such ticks in a row
    (`agent/autopilot.py`). A failure of the planner or the plant ends the
    command (`_run_tick`).

    Ctrl+C stops the autopilot once the current tick is over: stopping in the
    middle of a turn would leave a tick half done, reviewed but not worked. A
    second Ctrl+C stops at once.

    A run longer than the plant's orders (an order history ends at its last
    tick) doesn't start.
    """
    plant = agent.tools.plant
    try:
        plant.check_run(ticks)
    except ValueError as error:
        print(f"[Autopilot] Not started: {error}")
        return
    stop_requested = False

    def request_stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\n[Autopilot] Stopping after this tick. Press Ctrl+C again to stop now.", flush=True)

    start_run(loop)
    previous_handler = signal.signal(signal.SIGINT, request_stop)
    print(f"[Autopilot] Running for {plural(ticks, 'tick')}.")
    print("[Autopilot] Press Ctrl+C to stop after the current tick.")
    try:
        for step in range(1, ticks + 1):
            print(f"\n[Autopilot {step}/{ticks}] {plant_line(plant)}", flush=True)
            _run_tick(agent, loop, step, ticks)
            reason = closed_loop_stop_reason(agent, loop)
            if reason:
                print(f"\n[Autopilot] Stopped after {step} of {ticks} ticks: {reason}.")
                break
            if stop_requested:
                print(f"\n[Autopilot] Stopped by you after {step} of {ticks} ticks.")
                break
        else:
            print(f"\n[Autopilot] Finished {plural(ticks, 'tick')}.")
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print(f"[Autopilot] {plant_line(plant)}")


def _run_tick(agent: FactoryAgent, loop: ClosedLoop, step: int, total: int) -> None:
    """One tick of the autopilot, printed: its steps as they happen, then what it came to.

    A failure of Claude's turn is one of its events. An exception is the
    planner's or the plant's, and no tick after it could be trusted: it ends
    the command, with an exit status of 1 and a message that says what failed.
    """
    try:
        for event in closed_loop_tick(agent, loop, step, total):
            print_step(event)
    except Exception as error:
        # Any kind of failure, but none goes on from here: the command ends with it.
        raise SystemExit(
            f"[Autopilot] Stopped in tick {step} of {total}: the planner or the plant failed "
            f"({type(error).__name__}: {error})."
        ) from error
    print(tick_outcome(loop.last_turn))


def parse_autopilot_command(text: str) -> int | None:
    """The tick count in 'autopilot N', or None if the text isn't that command."""
    parts = text.split()
    if (
        len(parts) == 2
        and parts[0].lower() == "autopilot"
        and parts[1].isdigit()
        and int(parts[1]) > 0
    ):
        return int(parts[1])
    return None


def _prompt(agent: FactoryAgent, loop: ClosedLoop, session_id: str) -> None:
    """Supervised mode: carry out each line typed, until 'exit'."""
    while True:
        text = input("\nUser: ").strip()
        ticks = parse_autopilot_command(text)
        if text.lower() in ("exit", "quit"):
            return
        if text.lower() == "status":
            print(agent.tools.status_text())
            print_cover(agent.tools.settings)
        elif ticks:
            run_autopilot(agent, loop, ticks)
        elif text:  # an empty line isn't a message: the API refuses one, and the turn would fail
            _send(agent, loop, session_id, text)


def _send(agent: FactoryAgent, loop: ClosedLoop, session_id: str, text: str) -> None:
    """Send a person's message to Claude and print the reply, if the plant has a tick left."""
    if reason := no_tick_reason(agent.tools.plant):
        print(f"Not sent, since each message is a tick of the plant. {reason}")
        return
    print(f"Manager: {agent.send_message(text, loop.user_id, session_id, handover(loop))}")


def add_plant_options(parser: argparse.ArgumentParser) -> None:
    """The options that say which plant to run."""
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=config_path(),
        help="the plant's config file (default: DIGITAL_FACTORY_CONFIG, or "
        "configs/small_cover18.toml)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="seed for the emulated plant: the same seed gives the same orders "
        "(default: a new random seed)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m digital_factory --review",
        description="Digital Factory: Claude reviews a planner's schedule of an emulated plant, "
        "every tick. Each message you send, and each tick of the autopilot, is a billed turn.",
    )
    add_plant_options(parser)
    parser.add_argument(
        "--planner",
        choices=DISPATCH_PLANNERS,
        default=REVIEWED_PLANNER,
        help=f"the planner whose schedule Claude reviews (default: {REVIEWED_PLANNER})",
    )
    parser.add_argument(
        "--autopilot",
        type=int,
        metavar="TICKS",
        help="run this many ticks on autopilot before the prompt",
    )
    return parser


def plant_config(parser: argparse.ArgumentParser, path: str) -> PlantConfig:
    """The config at `path`, or a usage error if it or its order history can't be used."""
    try:
        config = load(path)
        source(config, seed=0)  # an order history is read and checked here
    except (ConfigError, OrderError) as error:
        parser.error(str(error))
    return config


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.autopilot is not None and args.autopilot < 1:
        parser.error("--autopilot needs at least 1 tick")
    config = plant_config(parser, args.config)

    agent, loop = new_agent(config, args.planner, args.seed), ClosedLoop()
    print("--- Digital Factory ---")
    print(f"Plant: {config.name}, an emulated plant. Seed: {agent.tools.plant.seed}")
    print_cover(agent.tools.settings)
    print(f"Planner: {args.planner}. Its schedule is reviewed by {agent.model_name}.")
    print("Type a message to direct the review: each one is a tick of the plant.")
    print("Type 'status' to see the plant, 'autopilot N' to let the review run on its own")
    print("for N ticks, or 'exit' to quit.")
    try:
        if args.autopilot:
            run_autopilot(agent, loop, args.autopilot)
        _prompt(agent, loop, str(uuid.uuid4()))
    except (KeyboardInterrupt, EOFError):
        print()
