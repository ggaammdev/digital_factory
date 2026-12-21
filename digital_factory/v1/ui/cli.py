import argparse
import json
import signal
import uuid
from types import FrameType

from digital_factory.v1.agent.autopilot import (
    DEFAULT_FALLBACK,
    FALLBACK_CHOICES,
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
    fallback_rule,
)
from digital_factory.v1.agent.control import AgentEvent, FactoryAgent, load_system_instruction
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, ConfigError, load
from digital_factory.v1.plant.demand import DemandError, demand_source
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.policies.base import Policy
from digital_factory.v1.policies.rules import POLICIES

# The plant's history and the decision log, in the working directory.
DB_PATH = "factory.db"

AUTOPILOT_HELP = "Type 'autopilot N' to let the agent run the factory on its own for N ticks."


def print_event(event: AgentEvent) -> None:
    """Print one step of an autopilot turn as it happens."""
    if event.kind == "text":
        print(event.text, end="", flush=True)
    elif event.kind == "tool_call":
        print(f"\n  -> {event.tool_name}({json.dumps(event.tool_args)})", flush=True)
    elif event.kind == "tool_result":
        print(f"  <- {event.text}", flush=True)
    elif event.kind in ("refusal", "error"):
        print(f"\n{event.text}", flush=True)
    elif event.kind == "fallback":
        print(
            f"[Fallback] The turn failed, so the fallback rule ran this tick: {event.text}",
            flush=True,
        )


def run_autopilot(
    agent: FactoryAgent,
    ticks: int,
    user_id: str,
    session_id: str,
    fallback: Policy | None = POLICIES[DEFAULT_FALLBACK],
) -> None:
    """Closed-loop control: let Claude run the factory for up to `ticks` ticks,
    one turn per tick.

    When a turn fails or is refused, the benchmark rule `fallback` runs that
    tick (`agent/autopilot.py`), and the run stops after three such ticks in
    a row. With no fallback rule a failed turn stops the run.

    Ctrl+C stops the autopilot once the current tick is over: stopping in the
    middle of a turn could leave a tool call without its result in the
    session, which the API would reject on every later request. A second
    Ctrl+C stops at once.

    A run longer than the plant's demand (a demand file ends at its last
    row) doesn't start.
    """
    try:
        agent.tools.plant.check_run(ticks)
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

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    loop = ClosedLoop(session_id=session_id, user_id=user_id)
    print(f"[Autopilot] Running for {ticks} ticks, {_fallback_words(fallback)}.")
    print("[Autopilot] Press Ctrl+C to stop after the current tick.")
    try:
        for step in range(1, ticks + 1):
            print(f"\n[Autopilot {step}/{ticks}] {agent.tools.plant.status_text()}")
            events = []
            print("Manager: ", end="", flush=True)
            for event in closed_loop_tick(agent, step, ticks, fallback, loop):
                events.append(event)
                print_event(event)
            print()

            reason = closed_loop_stop_reason(agent, loop, events)
            if reason:
                print(f"[Autopilot] Stopped after {step} of {ticks} ticks: {reason}.")
                break
            if stop_requested:
                print(f"[Autopilot] Stopped by you after {step} of {ticks} ticks.")
                break
        else:
            print(f"[Autopilot] Finished {ticks} ticks.")
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print(f"[Autopilot] {agent.tools.plant.status_text()}")


def _fallback_words(fallback: Policy | None) -> str:
    if fallback is None:
        return "with no fallback rule: a failed turn stops it"
    return f"with {fallback.name} as the fallback rule for a failed turn"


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


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m digital_factory", description="Digital Factory"
    )
    parser.add_argument(
        "--autopilot",
        type=int,
        metavar="TICKS",
        help="let the agent run the factory on its own for this many ticks before the prompt",
    )
    parser.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="seed for the emulated plant: the same seed gives the same demand and prices "
        "(default: a new random seed)",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=DEFAULT_CONFIG_PATH,
        help="the plant's config file (default: configs/simple.toml)",
    )
    parser.add_argument(
        "--fallback",
        choices=FALLBACK_CHOICES,
        default=DEFAULT_FALLBACK,
        help="the benchmark rule that runs a tick of the autopilot whose turn failed, or none "
        f"to stop the autopilot then (default: {DEFAULT_FALLBACK})",
    )
    args = parser.parse_args()
    if args.autopilot is not None and args.autopilot < 1:
        parser.error("--autopilot needs at least 1 tick")
    try:
        config = load(args.config)
        demand_source(config, seed=0)  # a demand file is read and checked here
    except (ConfigError, DemandError) as error:
        parser.error(str(error))

    print("Initializing Digital Factory...")

    # 1. Initialize the emulated plant, which logs its history to factory.db
    plant = EmulatedPlant(config=config, seed=args.seed, history=History(DB_PATH))

    # 2. Initialize Tools
    tools = PlantTools(plant)

    # 3. Load System Instruction
    system_instruction = load_system_instruction(plant)

    # 4. Initialize Agent, which records its decisions in factory.db too
    agent = FactoryAgent(tools, system_instruction, decisions=DecisionLog(DB_PATH))

    # Generate Session ID
    session_id = str(uuid.uuid4())
    user_id = "user_default"
    fallback = fallback_rule(args.fallback)

    print("\n--- Digital Factory Ready ---")
    print(f"Session ID: {session_id}")
    print(f"Seed: {plant.seed}")
    print("Type 'exit' to quit.")
    print("Type 'status' to see the raw state engine status.")
    print(AUTOPILOT_HELP)

    try:
        if args.autopilot:
            run_autopilot(agent, args.autopilot, user_id, session_id, fallback)
    except KeyboardInterrupt:
        return

    # 5. Interaction Loop
    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit"]:
                break

            if user_input.lower() == "status":
                print(f"DEBUG STATE: {plant.status_text()}")
                continue

            ticks = parse_autopilot_command(user_input)
            if ticks:
                run_autopilot(agent, ticks, user_id, session_id, fallback)
                continue

            # Delegate to Agent
            response = agent.send_message(user_input, user_id=user_id, session_id=session_id)
            print(f"Manager: {response}")

        except (KeyboardInterrupt, EOFError):
            break


if __name__ == "__main__":
    main()
