import argparse
import json
import os
import signal
import uuid

from state_engine import FactoryState
from tools import AFMTools
from agent import FactoryAgent, autopilot_message_id, autopilot_prompt

AUTOPILOT_HELP = "Type 'autopilot N' to let the agent run the factory on its own for N ticks."


def load_system_instruction(path: str) -> str:
    try:
        with open(path, 'r') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Error: System instruction file not found at {path}")
        return "You are a helpful factory manager."


def run_autopilot(agent: FactoryAgent, ticks: int, user_id: str, session_id: str) -> None:
    """Closed-loop control: let Claude run the factory for up to `ticks` ticks,
    one turn per tick.

    Ctrl+C stops the autopilot once the current tick is over: stopping in the
    middle of a turn could leave a tool call without its result in the
    session, which the API would reject on every later request. A second
    Ctrl+C stops at once.
    """
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\n[Autopilot] Stopping after this tick. Press Ctrl+C again to stop now.", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    print(f"[Autopilot] Running for {ticks} ticks. Press Ctrl+C to stop after the current tick.")
    try:
        for step in range(1, ticks + 1):
            print(f"\n[Autopilot {step}/{ticks}] {agent.tools.state.get_status()}")
            events = []
            print("AFM: ", end="", flush=True)
            for event in agent.stream_message(
                autopilot_prompt(step, ticks),
                user_id=user_id,
                session_id=session_id,
                message_id=autopilot_message_id(),
            ):
                events.append(event)
                if event.kind == "text":
                    print(event.text, end="", flush=True)
                elif event.kind == "tool_call":
                    print(f"\n  -> {event.tool_name}({json.dumps(event.tool_args)})", flush=True)
                elif event.kind == "tool_result":
                    print(f"  <- {event.text}", flush=True)
                elif event.kind in ("refusal", "error"):
                    print(f"\n{event.text}", flush=True)
            print()

            reason = agent.autopilot_stop_reason(events)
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
    print(f"[Autopilot] {agent.tools.state.get_status()}")


def parse_autopilot_command(text: str):
    """The tick count in 'autopilot N', or None if the text isn't that command."""
    parts = text.split()
    if len(parts) == 2 and parts[0].lower() == "autopilot" and parts[1].isdigit() and int(parts[1]) > 0:
        return int(parts[1])
    return None


def main():
    parser = argparse.ArgumentParser(description="Autonomous Factory Manager")
    parser.add_argument(
        "--autopilot",
        type=int,
        metavar="TICKS",
        help="let the agent run the factory on its own for this many ticks before the prompt",
    )
    args = parser.parse_args()
    if args.autopilot is not None and args.autopilot < 1:
        parser.error("--autopilot needs at least 1 tick")

    print("Initializing Autonomous Factory Manager (AFM) v2.0...")

    # 1. Initialize the emulated plant (state engine)
    state = FactoryState()

    # 2. Initialize Tools
    tools = AFMTools(state)

    # 3. Load System Instruction
    instruction_path = os.path.join(os.path.dirname(__file__), 'system_instruction.txt')
    system_instruction = load_system_instruction(instruction_path)

    # 4. Initialize Agent
    agent = FactoryAgent(tools, system_instruction)

    # Generate Session ID
    session_id = str(uuid.uuid4())
    user_id = "user_default"

    print("\n--- AFM System Ready ---")
    print(f"Session ID: {session_id}")
    print("Type 'exit' to quit.")
    print("Type 'status' to see the raw state engine status.")
    print(AUTOPILOT_HELP)

    try:
        if args.autopilot:
            run_autopilot(agent, args.autopilot, user_id, session_id)
    except KeyboardInterrupt:
        return

    # 5. Interaction Loop
    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ['exit', 'quit']:
                break

            if user_input.lower() == 'status':
                print(f"DEBUG STATE: {state.get_status()}")
                continue

            ticks = parse_autopilot_command(user_input)
            if ticks:
                run_autopilot(agent, ticks, user_id, session_id)
                continue

            # Delegate to Agent
            response = agent.send_message(user_input, user_id=user_id, session_id=session_id)
            print(f"AFM: {response}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
