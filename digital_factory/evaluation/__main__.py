"""python -m digital_factory.evaluation: runs of the planners and of Claude's review, the check
of the chat, the runs' tick records, the report on them, and the budget.

run --config configs/small.toml --who planners|<planner> --seeds 0-19 --ticks 50
    [--cover N] [--runs-dir runs]
run --who agent [--planner P] [--model M] --paid [--config ...] [--seeds ...] [--ticks ...]
shadow [--planner P] [--model M] --paid [--config ...] [--seeds ...] [--ticks ...]
chat [--config configs/small.toml] [--model M] --paid|--recheck [--runs-dir runs]
records --run runs/<folder> [--out FILE]
report [--runs runs] [--out docs/evaluation.md]
budget [--settle] [--runs-dir runs]

The three with --paid call the Claude API, which is billed. Without --paid they
exit with 2 and do nothing. `chat --recheck` judges a stored conversation again
and calls nothing.
"""

import argparse
import logging
import signal
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.agent.claude import DEFAULT_MODEL
from digital_factory.evaluation import budget, harness
from digital_factory.evaluation.chat_check import ChatCheck, recheck, run_chat
from digital_factory.evaluation.chat_script import MESSAGES, Unplayable
from digital_factory.evaluation.harness import (
    DB_FILE,
    DEFAULT_TICKS,
    PAID_REFUSAL,
    RUNS_DIR,
    MismatchedRun,
    Outcome,
    RunSpec,
    Unanswered,
    run_agent,
    run_agent_in_shadow,
    run_planner_run,
)
from digital_factory.evaluation.records import json_lines, tick_records
from digital_factory.evaluation.report import REPORT_PATH, write_report
from digital_factory.evaluation.report_runs import NoRuns
from digital_factory.plant.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    PlantConfig,
    load,
    names,
    plural,
    with_cover,
)
from digital_factory.policies.policy_files import TRAINING_COMMAND
from digital_factory.policies.registry import (
    DISPATCH_PLANNERS,
    PLANNER_NAMES,
    REVIEWED_PLANNER,
    RL_PLANNER,
    make_planner,
    runnable_planners,
)

ALL_PLANNERS = "planners"  # `run --who planners`: every planner that can run the plant, alone
AGENT = "agent"  # `run --who agent`: Claude's review, in closed-loop control
ROW = "{:<40} {:>4} {:>7} {:>12} {:>9} {:>7} {:>7}"
REVIEW_COLUMNS = " {:>7} {:>7} {:>6} {:>8}"  # what a row of a run on Claude adds
REVIEW_HEADS = ("changes", "refused", "failed", "cost")
SUMMARY = "{:<40} {:>4} {:>12} {:>12} {:>12} {:>9} {:>7} {:>7}"
# The percentages a row shows and a summary averages over a planner's runs, with their heads.
PERCENTAGES = (
    ("on_time_delivery_pct", "on-time %"),
    ("fill_rate_pct", "fill %"),
    ("utilization_pct", "util %"),
)
HEADS = tuple(head for _, head in PERCENTAGES)


def parse_seeds(text: str) -> list[int]:
    """The seeds in '0-19', '0,1,2', '5' or a mix such as '0-2,7'."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    if not seeds:
        raise ValueError(text)
    return seeds


def plant_config(path: str) -> PlantConfig:
    """The plant config in the file at `path`, for argparse."""
    try:
        return load(path)
    except ConfigError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m digital_factory.evaluation",
        description="Run the planners and Claude's review on the emulated plant, check the chat "
        "with Claude, export a run's tick records, write the evaluation report, and show the "
        "budget.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run deciders over seeds and print a table")
    run.add_argument(
        "--who",
        required=True,
        choices=[ALL_PLANNERS, AGENT, *PLANNER_NAMES],
        help=f"'{ALL_PLANNERS}' for every planner ('{RL_PLANNER}' only if the plant has a policy), "
        f"one planner's name, or '{AGENT}' for Claude's review in closed-loop control (billed)",
    )
    _add_run_arguments(run)
    run.add_argument(
        "--cover",
        type=int,
        metavar="N",
        help="run the planners with a stock cover of N ticks for every family made to stock, under "
        f"the config name <name>_cover<N> (default: the config's own covers); not for '{AGENT}'",
    )
    shadow = commands.add_parser(
        "shadow", help="run Claude's review in shadow mode, beside a planner (billed)"
    )
    _add_run_arguments(shadow)
    chat = commands.add_parser(
        "chat",
        help="check that Claude carries out what a person asks in the chat (billed)",
        description=f"A fixed conversation of {len(MESSAGES)} messages with Claude as the operator "
        "of a plant, each checked in code for what changed.",
    )
    _add_config(chat)
    _add_model(chat)
    either = chat.add_mutually_exclusive_group()
    _add_paid(either)
    either.add_argument(
        "--recheck",
        action="store_true",
        help="judge the stored conversation again with the checks as they are now, for free",
    )
    _add_runs_dir(chat)
    records = commands.add_parser("records", help="export a run's tick records as JSON lines")
    records.add_argument(
        "--run", type=Path, required=True, metavar="FOLDER", help="the run's folder"
    )
    records.add_argument(
        "--out", type=Path, metavar="FILE", help="the file to write (default: standard output)"
    )
    report = commands.add_parser("report", help="write the evaluation report from the stored runs")
    report.add_argument(
        "--runs",
        type=Path,
        default=RUNS_DIR,
        metavar="FOLDER",
        help="the folder of run folders (default: this repository's runs folder)",
    )
    report.add_argument(
        "--out",
        type=Path,
        default=REPORT_PATH,
        metavar="FILE",
        help="the file to write (default: this repository's docs/evaluation.md)",
    )
    show = commands.add_parser("budget", help="print what paid runs have spent and the estimates")
    show.add_argument(
        "--settle",
        action="store_true",
        help="first enter a paid run that was killed in the ledger; not while one is going on",
    )
    _add_runs_dir(show)
    return parser


def _add_run_arguments(command: argparse.ArgumentParser) -> None:
    """The arguments `run` and `shadow` share."""
    _add_config(command)
    command.add_argument("--seeds", type=parse_seeds, default=[0], help="for example 0-19 or 0,1,2")
    command.add_argument(
        "--ticks", type=int, default=DEFAULT_TICKS, help=f"ticks per run (default: {DEFAULT_TICKS})"
    )
    command.add_argument(
        "--planner",
        choices=DISPATCH_PLANNERS,
        default=REVIEWED_PLANNER,
        help=f"the planner whose schedule Claude reviews (default: {REVIEWED_PLANNER})",
    )
    _add_model(command)
    _add_paid(command)
    _add_runs_dir(command)


def _add_config(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--config",
        type=plant_config,
        default=str(DEFAULT_CONFIG_PATH),
        metavar="PATH",
        help="the plant's config file (default: configs/small.toml)",
    )


def _add_model(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"the Claude model (default: {DEFAULT_MODEL})"
    )


def _add_paid(command: argparse._ActionsContainer) -> None:
    command.add_argument(
        "--paid",
        action="store_true",
        help=f"allow runs on Claude, which are billed, up to the ${budget.CEILING:.2f} ceiling",
    )


def _add_runs_dir(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--runs-dir",
        type=Path,
        default=RUNS_DIR,
        metavar="FOLDER",
        help="the folder of run folders (default: this repository's runs folder). What runs on "
        "Claude cost is always entered in this repository's ledger",
    )


def _value(number: float | None, fmt: str) -> str:
    return "-" if number is None else format(number, fmt)


def header(reviews: bool) -> str:
    """The table's heads; with those of a run on Claude if `reviews`."""
    row = ROW.format("who", "seed", "ticks", "profit", *HEADS)
    return row + REVIEW_COLUMNS.format(*REVIEW_HEADS) if reviews else row


def table_row(outcome: Outcome) -> str:
    """A run's row. For a run on Claude it adds its changes that were accepted (in shadow mode,
    not applied) and refused, over the turns it completed, its failed turns and its cost."""
    result, metrics = outcome.result, outcome.result["metrics"]
    note = "done before: skipped" if outcome.skipped else ""
    if result["stop_reason"]:
        note = f"{note} stopped: {result['stop_reason']}".strip()
    row = ROW.format(
        result["who"],
        result["seed"],
        f"{result['ticks_completed']}/{result['ticks']}",
        _value(metrics["profit"], ",.2f"),
        *(_value(metrics[key], ".1f") for key, _ in PERCENTAGES),
    )
    if result["model"] is not None:
        row += REVIEW_COLUMNS.format(
            sum(result["comparison"]["changes"].values()),
            result["comparison"]["refused"],
            result["failed_turns"],
            f"${result['cost']:.2f}",
        )
    return f"{row}  {note}".rstrip()


def _mean(results: Sequence[dict[str, Any]], key: str) -> float | None:
    """The mean of a measure over runs; None if a run has none."""
    values = [result["metrics"][key] for result in results]
    return None if None in values else mean(values)


def _summary(outcomes: Sequence[Outcome]) -> None:
    by_who: dict[str, list[dict[str, Any]]] = {}
    for outcome in outcomes:
        by_who.setdefault(outcome.result["who"], []).append(outcome.result)
    print()
    print(SUMMARY.format("who", "runs", "mean profit", "lowest", "highest", *HEADS))
    for who, results in by_who.items():
        profits = [result["metrics"]["profit"] for result in results]
        print(
            SUMMARY.format(
                who,
                len(results),
                f"{mean(profits):,.2f}",
                f"{min(profits):,.2f}",
                f"{max(profits):,.2f}",
                *(_value(_mean(results, key), ".1f") for key, _ in PERCENTAGES),
            )
        )


def _reviews(args: argparse.Namespace) -> bool:
    return args.command == "shadow" or (args.command == "run" and args.who == AGENT)


def _calls_claude(args: argparse.Namespace) -> bool:
    return _reviews(args) or (args.command == "chat" and not args.recheck)


def _deciders(args: argparse.Namespace) -> list[Callable[[RunSpec], Outcome]]:
    """What runs each spec, one function per decider asked for."""
    if _reviews(args):
        review = run_agent_in_shadow if args.command == "shadow" else run_agent
        planner = make_planner(args.planner, args.config)
        return [
            partial(
                review, model=args.model, planner=planner, runs_dir=args.runs_dir, paid=args.paid
            )
        ]
    wanted = runnable_planners(args.config) if args.who == ALL_PLANNERS else [args.who]
    planners = [make_planner(name, args.config) for name in wanted]
    return [
        partial(run_planner_run, planner=planner, runs_dir=args.runs_dir) for planner in planners
    ]


def _leaves_out_rl(args: argparse.Namespace) -> bool:
    """Whether every planner is asked for, on a plant that the RL planner can't run."""
    everyone = args.command == "run" and args.who == ALL_PLANNERS
    return everyone and RL_PLANNER not in runnable_planners(args.config)


def run(args: argparse.Namespace) -> int:
    """The `run` and `shadow` commands: each decider on each seed, a row per run, then a summary
    per decider.

    A run on Claude that ends incomplete is the last one started: whatever
    stopped it could stop the next one too, at a cost.
    """
    if _leaves_out_rl(args):
        print(
            f"{RL_PLANNER} is left out: the plant {args.config.name!r} has no policy for it. Train "
            f"one with `{TRAINING_COMMAND}`."
        )
    print(header(_reviews(args)), flush=True)
    specs = [RunSpec(args.config, seed, args.ticks) for seed in args.seeds]
    outcomes: list[Outcome] = []
    status = 0
    try:
        for decide, spec in product(_deciders(args), specs):
            outcomes.append(decide(spec))
            print(table_row(outcomes[-1]), flush=True)
            if _broke_off(outcomes[-1]):
                print("Stopped: this run on Claude is incomplete.", file=sys.stderr)
                status = 1
                break
    except (MismatchedRun, Unanswered, budget.Refused) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        status = 1
    if outcomes:
        _summary(outcomes)
    return status


def _broke_off(outcome: Outcome) -> bool:
    """Whether a run on Claude just ended incomplete."""
    result = outcome.result
    return result["model"] is not None and not outcome.skipped and not result["complete"]


# --- The check of the chat ---


def message_row(record: Mapping[str, Any]) -> str:
    """A message's row: whether it passed, its time and cost, what the person wrote and, on lines
    of their own, what was wrong."""
    row = "{:>2} {:<6} {:>6.1f} s {:>8}  {}".format(
        record["number"],
        "passed" if record["passed"] else "FAILED",
        record["seconds"],
        f"${record['cost']:.4f}",
        record["prompt"],
    )
    return "\n".join([row, *(f"{'':10}- {why}" for why in record["why"])])


def _chat_summary(result: Mapping[str, Any]) -> str:
    records = result["messages"]
    failed = [str(record["number"]) for record in records if not record["passed"]]
    which = f"; failed: {names(failed)}" if failed else ""
    stopped = f" Stopped: {result['stop_reason']}." if result["stop_reason"] else ""
    return (
        f"{result['model']} on the plant {result['config']}, run by {result['planner']}: "
        f"{result['passed']} of {len(MESSAGES)} messages passed{which}. "
        f"{result['seconds']:.0f} s, ${result['cost']:.2f}.{stopped}"
    )


def chat(args: argparse.Namespace) -> int:
    """The `chat` command: the conversation, a row per message as it ends, then a summary. The
    exit status says whether the run is complete, not whether every message passed."""
    check = ChatCheck(args.config, args.model, args.paid)
    if args.recheck:
        return _recheck(check, args.runs_dir)
    try:
        outcome = run_chat(
            check, args.runs_dir, lambda record: print(message_row(record), flush=True)
        )
    except (MismatchedRun, Unanswered, Unplayable, budget.Refused) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    if outcome.skipped:
        _print_stored(outcome.result)
        print("Done before: skipped.")
    print(_chat_summary(outcome.result))
    return 0 if outcome.result["complete"] else 1


def _print_stored(result: Mapping[str, Any]) -> None:
    for record in result["messages"]:
        print(message_row(record))


def _recheck(check: ChatCheck, runs_dir: Path) -> int:
    try:
        result, changed = recheck(check, runs_dir)
    except FileNotFoundError as error:
        print(f"No check of the chat is stored: {error}", file=sys.stderr)
        return 1
    _print_stored(result)
    print(_chat_summary(result))
    which = f"changed for {names(map(str, changed))}" if changed else "none changed"
    print(f"Judged again from the stored conversation: only the verdicts were rewritten, {which}.")
    return 0


# --- Records, report and budget ---


def export_records(args: argparse.Namespace) -> int:
    """The `records` command: a run's tick records, one JSON line per tick."""
    try:
        records = tick_records(str(args.run / DB_FILE))
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.out is None:
        sys.stdout.write(json_lines(records))
    else:
        args.out.write_text(json_lines(records))
        print(f"Wrote {plural(len(records), 'tick record')} to {args.out}.")
    return 0


def export_report(args: argparse.Namespace) -> int:
    """The `report` command: the evaluation report, from the stored runs."""
    try:
        runs = write_report(args.runs, args.out)
    except NoRuns as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Wrote the report on {plural(runs, 'run')} to {args.out}.")
    return 0


def _show_open_run(ledger: Path, settle: bool) -> None:
    """Say what a paid run that isn't in the ledger had spent, after entering it if asked to."""
    if settle and (entry := budget.settle(ledger)) is not None:
        print(f"Entered in the ledger: {entry['run']}, ${entry['cost']:.2f}.")
    elif (entry := budget.read_open_run(ledger)) is not None:
        print(
            f"Not counted below: {entry['run']}, ${entry['cost']:.2f} so far. It is going on, or "
            "was killed; if it was killed, enter it in the ledger with --settle."
        )


def show_budget(args: argparse.Namespace) -> int:
    """The `budget` command: what paid runs have spent, by stage, and the estimates."""
    ledger = args.runs_dir / budget.LEDGER_PATH.name
    _show_open_run(ledger, args.settle)
    entries = budget.read_ledger(ledger)
    spent = budget.spent(entries)
    print(
        f"${spent:.2f} of ${budget.CEILING:.2f} spent, over {plural(len(entries), 'paid run')}; "
        f"${budget.CEILING - spent:.2f} left."
    )
    for stage, (total, runs) in budget.spent_by_stage(entries).items():
        print(f"  Stage {stage}: ${total:.2f}, over {plural(runs, 'paid run')}")
    for kind, what in ((budget.REVIEW, "a review"), (budget.CHAT, "a check of the chat")):
        print(f"Estimate of {what}, {plural(kind.turns, kind.turn)}:")
        for model in budget.PRICES:
            how = (
                "first estimate: none measured yet"
                if budget.measured_cost_per_turn(model, entries, kind) is None
                else f"largest measured cost per {kind.turn} × {budget.ESTIMATE_MARGIN}"
            )
            print(f"  {model}: ${budget.estimate(model, kind.turns, entries, kind):.2f} ({how})")
    return 0


def _set_cover(args: argparse.Namespace) -> None:
    """Put the plant at the stock cover of `run --cover`, or stop with a usage error, before
    anything else, if it can't be."""
    if args.who == AGENT:
        _parser().error(f"--cover is for runs of the planners alone, not for --who {AGENT}")
    try:
        args.config = with_cover(args.config, args.cover)
    except ConfigError as error:
        _parser().error(f"--cover: {error}")


def _check_run_args(args: argparse.Namespace) -> None:
    """Stop with a usage error, before any run, if the runs can't be done as asked."""
    if args.ticks < 1:
        _parser().error("--ticks needs at least 1 tick")
    try:
        RunSpec(args.config, args.seeds[0], args.ticks).check()
        _deciders(args)  # the RL planner needs a policy for the plant
    except ValueError as error:
        _parser().error(str(error))


def _check_chat_args(args: argparse.Namespace) -> None:
    """Stop with a usage error, before anything is asked, if the plant can't be run."""
    try:
        ChatCheck(args.config, args.model).runs_on()
    except ValueError as error:
        _parser().error(str(error))


def _prepare_paid_runs() -> None:
    """Show each tick's progress, and have a request to terminate or a closed terminal end the
    command as Ctrl+C does, so that the run it breaks off still enters its cost in the ledger."""
    logging.getLogger(harness.__name__).setLevel(logging.INFO)
    for name in ("SIGTERM", "SIGHUP"):  # Windows has no SIGHUP
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) == signal.SIG_DFL:
            signal.signal(number, signal.default_int_handler)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "run" and args.cover is not None:
        _set_cover(args)
    if _calls_claude(args) and not args.paid:
        print(f"Refused: {PAID_REFUSAL}", file=sys.stderr)
        sys.exit(2)
    if args.command in ("run", "shadow"):
        _check_run_args(args)
    if args.command == "chat" and args.paid:
        _check_chat_args(args)
    # The plant's progress messages would bury the table.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if _calls_claude(args):
        _prepare_paid_runs()
    commands = {
        "run": run,
        "shadow": run,
        "chat": chat,
        "records": export_records,
        "report": export_report,
        "budget": show_budget,
    }
    try:
        sys.exit(commands[args.command](args))
    except KeyboardInterrupt:
        print(
            "Interrupted. What a run on Claude had cost is in the ledger, except for a request "
            "that a second Ctrl+C broke off, which the API may bill.",
            file=sys.stderr,
        )
        sys.exit(130)


if __name__ == "__main__":
    main()
