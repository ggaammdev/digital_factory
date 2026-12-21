"""python -m digital_factory.evaluation: runs of the benchmark planners, and the budget.

run --config configs/small.toml --who planners|<planner> --seeds 0-19 --ticks 50
    [--runs-dir runs]
budget [--runs-dir runs]
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.evaluation import budget
from digital_factory.evaluation.harness import (
    RUNS_DIR,
    MismatchedRun,
    Outcome,
    RunSpec,
    run_planner_run,
)
from digital_factory.plant.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    PlantConfig,
    load,
    plural,
)
from digital_factory.plant.orders import OrderError
from digital_factory.policies.planners import PLANNERS

DEFAULT_TICKS = 50
ROW = "{:<28} {:>4} {:>7} {:>12} {:>9} {:>7} {:>7}  {}"
SUMMARY = "{:<28} {:>4} {:>12} {:>12} {:>12} {:>9} {:>7} {:>7}"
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
        description="Run the benchmark planners on the emulated plant, and show the budget.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run planners over seeds and print a table")
    run.add_argument(
        "--who",
        required=True,
        choices=["planners", *PLANNERS],
        help="'planners' for every benchmark planner, or one planner's name",
    )
    run.add_argument(
        "--config",
        type=plant_config,
        default=str(DEFAULT_CONFIG_PATH),
        metavar="PATH",
        help="the plant's config file (default: configs/small.toml)",
    )
    run.add_argument("--seeds", type=parse_seeds, default=[0], help="for example 0-19 or 0,1,2")
    run.add_argument(
        "--ticks", type=int, default=DEFAULT_TICKS, help=f"ticks per run (default: {DEFAULT_TICKS})"
    )
    _add_runs_dir(run)
    show = commands.add_parser("budget", help="print what paid runs have spent and the estimates")
    _add_runs_dir(show)
    return parser


def _add_runs_dir(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--runs-dir",
        type=Path,
        default=RUNS_DIR,
        metavar="FOLDER",
        help=f"the folder of run folders and the spend ledger (default: {RUNS_DIR})",
    )


def _value(number: float | None, fmt: str) -> str:
    return "-" if number is None else format(number, fmt)


def _row(outcome: Outcome) -> str:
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
        note,
    )
    return row.rstrip()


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


def run(args: argparse.Namespace) -> int:
    """The `run` command: each planner on each seed, a row per run, then a summary per planner."""
    planners = list(PLANNERS) if args.who == "planners" else [args.who]
    print(ROW.format("who", "seed", "ticks", "profit", *HEADS, "").rstrip())
    outcomes: list[Outcome] = []
    status = 0
    try:
        for name in planners:
            for seed in args.seeds:
                spec = RunSpec(args.config, seed, args.ticks)
                outcomes.append(run_planner_run(spec, PLANNERS[name], args.runs_dir))
                print(_row(outcomes[-1]), flush=True)
    except MismatchedRun as error:
        print(f"Stopped: {error}", file=sys.stderr)
        status = 1
    if outcomes:
        _summary(outcomes)
    return status


def show_budget(args: argparse.Namespace) -> int:
    """The `budget` command: what paid runs have spent, by stage, and the estimates."""
    entries = budget.read_ledger(args.runs_dir / budget.LEDGER_PATH.name)
    spent = budget.spent(entries)
    print(
        f"${spent:.2f} of ${budget.CEILING:.2f} spent, over {plural(len(entries), 'paid run')}; "
        f"${budget.CEILING - spent:.2f} left."
    )
    for stage, (total, runs) in budget.spent_by_stage(entries).items():
        print(f"  Stage {stage}: ${total:.2f}, over {plural(runs, 'paid run')}")
    ticks = budget.FIRST_ESTIMATE_TICKS
    print(f"Estimate of a {ticks}-tick run:")
    for model in budget.PRICES:
        how = (
            "first estimate: no complete stage-2 run measured yet"
            if budget.measured_cost_per_tick(model, entries) is None
            else f"largest measured cost per tick of a stage-2 run × {budget.ESTIMATE_MARGIN}"
        )
        print(f"  {model}: ${budget.estimate(model, ticks, entries):.2f} ({how})")
    return 0


def _check_run_args(args: argparse.Namespace) -> None:
    """Stop with a usage error, before any run, if the runs can't be done as asked."""
    if args.ticks < 1:
        _parser().error("--ticks needs at least 1 tick")
    try:
        RunSpec(args.config, args.seeds[0], args.ticks).check()
    except OrderError as error:
        _parser().error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "run":
        _check_run_args(args)
    # The plant's progress messages would bury the table.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    commands = {"run": run, "budget": show_budget}
    sys.exit(commands[args.command](args))


if __name__ == "__main__":
    main()
