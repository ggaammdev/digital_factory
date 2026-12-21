"""python -m digital_factory.v1.evaluation: runs of the agent and the benchmark rules, the report
on them, and the budget.

run --config configs/simple.toml --who rules|agent|<rule> --seeds 0-19 --ticks 72
    [--model M] [--paid]
shadow --config configs/complex.toml --driver match_forecast --seeds 0-2 --ticks 72
    [--model M] --paid
report [--runs runs] [--out docs/evaluation.md]
budget
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from digital_factory.v1.agent.control import DEFAULT_MODEL
from digital_factory.v1.evaluation import budget
from digital_factory.v1.evaluation.harness import (
    PAID_REFUSAL,
    RUNS_DIR,
    Outcome,
    RunSpec,
    run_agent,
    run_agent_in_shadow,
    run_rule,
)
from digital_factory.v1.evaluation.report import REPORT_PATH, NoRuns, write_report
from digital_factory.v1.plant.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    PlantConfig,
    load,
    plural,
)
from digital_factory.v1.plant.demand import DemandError
from digital_factory.v1.policies.rules import POLICIES

ROW = "{:<28} {:>4} {:>7} {:>11} {:>7} {:>7} {:>6} {:>8}  {}"
SUMMARY = "{:<28} {:>4} {:>12} {:>11} {:>11} {:>7} {:>7} {:>8}"
SHADOW_ROW = "{:<48} {:>4} {:>7} {:>11} {:>7} {:>7} {:>7} {:>8}  {}"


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
        prog="python -m digital_factory.v1.evaluation",
        description="Run the agent and the benchmark rules on the emulated plant, and compare.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run deciders over seeds and print a table")
    run.add_argument(
        "--who",
        required=True,
        choices=["rules", "agent", *POLICIES],
        help="'rules' for every benchmark rule, 'agent' for Claude, or one rule's name",
    )
    _add_run_arguments(run)
    shadow = commands.add_parser(
        "shadow",
        help="run the agent in shadow mode while a rule runs the plant; compare their decisions",
    )
    shadow.add_argument(
        "--driver",
        choices=list(POLICIES),
        default="match_forecast",
        help="the benchmark rule that runs the plant (default: match_forecast)",
    )
    _add_run_arguments(shadow)
    report = commands.add_parser(
        "report", help="write the evaluation report from the stored runs alone"
    )
    report.add_argument(
        "--runs",
        type=Path,
        default=RUNS_DIR,
        metavar="FOLDER",
        help=f"the folder of runs to report (default: {RUNS_DIR})",
    )
    report.add_argument(
        "--out",
        type=Path,
        default=REPORT_PATH,
        metavar="PATH",
        help=f"the report file to write (default: {REPORT_PATH})",
    )
    commands.add_parser("budget", help="print what paid runs have spent and what remains")
    return parser


def _add_run_arguments(command: argparse.ArgumentParser) -> None:
    """The arguments `run` and `shadow` share: the plant, seeds, ticks, model and --paid."""
    command.add_argument(
        "--config",
        type=plant_config,
        default=str(DEFAULT_CONFIG_PATH),
        metavar="PATH",
        help="the plant's config file (default: configs/simple.toml)",
    )
    command.add_argument("--seeds", type=parse_seeds, default=[0], help="for example 0-19 or 0,1,2")
    command.add_argument("--ticks", type=int, default=72, help="ticks per run")
    command.add_argument("--model", default=DEFAULT_MODEL, help="the Claude model of an agent run")
    command.add_argument(
        "--paid",
        action="store_true",
        help=f"allow agent runs, which are billed, under the ${budget.CEILING:.2f} budget guard",
    )


def _run_one(args: argparse.Namespace, decider: str, seed: int) -> Outcome:
    spec = RunSpec(args.config, seed, args.ticks)
    if decider != "agent":
        return run_rule(spec, decider)
    print(f"Running the agent on {args.model}, seed {seed}, {args.ticks} ticks...", file=sys.stderr)
    return run_agent(spec, args.model, paid=args.paid)


def _value(number: float | None, fmt: str) -> str:
    return "-" if number is None else format(number, fmt)


def _row(outcome: Outcome) -> str:
    result, metrics = outcome.result, outcome.result["metrics"]
    note = "done before: skipped" if outcome.skipped else ""
    if result.get("fallback_ticks"):  # results stored before the fallback lack it
        note = f"{note} fallback ran {plural(result['fallback_ticks'], 'tick')}".strip()
    if result["stop_reason"]:
        note = f"{note} stopped: {result['stop_reason']}".strip()
    row = ROW.format(
        result["who"],
        result["seed"],
        f"{result['ticks_completed']}/{result['ticks']}",
        _value(metrics["profit"], ",.2f"),
        _value(metrics["met_demand_pct"], ".1f"),
        _value(metrics["line_utilization_pct"], ".1f"),
        _value(metrics["throughput"], ".2f"),
        f"${result['cost']:.2f}",
        note,
    )
    return row.rstrip()


def _summary(outcomes: Sequence[Outcome]) -> None:
    by_who: dict[str, list[dict[str, Any]]] = {}
    for outcome in outcomes:
        by_who.setdefault(outcome.result["who"], []).append(outcome.result)
    print()
    print(SUMMARY.format("who", "runs", "mean profit", "min", "max", "met %", "util %", "cost"))
    for who, results in by_who.items():
        profits = [r["metrics"]["profit"] for r in results]
        met = [r["metrics"]["met_demand_pct"] for r in results]
        utilization = [r["metrics"]["line_utilization_pct"] for r in results]
        print(
            SUMMARY.format(
                who,
                len(results),
                f"{mean(profits):,.2f}",
                f"{min(profits):,.2f}",
                f"{max(profits):,.2f}",
                _value(mean(met) if None not in met else None, ".1f"),
                _value(mean(utilization) if None not in utilization else None, ".1f"),
                f"${sum(r['cost'] for r in results):.2f}",
            )
        )


def run(args: argparse.Namespace) -> int:
    """The `run` command: each decider on each seed, a row per run, then a summary per decider."""
    if args.who == "agent" and not args.paid:
        print(f"Refused: {PAID_REFUSAL}", file=sys.stderr)
        return 2
    deciders = list(POLICIES) if args.who == "rules" else [args.who]
    print(
        ROW.format("who", "seed", "ticks", "profit", "met %", "util %", "thru", "cost", "").rstrip()
    )
    outcomes: list[Outcome] = []
    status = 0
    try:
        for decider in deciders:
            for seed in args.seeds:
                outcomes.append(_run_one(args, decider, seed))
                print(_row(outcomes[-1]), flush=True)
    except budget.Refused as refusal:
        print(f"Refused: {refusal}", file=sys.stderr)
        status = 1
    if outcomes:
        _summary(outcomes)
    return status


def _shadow_row(outcome: Outcome) -> str:
    result = outcome.result
    comparison = result["comparison"]
    note = "done before: skipped" if outcome.skipped else ""
    if result["stop_reason"]:
        note = f"{note} stopped: {result['stop_reason']}".strip()
    row = SHADOW_ROW.format(
        result["who"],
        result["seed"],
        f"{result['ticks_completed']}/{result['ticks']}",
        _value(result["metrics"]["profit"], ",.2f"),
        _value(comparison["same_pct"], ".1f"),
        _value(comparison["mean_abs_difference"], ".2f"),
        comparison["refused"],
        f"${result['cost']:.2f}",
        note,
    )
    return row.rstrip()


def shadow(args: argparse.Namespace) -> int:
    """The `shadow` command: the agent in shadow mode beside the driver rule, a row per seed.

    The profit is the plant's, run by the driver; the other columns compare
    the agent's decisions with the driver's.
    """
    if not args.paid:
        print(f"Refused: {PAID_REFUSAL}", file=sys.stderr)
        return 2
    header = ("who", "seed", "ticks", "profit", "same %", "|diff|", "refused", "cost", "")
    print(SHADOW_ROW.format(*header).rstrip())
    try:
        for seed in args.seeds:
            spec = RunSpec(args.config, seed, args.ticks)
            print(
                f"Running the agent on {args.model} in shadow mode beside {args.driver}, "
                f"seed {seed}, {args.ticks} ticks...",
                file=sys.stderr,
            )
            outcome = run_agent_in_shadow(spec, args.model, args.driver, paid=True)
            print(_shadow_row(outcome), flush=True)
    except budget.Refused as refusal:
        print(f"Refused: {refusal}", file=sys.stderr)
        return 1
    return 0


def report(args: argparse.Namespace) -> int:
    """The `report` command: the evaluation report, written from the runs' results alone."""
    try:
        found = write_report(args.runs, args.out)
    except NoRuns as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Wrote {args.out} from {len(found.runs)} runs in {args.runs}.")
    return 0


def show_budget() -> int:
    """The `budget` command: what paid runs have spent, what remains, and the estimates."""
    entries = budget.read_ledger()
    spent = budget.spent(entries)
    print(f"Spent:     ${spent:.2f} of ${budget.CEILING:.2f}, over {len(entries)} paid run(s)")
    print(f"Remaining: ${budget.CEILING - spent:.2f}")
    ticks = budget.FULL_RUN_TICKS
    for model in budget.PRICES:
        estimate = budget.estimate(model, ticks, entries)
        print(f"Estimate of a {ticks}-tick run on {model}: ${estimate:.2f}")
    return 0


def _check_run_args(args: argparse.Namespace) -> None:
    """Stop with a usage error, before any run, if the runs can't be done as asked."""
    if args.ticks < 1:
        _parser().error("--ticks needs at least 1 tick")
    try:
        RunSpec(args.config, args.seeds[0], args.ticks).check()
    except DemandError as error:
        _parser().error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command in ("run", "shadow"):
        _check_run_args(args)
    # The plant's and the agent's progress messages would bury the table.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    commands = {
        "run": run,
        "shadow": shadow,
        "report": report,
        "budget": lambda _: show_budget(),
    }
    sys.exit(commands[args.command](args))


if __name__ == "__main__":
    main()
