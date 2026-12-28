"""python -m digital_factory.training: train a policy for the RL planner on a plant.

python -m digital_factory.training --config configs/small.toml [--out FILE.zip]
    [--steps N] [--seed N] [--starts N] ... (see --help)

It runs in the emulated plant, free and offline, and prints how the policy does
on the choosing seeds every 50,000 steps. At the end it writes the best policy,
and a .json with the facts about it, to the folder the app loads policies from,
or to --out. It needs no graphics card.
"""

import argparse
import shlex
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from digital_factory.plant.config import DEFAULT_CONFIG_PATH, ConfigError, load
from digital_factory.policies.policy_files import policy_path
from digital_factory.training.train import (
    DEFAULTS_MANY_MACHINES,
    MANY_MACHINES,
    Settings,
    Start,
    train,
    write,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m digital_factory.training",
        description="Train a policy for the RL planner in the emulated plant, and store it.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        metavar="PATH",
        help="the plant's config file (default: configs/small.toml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        help="the .zip file to write (default: the plant's policy file, which the app loads)",
    )
    for setting in fields(Settings):
        default = str(setting.default)
        if setting.name in DEFAULTS_MANY_MACHINES:
            many = DEFAULTS_MANY_MACHINES[setting.name]
            default += f", or {many} for a plant with over {MANY_MACHINES} machines"
        parser.add_argument(
            _option(setting.name),
            type=setting.type,
            metavar="N" if setting.type is int else "X",
            help=f"{setting.metadata['help']} (default: {default})",
        )
    return parser


def _option(setting: str) -> str:
    return f"--{setting.replace('_', '-')}"


def _command(config: Path, given: dict[str, float]) -> str:
    """The command that trains the same policy again, without a path of this machine."""
    root = DEFAULT_CONFIG_PATH.parents[1]
    path = config.resolve()
    shown = path.relative_to(root) if path.is_relative_to(root) else Path(path.name)
    words = ["python", "-m", "digital_factory.training", "--config", shown.as_posix()]
    for name, value in given.items():
        words += [_option(name), str(value)]
    return shlex.join(words)


def _summary(starts: list[Start]) -> str:
    """Each start's best policy, in the order they were made."""
    return "\n".join(
        f"Seed {start.seed}: best after {start.best.steps:,} steps: {start.best}"
        for start in sorted(starts, key=lambda start: start.seed)
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    names = [setting.name for setting in fields(Settings)]
    given = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    try:
        config = load(args.config)
        settings = Settings.for_plant(config, **given)
    except (ConfigError, ValueError) as error:
        parser.error(str(error))
    out = args.out or policy_path(config)
    if out.suffix != ".zip":
        parser.error(f"--out must name a .zip file, not {out}")
    out.parent.mkdir(parents=True, exist_ok=True)  # now rather than after the training
    try:
        starts = train(config, settings, lambda line: print(line, flush=True))
    except KeyboardInterrupt:
        print("Interrupted: no policy was written.", file=sys.stderr)
        sys.exit(130)
    write(out, config, settings, starts, _command(args.config, given))
    print(_summary(starts))
    print(f"Wrote the policy of seed {starts[0].seed} to {out}, and the facts about it beside it.")


if __name__ == "__main__":
    main()
