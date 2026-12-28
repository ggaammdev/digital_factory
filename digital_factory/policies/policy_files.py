"""Policy files: where the RL planner's policies are, and what is kept with each.

A policy is the trained network of the RL planner (`policies/rl.py`) for one
plant. It takes two files in `MODELS`, named after the plant's config, or after
its `trained_planner` if it has one:

- `<name>.zip`: the network's weights, in Stable-Baselines3's format.
- `<name>.json`: facts about it: the features it was trained on, and how it
  was trained and tried (`training/train.py` writes them).

This module only finds and checks the files. It doesn't import PyTorch, so
asking whether a plant has a policy costs nothing.
"""

import json
from pathlib import Path
from typing import Any

from digital_factory.plant.config import PlantConfig, names
from digital_factory.policies.sequence import CANDIDATES, FEATURES, SHARED_FEATURES

# The app loads policies from this folder only: see "Policy files" in docs/dev.md.
MODELS = Path(__file__).parent / "models"

TRAINING_COMMAND = "python -m digital_factory.training --config <config file>"


def policy_path(config: PlantConfig, folder: Path = MODELS) -> Path:
    """The policy file of the config's plant, whether it is there or not; its facts are beside
    it. It is always in `folder` itself, whatever the config is named."""
    return folder / Path(f"{config.policy_name}.zip").name


def has_policy(config: PlantConfig, folder: Path = MODELS) -> bool:
    """Whether the config's plant has a policy, so that the RL planner can run it."""
    return policy_path(config, folder).is_file()


def policy_facts(path: Path) -> dict[str, Any]:
    """The facts kept beside the policy file at `path`. Raises OSError or ValueError if they can't
    be read."""
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def inputs() -> dict[str, Any]:
    """What a network trained by this code sees at a choice, in order: kept with each policy."""
    return {
        "candidates": CANDIDATES,
        "features": list(FEATURES),
        "shared_features": list(SHARED_FEATURES),
    }


def check_policy(path: Path) -> None:
    """Raise ValueError, in words, unless the policy file at `path` is there and was trained on
    the inputs this code gives a network."""
    if not path.is_file():
        raise ValueError(
            f"There is no policy {path.stem!r} for the RL planner. Train one with "
            f"`{TRAINING_COMMAND}`, or choose another planner."
        )
    facts = path.with_suffix(".json")
    try:
        trained_on = policy_facts(path)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"The policy {path.name} can't be used: {facts.name}, which says what it was trained "
            f"on, can't be read. Train it again with `{TRAINING_COMMAND}`."
        ) from error
    differ = [key for key, value in inputs().items() if trained_on.get(key) != value]
    if differ:
        raise ValueError(
            f"The policy {path.name} can't be used: it was trained on other inputs than this "
            f"version gives it ({names(differ)} in {facts.name}). Train it again with "
            f"`{TRAINING_COMMAND}`."
        )
