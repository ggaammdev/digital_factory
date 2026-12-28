"""The RL planner: a trained network chooses which waiting job each free machine makes next.

It plans as `policies/sequence.py` says and leaves each choice to a policy: a
network trained for the plant by reinforcement learning in the emulated plant
(`digital_factory/training/`). Its policy is fixed. It is read once, when the
planner is made, and always gives the job with the highest score, so planning
draws no random numbers and the same state gives the same plan.

This module imports PyTorch, which takes a second or so. The registry
(`policies/registry.py`) imports it only when an RL planner is asked for.
"""

from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

from digital_factory.plant.config import PlantConfig
from digital_factory.policies.policy_files import MODELS, check_policy, policy_path
from digital_factory.policies.rl_network import JobPolicy, policy_of
from digital_factory.policies.sequence import Choice, SequencePlanner, difference, slot_name


def load_policy(path: Path) -> JobPolicy:
    """The policy in the file at `path`, once checked (`policy_files.check_policy`). Only the
    weights are read: the rest of the file could run code when it is loaded."""
    check_policy(path)
    _, parameters, _ = load_from_zip_file(path, load_data=False, device="cpu")
    return policy_of({name: tensor.numpy() for name, tensor in parameters["policy"].items()})


class RLPlanner(SequencePlanner):
    """The planner that chooses with a policy (see the module's docstring)."""

    name = "rl"
    rule = (
        "The planner chooses again every tick: its trained network scores the waiting jobs that a "
        "free machine could make next, and the highest score goes first."
    )

    def __init__(self, policy: JobPolicy) -> None:
        torch.set_num_threads(1)  # the network is too small to gain from more
        self._policy = policy

    @classmethod
    def trained(cls, config: PlantConfig, folder: Path = MODELS) -> "RLPlanner":
        """The planner with the policy trained for the config's plant. Raises ValueError, in
        words, when there is none or it was trained on other features than the code's."""
        return cls(load_policy(policy_path(config, folder)))

    def choose(self, choice: Choice) -> int:
        """The job the network scores highest."""
        index, _ = self._policy.predict(
            choice.observation, action_masks=choice.mask.copy(), deterministic=True
        )
        return int(index)

    def preferences(self, choice: Choice) -> np.ndarray:
        """The share of its preference that the network gives each of the choice's jobs."""
        observation, _ = self._policy.obs_to_tensor(choice.observation)
        with torch.no_grad():
            given = self._policy.get_distribution(observation, choice.mask.copy())
        return given.distribution.probs[0].numpy()[: len(choice.jobs)]

    def chosen(self, choice: Choice, index: int) -> str:
        """The share of its preference that the network gave the job at `index`."""
        job, share = slot_name(choice.jobs[index]), self.preferences(choice)[index]
        return (
            f"{super().chosen(choice, index)} Its network gave {job} {_percent(share)} of its "
            "preference; its reasons can't be read out of a network."
        )

    def put_ahead(self, choice: Choice, index: int, other: int) -> str:
        """The shares of its preference that the network gave the two jobs, and the facts it saw
        that differ."""
        ahead, behind = slot_name(choice.jobs[index]), slot_name(choice.jobs[other])
        shares = self.preferences(choice)
        return (
            f"{self.name} put {ahead} ahead of {behind} on {choice.machine}: its network gave "
            f"{ahead} {_percent(shares[index])} of its preference and {behind} "
            f"{_percent(shares[other])}. {difference(choice, index, other)} These are facts the "
            "network saw, not its reasons, which can't be read out of a network."
        )


def _percent(share: float) -> str:
    """A share in words, never rounded to nothing or to everything."""
    if share < 0.01:
        return "under 1%"
    return "over 99%" if share > 0.99 else f"{share:.0%}"
