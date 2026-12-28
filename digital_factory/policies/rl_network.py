"""The policy network of the RL planner: one small network that scores each candidate job.

A choice's observation (`policies/sequence.py`) holds the features of up to
`CANDIDATES` jobs and a few shared ones. The same network, two layers of 32,
scores every job from its own features and the shared ones, so their order
doesn't matter. The scores are the preferences among the jobs, once the mask
has ruled out the places without a job.

A second network, two layers of 64 over the whole observation, estimates how
much is still to be earned. Only the training uses it.

`JobPolicy` is the policy class for `MaskablePPO`. A policy file names it, so it
can't be moved or renamed without training the policies again.
"""

from collections.abc import Mapping

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from torch import nn

from digital_factory.policies.sequence import (
    CANDIDATES,
    FEATURES,
    OBSERVATION_SIZE,
    SHARED_FEATURES,
)

SCORE_WIDTH = 32  # of each layer of the network that scores the jobs
VALUE_WIDTH = 64  # of each layer of the network that estimates the value

_LIMIT = 1000.0  # no feature comes near it
_JOB_FEATURES = CANDIDATES * len(FEATURES)  # the first of an observation's numbers


def observation_space() -> spaces.Box:
    """The observations of a choice."""
    return spaces.Box(-_LIMIT, _LIMIT, (OBSERVATION_SIZE,), np.float32)


def action_space() -> spaces.Discrete:
    """The answers to a choice: the index of a candidate."""
    return spaces.Discrete(CANDIDATES)


class JobScorer(nn.Module):
    """The two networks (see the module's docstring), as the policy class expects them."""

    latent_dim_pi = CANDIDATES
    latent_dim_vf = VALUE_WIDTH

    def __init__(self) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(len(FEATURES) + len(SHARED_FEATURES), SCORE_WIDTH),
            nn.Tanh(),
            nn.Linear(SCORE_WIDTH, SCORE_WIDTH),
            nn.Tanh(),
            nn.Linear(SCORE_WIDTH, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, VALUE_WIDTH),
            nn.Tanh(),
            nn.Linear(VALUE_WIDTH, VALUE_WIDTH),
            nn.Tanh(),
        )

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The scores, and what the value is read from."""
        return self.forward_actor(observations), self.forward_critic(observations)

    def forward_actor(self, observations: torch.Tensor) -> torch.Tensor:
        """A score for each candidate of each observation."""
        jobs = observations[:, :_JOB_FEATURES].reshape(-1, CANDIDATES, len(FEATURES))
        shared = observations[:, None, _JOB_FEATURES:].expand(-1, CANDIDATES, -1)
        return self.score(torch.cat([jobs, shared], dim=-1)).squeeze(-1)

    def forward_critic(self, observations: torch.Tensor) -> torch.Tensor:
        """What the value of each observation is read from."""
        return self.value(observations)


class JobPolicy(MaskableActorCriticPolicy):
    """The policy class for `MaskablePPO`: the scores of `JobScorer` are the preferences."""

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = JobScorer()

    def _build(self, lr_schedule: Schedule) -> None:
        super()._build(lr_schedule)
        # The scores need no layer after them, so an untrained policy's must be nearly even here.
        self.action_net = nn.Identity()
        nn.init.orthogonal_(self.mlp_extractor.score[-1].weight, gain=0.01)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


def weights_of(policy: JobPolicy) -> dict[str, np.ndarray]:
    """A copy of the policy's weights, by name: what is kept of it, and sent between processes."""
    return {name: tensor.numpy(force=True).copy() for name, tensor in policy.state_dict().items()}


def policy_of(weights: Mapping[str, np.ndarray]) -> JobPolicy:
    """A policy with these weights, to choose with: it can't be trained on."""
    policy = JobPolicy(observation_space(), action_space(), lambda _: 0.0)
    policy.load_state_dict({name: torch.as_tensor(array) for name, array in weights.items()})
    policy.set_training_mode(False)
    return policy
