"""The evaluation report's section on the training of the RL planner: how each plant's policy was
trained, on which seeds, and what the training adds.

The facts come from the `.json` beside each policy file, which the training
wrote. They describe the policies in this repository, so the runs reported
should be of those: after a training, the RL planner's runs are to be made
again.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from digital_factory.evaluation.report_planners import MORE_SEEDS, signed
from digital_factory.evaluation.report_runs import (
    HAND_SET,
    RULE,
    SET_HEADS,
    Evidence,
    Plant,
    RunSet,
)
from digital_factory.evaluation.report_text import code, seeds_named, spans, table
from digital_factory.plant.config import names
from digital_factory.policies.policy_files import policy_facts, policy_path
from digital_factory.training.seeds import order_seeds


@dataclass(frozen=True)
class Training:
    """How the policy of a plant was trained, from the facts stored with it."""

    plant: Plant
    facts: Mapping[str, Any]

    @property
    def name(self) -> str:
        return f"The {self.plant.name} plant"

    @property
    def settings(self) -> Mapping[str, Any]:
        return self.facts["settings"]

    @property
    def orders(self) -> list[int]:
        """The seeds of the orders it practised on, in all its starts."""
        settings = self.settings
        count = settings["order_sets"] * settings["processes"]
        starts = range(settings["seed"], settings["seed"] + settings["starts"])
        return [seed for start in starts for seed in order_seeds(start, count)]

    @property
    def choosing(self) -> range:
        """The seeds its best policy was chosen on."""
        first, last = map(int, self.facts["choosing"]["seeds"].split("-"))
        return range(first, last + 1)

    def gain(self, profit: float) -> float:
        """By how many percent a mean profit on the choosing seeds is above the benchmark's."""
        return 100 * (profit / self.facts["choosing"]["benchmark_mean_profit"] - 1)

    @property
    def kept(self) -> float:
        """What the policy kept gained on the choosing seeds, in percent."""
        return self.gain(self.facts["choosing"]["mean_profit"])

    @property
    def untrained(self) -> list[float]:
        """What the network that each start began with gained there, before any training."""
        return [self.gain(trials[0]["mean_profit"]) for trials in self.facts["trials"].values()]

    @property
    def began(self) -> float:
        """What the network that became the policy kept gained there, before any training."""
        return self.gain(self.facts["trials"][f"seed {self.facts['seed']}"][0]["mean_profit"])

    @property
    def pays(self) -> bool:
        """Whether the training clearly added something: over the untrained networks, and over
        choosing by a score that a person set."""
        return self.kept > max(self.untrained) and self.plant.leads(HAND_SET)


def trainings(evidence: Evidence) -> list[Training]:
    return [Training(p, policy_facts(policy_path(p.config))) for p in evidence.plants]


def training_section(evidence: Evidence) -> list[str]:
    found = trainings(evidence)
    return [*_how(found), _seeds_apart(found, evidence), "", *_what_it_adds(found, evidence)]


def _how(found: Sequence[Training]) -> list[str]:
    facts, settings = found[0].facts, found[0].settings
    rows = [
        ("Training runs, of which the best was kept", *(str(t.settings["starts"]) for t in found)),
        ("Choices (steps) asked for in each", *(f"{t.settings['steps']:,}" for t in found)),
        ("Choices behind the policy kept", *(f"{t.facts['steps']:,}" for t in found)),
        ("Seeds of the practice orders", *(names(spans(t.orders)) for t in found)),
        ("Seeds the policy was chosen on", *(names(spans(t.choosing)) for t in found)),
    ]
    return [
        "The RL planner is a reinforcement-learning planner, trained with PPO (Stable-Baselines3) "
        "in the emulated plant. Whenever a machine is free, a small network, the policy, picks its "
        f"next job from a shortlist of {facts['candidates']}. It decides no more than that: these "
        f"are the best {facts['candidates']} by the score that {code(HAND_SET)} uses, and new jobs "
        f"are made and first placed as {code(RULE)} does it. The network learned to pick by "
        "trial and error, separately for each plant, before any of its runs in this report. **Its "
        "training is over when the planner runs:** the network stays as it is.",
        "",
        *table(("", *(t.name for t in found)), rows),
        "- **What it was rewarded for:** money alone. A customer turned away counts only as the "
        "sale that is lost. The reward is what the plant gained, with stock and running jobs at "
        f"the cost of their materials, less what {code(facts['choosing']['benchmark'])} gained in "
        "the same ticks on the same orders, which takes out the luck of the orders.",
        f"- **How it practised:** in episodes of {settings['ticks']} ticks of one machine group, "
        "run as a plant of its own. In part of them a scripted person locked random jobs, because "
        "a person can do that in the chat and the planner has to work around it.",
        f"- **How the policy was chosen:** about every {settings['trial_every']:,} choices, the "
        "network as it then was ran the whole plant on the choosing seeds. Of these trained "
        "networks, the one with the highest mean profit was kept.",
    ]


def _seeds_apart(found: Sequence[Training], evidence: Evidence) -> str:
    """Whether a seed of the reported runs was met in training, worked out from the ranges."""
    reported = {run.seed for run in evidence.runs}
    met = reported & {seed for t in found for seed in (*t.orders, *t.choosing)}
    if met:
        return (
            f"- **Not kept apart:** {seeds_named(met)} of this report's runs were also used to "
            "train or choose a policy, so the RL planner's results there prove little."
        )
    return (
        f"- **Kept apart:** the runs in this report are on {seeds_named(reported)}. None of these "
        "was used to train a policy or to choose it."
    )


# What the training adds ------------------------------------------------------


def _what_it_adds(found: Sequence[Training], evidence: Evidence) -> list[str]:
    rows = [
        (f"Training run {start}, before any training", *(f"{gain:+.1f}%" for gain in gains))
        for start, gains in enumerate(zip(*(t.untrained for t in found), strict=False), 1)
    ]
    rows.append(("The policy kept, trained", *(f"{t.kept:+.1f}%" for t in found)))
    shares = [
        [*cells, *signed(runs.compare(RULE)), *signed(runs.compare(RULE, HAND_SET)), _share(runs)]
        for cells, runs in evidence.sets
    ]
    head = (*SET_HEADS, "RL planner's profit", "Its fill rate", f"{code(HAND_SET)}'s profit")
    head += ("Its fill rate", "Share reached without training")
    return [
        "**What the training adds.** One yardstick is the network each training run began with, "
        "before it learned anything. It ran the choosing seeds too, but is never kept, since an "
        f"untrained network can do well by luck. Profit there against {code(RULE)} (the training "
        "keeps no fill rate):",
        "",
        *table(("", *(t.name for t in found)), rows),
        f"The other yardstick is {code(HAND_SET)}, which also decides again every tick, by a score "
        f"whose weights a person set. What it gains over {code(RULE)} is at least what can be had "
        "without training: other weights might gain more. A run, on average:",
        "",
        *table(head, shares, left=3),
        *map(_verdict, found),
        "",
    ]


def _share(runs: RunSet) -> str:
    """How much of the RL planner's gain over the best dispatch rule `hand_set` reaches."""
    ours, by_hand = runs.compare(RULE).gap, runs.compare(RULE, HAND_SET).gap
    if ours <= 0:
        return "no gain"
    if by_hand <= 0:
        return "none"
    return "all" if by_hand >= ours else f"{100 * by_hand / ours:.0f}%"


def _verdict(training: Training) -> str:
    """What follows for a plant from both yardsticks."""
    kept, best = training.kept, max(training.untrained)
    shown = "adds something" if training.pays else "shows no clear gain"
    text = (
        f"- **On the {training.plant.name} plant the training {shown}.** The policy kept was "
        f"trained for {training.facts['steps']:,} choices. On the choosing seeds "
        f"that took it from {training.began:+.1f}% to {kept:+.1f}% against {code(RULE)}; the best "
        f"untrained network made {best:+.1f}%."
    )
    if training.plant.leads(HAND_SET):
        return f"{text} It clearly earned more than {code(HAND_SET)} in every set of runs."
    return f'{text} Its lead over {code(HAND_SET)} isn\'t clear (see "{MORE_SEEDS}").'
