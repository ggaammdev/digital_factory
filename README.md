# Digital Factory

**Digital Factory** is the autonomous control loop of a digital twin for a manufacturing plant. Each tick, about an hour of plant time, a reinforcement-learning planner, trained with PPO (Stable-Baselines3) in an emulated plant, schedules the customers' orders on the machines, and the plant works them. Claude, an AI model, is the operator a person talks to: it answers questions and carries out changes, and takes no part in a tick.

Today the loop runs against an **emulated plant**: a simulated factory that stands in for a physical one. It becomes a digital twin when a real plant's data feeds it and its decisions are written back to that plant.

## What it does

- **Plans every tick by itself**: The RL planner decides again each tick which waiting job a free machine makes next. Its training is over when it runs: nothing learns while the plant runs. Three dispatch rules and `hand_set`, a score with weights set by hand, can run the plant instead.
- **Works around a person**: Ask Claude "Why is J12 behind J9?", or tell it "Make job J12 next on its machine". A job you move is locked: the planner leaves it there and plans the others around it, until it is made or you drop the lock.
- **Goes on without Claude**: The planner and the plant need no Claude and no credentials. If Claude fails, the plant doesn't notice. Claude can also review every tick's schedule, an option that is off by default.
- **Scales**: Plants are config files. One with 20 SKUs and one with 5,000 are included, each with a trained policy, and what Claude is sent doesn't grow with the SKUs.
- **Measures itself**: Every decision goes to a decision log, and the planners are compared on the same orders.

[How it works](docs/how-it-works.md) explains a tick step by step, the planners, the training, locks and the emulated plant's rules.

## Quick start

You need Python 3.13. Only messages to Claude need credentials and cost money.

### Setup

```bash
git clone <repository-url>
cd digital_factory
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

This includes PyTorch, a large download. On Linux, run `pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0` before the last command, to avoid gigabytes of GPU libraries that nothing here uses.

### Run the plant (free)

```bash
python -m digital_factory --seed 1 --autopilot 20   # 20 ticks in the terminal, then a prompt; exit ends it
streamlit run app.py                                # the chat page: click Start in the sidebar
```

### Talk to Claude (paid)

Type a message in the chat page or at the prompt, such as "What needs attention?". Messages are **billed to your Claude account**: $0.013 to $0.015 each on the default model in our check of the chat. Sign in with the Anthropic CLI (`ant auth login`), or set `ANTHROPIC_API_KEY` to a key from the [Claude Console](https://platform.claude.com/), before you start the app.

[Usage](docs/usage.md) has every command and option, and how to write a plant config.

## Results

The RL planner against two planners that need no training: `hand_set`, and `family_batch`, a dispatch rule. All faced the same orders. The figures are means over runs of 50 ticks, about two days of plant time:

| Plant | Planner | Profit | Fill rate (sales from stock) | On-time delivery |
|---|---|---:|---:|---:|
| Small (20 SKUs), 100 runs | `rl`, the RL planner | $22,664 | 69.2% | 97.1% |
| | `hand_set` | $21,757 | 77.9% | 96.7% |
| | `family_batch` | $16,498 | 84.7% | 87.4% |
| Large (5,000 SKUs), 20 runs | `rl`, the RL planner | $240,639 | 74.5% | 97.8% |
| | `hand_set` | $216,354 | 83.9% | 98.8% |
| | `family_batch` | $225,614 | 85.6% | 92.0% |

- **It earned clearly more than the dispatch rule on both plants, but delivered less from stock**: its fill rate was 10.8 to 15.8 points lower in every set of runs. A company that sells from stock may well object to that.
- **On the small plant it isn't clearly better than `hand_set`**: over 200 ticks the two earned about the same. On the large plant it is.
- **The plant's rules are invented**, and the policies were trained in the same emulated plant they are measured in.
- **Claude is little measured**: 47 of 48 messages passed a check of the chat, in 4 conversations, and its review of every tick had one run on each plant. These are examples, not rates.

The [evaluation report](docs/evaluation.md) has the full results.

## From emulated plant to digital twin

| Stage | The plant | The planner's and a person's decisions |
|---|---|---|
| 1. Emulated plant (today) | Simulated | Applied to the simulation |
| 2. Shadow mode | A real plant's data, read-only | Compared with what the plant actually did; nothing is written back |
| 3. Limited write-back | A real plant | Applied to part of the plant, within limits, with its existing control logic as the fallback |
| 4. Full closed loop | A real plant | Applied continuously |

**The next step is to replay a company's order history, read-only,** on a plant config written from its families, machines and costs. The dispatch rules and `hand_set` can run on that config as they are. The RL planner needs more: an emulator close to the company's plant, to be trained in.

Parts of stages 2 and 3 already run against the emulated plant: orders replayed from a CSV file, a shadow mode that records what Claude's review would change, write-back limits on Claude's changes, and a fallback to the planner's schedule when that review fails. Nothing here has been validated against a real plant.

## Documentation

- [How it works](docs/how-it-works.md): the control loop, the planners and the training, locks, the plant's rules, and scale.
- [Usage](docs/usage.md): the chat page, the command line, the evaluation harness, plant configs and training a policy.
- [Showing the app to a company](docs/demo.md): a demo in ten steps.
- [Evaluation report](docs/evaluation.md): what was measured, and its limits.
- [Developer notes](docs/dev.md): the checks, the code's layout and the architecture rules.
