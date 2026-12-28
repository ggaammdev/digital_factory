# Digital Factory

**Digital Factory** is the autonomous control loop of a digital twin for a manufacturing plant. Each tick, about an hour of plant time, a planner written in code schedules the customers' orders on the machines, and the plant works them. Claude, an AI model, answers a person's questions and makes the changes they ask for. It can also review every tick's schedule and change it.

Today the loop runs against an **emulated plant**: a simulated factory that stands in for a physical one. It becomes a digital twin when a real plant's data feeds it and its decisions are written back to that plant.

## What it does

- **Plans in code, reviews with Claude**: Three planners schedule every order by a dispatch rule. Claude can then move, hold or release a job, repair a machine, or change how much stock a product family keeps, and nothing else.
- **Runs on its own or with a person**: On autopilot the planner runs the plant tick after tick, with Claude's review if you want it (closed-loop control). In the chat, a person asks Claude questions or has it change something, and the planner works around the change (supervised mode).
- **Keeps Claude within bounds**: If Claude's turn fails on autopilot, the planner's schedule stands as the fallback and the plant goes on. Write-back limits can cap what Claude changes in a tick.
- **Scales**: Plants are config files, and a generator writes new ones. One with 20 SKUs and one with 5,000 are included, and what Claude is sent doesn't grow with the SKUs.
- **Measures itself**: Every decision goes to a decision log. Claude's review is compared with the planners alone on the same orders, and shadow mode records what Claude would change without applying it.
- **Replays an order history**: Orders can come from a CSV file instead of a random draw.

[How it works](docs/how-it-works.md) explains a tick step by step, the planners, Claude's tools and the emulated plant's rules.

## Quick start

You need Python 3.13.

### Setup

```bash
git clone <repository-url>
cd digital_factory
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

This includes PyTorch, a large download. On Linux its default build brings gigabytes of GPU libraries that nothing here uses. To avoid them, install the CPU build before the last command:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
```

### Run a planner alone (free)

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who family_batch --seeds 0 --ticks 50
```

### Watch it run and talk to Claude (messages are paid)

```bash
streamlit run app.py
```

Click **Start** in the sidebar, and a planner runs the plant, which is free. Ask Claude "What needs attention?", or tell it what to change. Messages are **billed to your Claude account** and need credentials: sign in with the Anthropic CLI (`ant auth login`), or set `ANTHROPIC_API_KEY` to a key from the [Claude Console](https://platform.claude.com/).

`python -m digital_factory` does the same in a terminal. With `--review`, Claude reviews every tick there, and each one is billed: about $0.02 on the small plant in earlier runs.

[Usage](docs/usage.md) has every command and option, and how to write a plant config.

## Results

Claude's review against the default planner alone, on the same orders (seed 0). A run is 50 ticks, about two days of plant time:

| Plant | Measure | Planner alone | With Claude's review |
|---|---|---|---|
| Small (20 SKUs) | Profit | $20,338 | $21,809 (+7.2%) |
| | On-time delivery | 90.9% | 96.4% |
| Large (5,000 SKUs) | Profit | $233,589 | $254,736 (+9.1%) |
| | On-time delivery | 87.1% | 96.8% |

- **One run on each plant**: an example, not proof of a gain.
- **Seed 0 favors Claude on the large plant**: Late orders cost the planner $17,073 there, against $6,786 on average over 20 seeds, so there was more to win back than usual. The planner's on-time delivery averages 92.3% over those seeds.
- **The plant's rules are invented**, and Claude's instructions had been tried out on the small plant's orders before.

The [evaluation report](docs/evaluation.md) has the full results.

## From emulated plant to digital twin

| Stage | The plant | Claude's decisions |
|---|---|---|
| 1. Emulated plant (today) | Simulated | Applied to the simulation |
| 2. Shadow mode | A real plant's data, read-only | Logged and compared with what the plant actually did; nothing is written back |
| 3. Limited write-back | A real plant | Applied to part of the plant, within write-back limits, with a fallback to its existing control logic |
| 4. Full closed loop | A real plant | Applied continuously |

The mechanics of stages 2 and 3 (shadow mode, write-back limits and the fallback) already run against the emulated plant. The next step is to replay a company's order history in shadow mode, on a plant config written from its families, machines and costs. The control loop, the planners and Claude's tools carry over to a real plant; the emulated plant's rules would have to be rebuilt to match it. Nothing here has been validated against a real plant.

## Documentation

- [How it works](docs/how-it-works.md): the control loop, the plant's rules, what is stored, and scale.
- [Usage](docs/usage.md): the chat page, the command line, the evaluation harness and plant configs.
- [Showing the app to a company](docs/demo.md): a demo in eight steps.
- [Evaluation report](docs/evaluation.md): what was measured, and its limits.
- [Developer notes](docs/dev.md): the checks, the code's layout and the architecture rules.
