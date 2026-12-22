# Digital Factory

**Digital Factory** is the autonomous control loop of a digital twin for a manufacturing plant. Each tick, about an hour of plant time, a planner written in code schedules the customers' orders on the machines. Then Claude, an AI model, reviews the schedule and may change it, and the plant works the tick.

Today the loop runs against an **emulated plant**: a simulated factory that stands in for a physical one. It becomes a digital twin when a real plant's data feeds it and its decisions are written back to that plant. [From emulated plant to digital twin](#from-emulated-plant-to-digital-twin) describes that path.

## Features

- **Emulated plant**: A Python simulation of a factory whose work follows the customers' orders. It has machine groups, queues, changeovers, wear and breakdowns, and it refuses an action it couldn't carry out. See [its rules](#the-emulated-plants-rules).
- **Plant configs**: Each plant is a TOML file, and a generator writes one from a handful of settings. A plant with 20 SKUs and one with 5,000 are included. See [Plant configs](#plant-configs).
- **Planner**: Code that schedules every order, each tick, by a dispatch rule. There are three, and another could take their place behind the same interface. See [The planner](#the-planner).
- **Claude's review**: Every tick, Claude (Opus 5.5 by default, through LangChain and LangGraph) reads the plant's state and may change the planner's schedule in five ways. See [Claude's review](#claudes-review).
- **Closed-loop control (autopilot)**: Claude reviews one tick after another on its own, for a set number of ticks, and leaves a short note on each.
- **Fallback**: When Claude's turn fails on autopilot, the planner's schedule stands for that tick and the plant goes on.
- **Supervised mode (chat)**: A person directs the review turn by turn: asks questions, asks for changes, or overrules Claude.
- **Write-back limits**: A config can cap the changes Claude makes in a tick. See [Write-back limits](#write-back-limits).
- **Benchmark planners**: The same planners running the plant alone. Claude's review is measured against them on the same orders.
- **Shadow mode**: A planner runs the plant alone while Claude reviews every tick on a copy of it. What Claude would change is recorded and never applied.
- **Order replay**: Orders can come from a CSV file instead of a random draw. A company's own order history would connect here. See [Replaying an order history](#replaying-an-order-history).
- **Decision log and tick records**: Every tick leaves a row from the planner and one from Claude: the state seen, each action with the plant's answer, and a note. A stored run can be exported as one JSON line per tick.
- **Operational metrics**: Profit, on-time delivery, lateness, fill rate, utilization, changeovers, downtime, repairs and average stock, for the whole plant, each machine group and each machine.
- **Evaluation harness**: Runs planners and Claude's review on the same plants and seeds, stores each run, skips one already stored, and writes the [evaluation report](docs/evaluation.md). Runs on Claude need `--paid` and stay under a $125.00 ceiling.
- **Memory**: The plant's history and the decision log go to a SQLite file, `factory.db`. Conversations stay in memory, for the life of the process.
- **Long sessions**: The repeated part of each request is read from Anthropic's prompt cache at a fraction of the price. Once a request passes 150,000 input tokens, Claude summarizes the earlier conversation and goes on from the summary.

## The control loop

One tick has four steps:

1. **The planner schedules.** It repairs machines, turns new orders into jobs, puts each job in a machine's queue, and queues jobs for stock.
2. **Claude reviews.** It reads an overview, looks up what it wants to know, and makes its changes. It ends its turn with a reply.
3. **The decisions are recorded** in the decision log: the planner's and Claude's.
4. **The plant works the tick.** Machines work through their queues, finished orders ship, costs are paid, and the next tick's orders arrive.

In supervised mode a person's message starts each tick, so every message is about an hour of plant time. All messages of a session are one conversation. If a turn fails, the clock doesn't move, and the next message goes on with the same tick.

On autopilot a standing message starts each tick, in a new conversation that carries only Claude's notes on the last five ticks. If a turn fails or Claude refuses it, the planner's schedule stands, with any change Claude had already made, and the plant moves on. The run ends when its ticks are over, when you stop it (the current tick is finished first), after three failed turns in a row, or when the plant has nothing to sell and no cash to go on.

### The planner

Each tick a planner takes three steps:

1. It repairs broken machines, and worn ones that aren't running a job, as far as the cash goes.
2. It makes one job for each SKU with new orders.
3. For each SKU made to stock, it compares the units in stock and in jobs with the family's cover, a number of ticks of expected demand (6 on the small and the large plant). If they fall short, it queues a job for the shortfall, or for the family's largest order if that is more. A SKU that sells very rarely gets none.

The planners differ in their dispatch rule, which says where a new job goes:

| Planner | Where a new job goes |
|---|---|
| `first_come` | To the machine of its group with the least queued work, at the end of the queue |
| `earliest_due` | To the same machine, ahead of the first waiting job that is due later |
| `family_batch` (default) | Where it saves a changeover: right after a job of its family due within 12 ticks of it, or on an idle machine that made its family last. That machine may have up to 10 ticks more queued work than the least busy one of its group. If there is none, as `earliest_due` |

A planner never moves a job once it is queued. That is left to the review.

### Claude's review

Claude reaches the plant only through 10 tools. Four are its state feed: an overview of what needs attention, a search of the open orders, one machine with its queue, and one product family. Five are its write-back path, the only changes it can make:

- move a waiting job, to any place in the queue of any machine of its group,
- hold a job, so that its machine skips it,
- release a held job,
- repair a machine, also a busy one that is nearly worn out, which the planner leaves alone,
- change a family's stock cover, from 0 to 48 ticks.

Claude never creates or cancels a job. The last tool records a request it can't carry out.

## The emulated plant's rules

The rules are invented. The numbers below come from the plant's config, and are the same in both included plants. They drive the simulation, and Claude is told them.

- **Products**: SKUs belong to product families. A family's SKUs share their cost, price and machine group. A family is made to order or made to stock. The first 20% of its SKUs take 80% of its orders.
- **Orders**: Each order is for one SKU. Orders arrive at random, at a rate that rises and falls over 24 ticks. A seed fixes them, so everyone who runs a seed faces the same orders.
  - An order for a product made to stock wants its units at once. What the stock can't fill is a lost sale.
  - An order for a product made to order is due 12 to 30 ticks later. One in ten is a rush order: due in 3 to 6 ticks, at 1.25 times the price. It ships at once if the stock covers all of it, and otherwise waits for a job.
- **Jobs**: A job makes one SKU on one machine, in one step, for open orders or for stock. Any machine of the family's group can make it. Each machine has a queue and works on one job at a time. The materials are paid when the job starts; if the cash is short, the machine waits.
- **Changeovers**: A job of another family than the machine's last one first takes one tick of the machine's time.
- **Late and at risk**: An open order is late once its due tick has passed. It is at risk when it is expected to finish after its due tick. A late order loses 5% of its price for every tick it is late, and is cancelled, unpaid, once it is 12 ticks late.
- **Costs**: Running the plant costs the same every tick, busy or idle. Each unit in stock costs $0.20 a tick. Cash can go below zero.
- **Wear and breakdowns**: Each unit made takes 0.2 health points off its machine. Below 60 health a machine may break down, with a chance that rises to 15% a tick at 0. A broken machine makes nothing until it is repaired. A repair costs $300, takes effect at once and restores 100 health.
- **Forecast**: Each family's expected demand for each of the next 10 ticks, off by up to 15%.

## Plant configs

| | `configs/small.toml` (default) | `configs/large.toml` |
|---|---|---|
| SKUs | 20 | 5,000 |
| Product families | 4, of which 2 made to stock | 40, of which 10 made to stock |
| SKUs made to stock | 10, which take half of the orders | 50, which take 60% of the orders |
| Machines | 4 in 2 groups, 12 units a tick each | 20 in 5 groups, 15 units a tick each |
| Orders | about 3 a tick | about 20 a tick |
| Starting cash | $37,974 | $244,641 |
| Running cost | $934 a tick | $3,434 a tick |

Two more are variants: `configs/small_limited.toml` is the small plant with write-back limits, and `configs/large_no_stock.toml` is the large plant with no stock kept, for one row of the evaluation report.

**To add a plant**, generate its config from the shape you want, then run a planner on it, which is free:

```bash
python scripts/make_plant_config.py --name medium --skus 200 --families 10 --stock-families 3 --groups 3 --machines 8 --orders-per-tick 8
python -m digital_factory.evaluation run --config configs/medium.toml --who family_batch
```

This writes `configs/medium.toml`. The generator draws each family's cost, price and daily cycle, and sets the machines' speed so that the expected work fills a share of their capacity. That share is `--load` (default 0.85). Leave room in it for changeovers: the more families share a group's machines, the more time those take. `--stock-skus` and `--stock-order-share` set how many of the SKUs are made to stock and what share of the orders they take, for a plant that keeps a few fast sellers in stock. Its other options are `--running-cost-share`, `--due-in LOW HIGH`, `--max-probability` (of a breakdown), `--seed` and `--out`. The same settings give the same file.

You can also write or edit a config by hand. A mistake in it is reported with the name of the key.

A config can start with `extends = "<file>"`, a path relative to it. It then takes every top-level key of that file, except those it sets itself, which replace them whole. Only one level is allowed. Give each config its own `name`, because the evaluation harness names a run's folder after it.

### Write-back limits

A config's optional `[limits]` table caps the changes Claude makes in a tick. Each limit is optional. These are the ones in `configs/small_limited.toml`:

```toml
[limits]
max_changes_per_tick = 3  # accepted changes, of any kind
max_spend_per_tick = 500.0  # $ for repairs, where they are allowed
allowed_actions = ["move_job", "hold_job", "release_job", "set_stock_cover"]  # no repairs
```

Each change is checked before it reaches the plant. One that would pass a limit is refused whole: nothing changes, Claude is told which limit it was, and the decision log records the refusal. Claude is told the limits beforehand. They bind only Claude, not the planner, which stands for a plant's existing control logic.

### Replaying an order history

A config can take its orders from a CSV file. This one replays the included sample on the small plant; save it as `configs/small_replay.toml`:

```toml
extends = "small.toml"
name = "small_replay"

[orders]
source = "csv"
path = "orders/sample_week.csv"  # relative to this file
```

The file has one row per order:

```csv
tick,sku,qty,due_in,price
2,F001-001,24,30,91.36
```

- `due_in` is the number of ticks until the order is due, and must be 0 for a SKU made to stock.
- `price` is for one unit. An order for a product made to order counts as a rush order when its price is above the family's.
- SKUs are named after their family, `F001-001` and on, so a company's own SKU numbers have to be mapped to these first.
- The forecast is the file's own coming orders, off by up to the config's `forecast_noise`.
- The plant can't run past the file's last tick. A longer run is refused before it starts.

`configs/orders/sample_week.csv` is a synthetic week for the small plant: 508 orders over 168 ticks. No company's records are in it. `python scripts/make_sample_orders.py` writes it again, byte for byte.

## Scale

The large plant has 250 times the small one's SKUs. What Claude is sent doesn't grow with them, and a tick still takes seconds to compute:

- **Instructions**: On the large plant, the system instruction and the descriptions of the 10 tools stay under 16,000 characters together. A test checks this.
- **Tool answers**: The answers to Claude's reads and changes are kept under 6,000 characters each. A longer list is cut, and says how many more there are and how to narrow the search.
- **Conversation**: On autopilot each tick is a new one, so it doesn't grow with the ticks either.
- **Time**: A test checks that three ticks of the large plant, planned and stored, take under 15 seconds without Claude.

The decision log stores a summary of the plant's state, with a line per machine group and product family and none per SKU. A test keeps it under 20,000 characters on the large plant. A config holds a count of SKUs per family, never a line per SKU.

In the [evaluation report](docs/evaluation.md), Claude's review cost $0.024 a tick on the small plant and $0.046 on the large one. The largest prompts were 10,255 and 12,130 tokens. What Claude is sent depends on the orders and machines that need attention.

## Evaluation results

From the [evaluation report](docs/evaluation.md), with runs of 50 ticks. Claude's review (Claude Opus 5.5) has one run on each plant: an example, not proof of a gain.

- **Small plant, seed 0**: `family_batch` with Claude's review made $21,809, against $20,338 for `family_batch` alone on the same orders.
- **Large plant, seed 0**: $254,736 with Claude's review, against $233,589 for `family_batch` alone. Late orders cost the planner more on this seed than usual, so there was more to win back.
- **Planners alone, seeds 0 to 19**: `family_batch` had the highest mean profit of the three on both plants, $17,406 and $221,370.
- **Large plant with no stock kept**: With this one setting changed, `family_batch` alone made less, $151,563 on average over the same 20 seeds, because it turned away every customer who buys from stock. Claude's review was not run with this setting.
- **Limits**: Every run was on the emulated plant, whose rules are invented. The advice in Claude's instructions had been tried out on the small plant's orders, so its result there may look better than on others.

## From emulated plant to digital twin

In the strict sense, a digital twin exchanges data with a physical system in both directions: the plant's state flows in and the twin's decisions flow back. This project has the control loop, and a simulation where the plant will be. The path from here:

| Stage | The plant | Claude's decisions |
|---|---|---|
| 1. Emulated plant (today) | Simulated | Applied to the simulation |
| 2. Shadow mode | A real plant's data, read-only | Logged and compared with what the plant actually did; nothing is written back |
| 3. Limited write-back | A real plant | Applied to part of the plant, within write-back limits, with a fallback to its existing control logic |
| 4. Full closed loop | A real plant | Applied continuously |

The project is at the first stage. The mechanics of the next two already run against the emulated plant: shadow mode, where a planner stands in for a plant's existing control logic, and the write-back limits and the fallback.

- **The next step is to replay a company's order history in shadow mode**, on a plant config written from its families, machines and costs. It needs an export of past orders and the figures for the config. Nothing is connected to the plant or written back to it.
- The emulated plant's rules would have to be rebuilt to match the real plant's equipment and operating policy. The control loop, the planners and Claude's tools are the parts that carry over.
- Nothing here has been validated against a real plant. The tests verify that the system follows its own rules.
- The emulated plant stays useful later, as the safe test environment for the write-back path.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd digital_factory
    ```

2.  **Create a virtual environment** with Python 3.13:
    ```bash
    python3.13 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your Claude credentials**, which only the paid commands below need:
    Sign in with the Anthropic CLI (`ant auth login`), or export an API key from the [Claude Console](https://platform.claude.com/):
    ```bash
    export ANTHROPIC_API_KEY="your_api_key_here"
    ```

5.  **(Optional) Choose a different Claude model** for the chat UI and the command line:
    ```bash
    export DIGITAL_FACTORY_MODEL="claude-sonnet-5-5"
    ```

## Usage

The chat UI and the command line call Claude on every tick. That is **billed to your Claude account**, and the evaluation harness's ceiling doesn't cover it. Both run `configs/small.toml` unless `DIGITAL_FACTORY_CONFIG` names another config, and both write the plant's history and the decision log to `factory.db` in the working directory. A later session overwrites an earlier one's ticks there. A file written by an older version is kept, renamed to `factory.db.bak-<version>`.

### Chat UI (paid)

```bash
streamlit run app.py
DIGITAL_FACTORY_CONFIG=configs/large.toml streamlit run app.py   # another plant
```

This opens a chat page in your browser. Ask "What needs attention?", or tell Claude what to change. Each message is one tick. Claude's reply appears as it is written, and each tool call is a step you can open to see its input and result.

The sidebar has the autopilot: set **Ticks to run** (up to 50) and click **Start autopilot**. Below it, the sidebar shows the plant: cash, open, late and at-risk orders, on-time delivery and fill rate so far, each machine's health and queue, and the orders that need attention.

Each browser tab has its own plant and conversation. **New session**, or reloading the page, starts over with a new random seed.

### Command line (paid)

```bash
python -m digital_factory
```

- `--config PATH`: the plant config.
- `--seed N`: the plant's seed (default: a random one, printed at the start).
- `--planner NAME`: the planner whose schedule Claude reviews: `family_batch` (default), `earliest_due` or `first_come`.
- `--autopilot TICKS`: run this many ticks on autopilot before the prompt.

At the prompt, `autopilot N` runs N ticks of closed-loop control, `status` prints an overview without calling Claude, and `exit` or `quit` ends the session. Any other line is a message to Claude, and one tick. Ctrl+C stops the autopilot after the current tick; press it again to stop at once.

### Evaluation harness

Free, the planners alone:

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who planners --seeds 0-19 --ticks 50
```

**Paid**, Claude's review, in closed-loop control and in shadow mode. Without `--paid` these refuse to start.

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who agent --seeds 0 --ticks 50 --paid
python -m digital_factory.evaluation shadow --config configs/small.toml --seeds 0 --ticks 50 --paid
```

- `--who` (only `run`, required): `planners` for all three, one planner's name, or `agent` for Claude's review.
- `--config PATH`: the plant config (default `configs/small.toml`).
- `--seeds`: such as `0-19` or `0-2,7` (default `0`).
- `--ticks`: ticks per run (default 50).
- `--planner NAME`: the planner whose schedule Claude reviews (default `family_batch`).
- `--model`: the Claude model (default `claude-opus-5-5`). Only models whose price the budget guard knows can run: this one and `claude-haiku-5-5`.
- `--paid`: allow runs on Claude.
- `--runs-dir FOLDER`: where runs are stored (default `runs/`).

Each run gets a folder, `runs/<config>__<who>__seed<k>/`, with the plant's history and decision log (`plant.db`) and its result and metrics (`result.json`). A run that has a `result.json` is skipped; delete its folder to run it again. The budget guard checks the $125.00 ceiling, which covers all paid runs together, before a run starts and while it goes on. It keeps the spend in `runs/ledger.jsonl`.

Free, what to do with stored runs:

```bash
python -m digital_factory.evaluation records --run runs/small__planner-family_batch__seed0 --out records.jsonl
python -m digital_factory.evaluation report
python -m digital_factory.evaluation budget
```

- `records` exports a run's tick records, one JSON line per tick. Without `--out` it prints them.
- `report` writes the evaluation report from the runs in `runs/`, over the one in `docs/`. It takes complete runs of 50 ticks, and of Claude's review only those on the default model and planner, and names the runs it leaves out. `--runs FOLDER` and `--out FILE` choose other paths.
- `budget` prints what paid runs have spent, what remains, and an estimate per model. The "stages" it prints are groups of past paid runs, not the stages on the way to a digital twin. `--settle` enters a paid run that was killed in the ledger, and `--runs-dir FOLDER` names another runs folder.

## Showing the app to a company

Do steps 1 to 3 before the meeting. The times and costs are those of earlier runs on Claude Opus 5.5, so expect yours to differ.

1. **Start the app** without Streamlit's Deploy button: `streamlit run app.py --client.toolbarMode viewer`.
2. **Check that Claude answers**: run the autopilot for two ticks, then click **New session** to start over.
3. **Run 20 ticks before you show anything**: set **Ticks to run** to 20 and click **Start autopilot**. A new plant has only one or two open orders and almost never a problem to show. On the small plant this takes about 1.5 minutes and costs about $0.50. You can't send a message until it ends or you press **Stop**, which waits for the current tick.
4. **Say what it is**: an emulated plant with invented rules, not connected to a real one.
5. **Show the sidebar**: the orders that need attention, the machines' health, and one machine's queue. Often nothing is late or at risk, because Claude has already dealt with it. Step 6 shows that.
6. **Open a tick in the chat where Claude changed something**: look for a step such as "Move job J53 to M01, position 0". Show what the planner did, Claude's tool calls, and its note. In the stored run on the small plant, Claude changed something in 6 of the first 20 ticks. If you find none, run ten more.
7. **Talk to Claude**: ask "What needs attention?" or "What did you do on autopilot?" (it knows its notes on the last five ticks). Then overrule it: pick a job from the end of a machine's queue and write, for example, "Move job J12 to the front of its queue". Each message is one tick and is billed.
8. **Close with the results and the next step.** The [evaluation report](docs/evaluation.md) has one run on Claude for each plant: an example, not proof of a gain. The next step for a company is read-only: replaying its order history in shadow mode, on a plant config written for it.

Good to know:

- **To show scale**, start with `DIGITAL_FACTORY_CONFIG=configs/large.toml` in front of the command in step 1. There, 20 ticks take about 3 minutes and cost about $1. Claude has more to do on it: in the stored run it changed something in 15 of the first 20 ticks.
- **Cash falls at first**, because the planner fills the empty stock and materials are paid before anything is sold. It is usually back above its start by tick 20 on the large plant and by tick 30 on the small one.
- **Don't reload the page**: the session is lost.
- **For the same orders every time**, use the command line, such as `python -m digital_factory --seed 0 --autopilot 20`. The chat page has no seed setting. Claude's answers still vary.

## Components

The code is in the `digital_factory` package, in layers. Each imports only from those below it, and `plant` imports none of the others, so the emulated plant can be replaced by a real plant's data feed. From top to bottom:

- `ui/`: `chat.py`, the Streamlit chat page; `cli.py`, the command line; `session.py`, how both start a session.
- `evaluation/`
  - `__main__.py`: the commands of `python -m digital_factory.evaluation`.
  - `harness.py`: one stored run, of a planner or of Claude's review; `runner.py`: a planner running a plant.
  - `shadow.py`: shadow mode, and how Claude changed the planner's schedule.
  - `metrics.py`: the operational metrics; `records.py`: the tick records; `report.py`: the evaluation report.
  - `budget.py`: the budget guard: prices, the spend ledger and the ceiling.
- `agent/`
  - `control.py`: the control logic, a LangGraph loop around Claude's review.
  - `tools.py`: Claude's tools, which enforce the write-back limits; `answers.py`: the text of their answers, within the size limit.
  - `autopilot.py`: closed-loop control, one tick at a time, with the fallback.
  - `usage.py`: the tokens of each request; `system_instruction.txt`: what Claude is told, with the plant's rules filled in.
- `policies/`: `base.py`, what a planner is, and its part of a tick; `planners.py`, the three dispatch planners.
- `decision_log.py`: the decision log, in the plant's SQLite file.
- `plant/`
  - `interface.py`: the plant as the planners and Claude's tools see it: snapshots, actions and their results.
  - `emulated.py`: the emulated plant; `orders.py`: synthetic orders and order replay; `history.py`: the plant's history in SQLite.
  - `config.py`: plant configs; `generate.py`: the generator.
  - `rules_text.py`: the plant's rules in words, for Claude; `summary.py`: the summary of the plant's state.

Around it: `app.py` starts the chat page, `configs/` holds the plants, and `scripts/` the generator's command and the one that writes the sample orders. [`docs/dev.md`](docs/dev.md) has the developer notes: the checks CI runs, the full layout and the architecture rules.

## Tests

None of the tests need an API key or network access: Claude is replaced by a scripted stand-in, and nothing calls the Claude API.

```bash
python -m unittest discover -s tests -t .
```

- `tests/test_config.py`: plant configs, their errors and the generator.
- `tests/test_orders.py`: synthetic orders, their forecast and order replay.
- `tests/test_plant.py`: the emulated plant's rules, on a tiny plant worked out by hand.
- `tests/test_large_plant.py`: the time a tick of the large plant takes.
- `tests/test_history.py`: the plant's history and its schema version.
- `tests/test_summary.py`: the summary of the plant's state, and its size.
- `tests/test_decision_log.py`: the decision log.
- `tests/test_planners.py`: the three planners.
- `tests/test_tools.py`: Claude's tools: what they answer, what they change, and their size.
- `tests/test_limits.py`: the write-back limits.
- `tests/test_agent.py`: the agent loop, and what a request to a mocked Claude API carries.
- `tests/test_autopilot.py`: closed-loop control and the fallback.
- `tests/test_shadow.py`: shadow mode.
- `tests/test_metrics.py`: the operational metrics.
- `tests/test_records.py`: the tick records.
- `tests/test_evaluation.py`: the evaluation harness and the budget guard.
- `tests/test_report.py`: the evaluation report.
- `tests/test_main.py`: the command line.
- `tests/test_app.py`: the chat page, run headless.
