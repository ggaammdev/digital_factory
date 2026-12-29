# Usage

Every command and its options, and how to write a plant config. Do the [setup](../README.md#setup) first, and run everything from the repository root.

In the chat page and the command line a planner runs the plant, which is free. Only your messages call Claude. They are **billed to your Claude account**, and the evaluation harness's ceiling doesn't cover them. Without credentials all the rest works. These hold for both:

- **The plant** is `configs/small_cover18.toml`, the small plant with a [stock cover](how-it-works.md#the-stock-cover) of 18 ticks, unless `DIGITAL_FACTORY_CONFIG` names another config. The evaluation and the training keep `configs/small.toml`, with 6 ticks, as their default: the evaluation report's first tables are about that plant.
- **The planner** is `rl`, a reinforcement-learning planner, trained with PPO (Stable-Baselines3) in the emulated plant. A plant without a trained policy runs on `family_batch`, and the app says so and how to train one.
- **The Claude model** is `claude-opus-5-5`, unless `DIGITAL_FACTORY_MODEL` names another, such as `claude-sonnet-5-5`.
- **The plant's history and the decision log** go to `factory.db` in the working directory. A later session overwrites an earlier one's ticks there. A file written by an older version is kept, renamed to `factory.db.bak-<version>`.

## Chat page

```bash
streamlit run app.py
DIGITAL_FACTORY_CONFIG=configs/large_cover18.toml streamlit run app.py   # the large plant
```

This opens the page in your browser. In the sidebar, **Step** works one tick, and **Start** has the autopilot work as many as **Ticks to run** says, 1 to 500, at two a second. **Pause** ends the run. The chat shows a run as one entry: how far it is, what it brought and how it ended.

Ask Claude about the plant, such as "What needs attention?", or have something changed, such as "Make job J12 next on its machine" or "Run 20 ticks". Claude's reply appears as it is written, and each tool call is a step you can open to see its input and result. A message doesn't move the plant's clock. You can send one while the autopilot runs: the plant waits while Claude answers, and then the run goes on.

A job that Claude moves for you is locked where it was put, and the planner plans the others around it until it is made. The sidebar lists the jobs that are locked or held, with a button to **Drop** the lock or **Release** the job. It also shows cash, open, late and at-risk orders, on-time delivery and fill rate so far, each machine's health and queue, and the orders that need attention. Its foot names the plant, its seed, the stock cover in force, the planner and the model.

Each browser tab has its own plant and conversation. **New session**, or reloading the page, starts over with a new random seed.

## Command line

```bash
python -m digital_factory
python -m digital_factory --seed 0 --autopilot 20   # 20 ticks, then the prompt
```

At the prompt you step the plant, set the autopilot and talk to Claude.

- `--config PATH`: the plant config, such as `configs/large_cover18.toml` for the large plant.
- `--seed N`: the plant's seed (default: a random one, printed at the start).
- `--planner NAME`: the planner that runs the plant: `rl`, `hand_set`, `family_batch`, `earliest_due` or `first_come`. [How it works](how-it-works.md#the-planners) says how they differ.
- `--autopilot TICKS`: run this many ticks, 1 to 500, before the prompt.
- `--review`: have Claude review every tick instead (below).

These commands are free:

| At the prompt | What it does |
|---|---|
| `status` | Prints an overview of the plant, and the stock cover in force. |
| `step` | Runs one tick. |
| `autopilot N` | Runs N ticks, 1 to 500, and prints a line for each. Ctrl+C pauses after the current tick; press it again to quit at once. |
| `locks` | Lists the jobs that are locked or held. |
| `drop J12` | Drops the lock of job J12. |
| `exit` or `quit` | Ends the session. |

Any other line is a message to Claude. Ask about the plant, or have something changed, such as "Make order O12-1 next on its machine" or "Run 20 ticks". A message doesn't move the plant's clock: ticks you ask for run once Claude's reply is over. Ctrl+C breaks off Claude's turn. What it had changed stands, and your next message starts a new conversation.

### Claude's review of every tick (paid)

```bash
python -m digital_factory --review
```

Here a planner schedules each tick and Claude reviews the schedule, so every tick is billed: about $0.02 on the small plant and $0.05 on the large one, measured at a stock cover of 6 ticks. It takes `--config`, `--seed` and `--autopilot` too, and `--planner NAME` is the planner whose schedule Claude reviews: `family_batch` (default), `earliest_due` or `first_come`.

At the prompt, `autopilot N` runs N ticks of closed-loop control, `status` prints an overview without calling Claude, and `exit` or `quit` ends the session. Any other line is a message to Claude, and one tick. Ctrl+C stops the autopilot after the current tick; press it again to stop at once.

## Evaluation harness

Free, the planners alone:

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who planners --seeds 0-19 --ticks 50
```

**Paid**, a check of Claude in the chat, and Claude's review in closed-loop control and in shadow mode. Without `--paid` these refuse to start.

```bash
python -m digital_factory.evaluation chat --config configs/small.toml --paid
python -m digital_factory.evaluation run --config configs/small.toml --who agent --seeds 0 --ticks 50 --paid
python -m digital_factory.evaluation shadow --config configs/small.toml --seeds 0 --ticks 50 --paid
```

`chat` holds a fixed conversation of 12 messages, on seed 0 after 20 ticks of autopilot, and checks in code whether Claude did what each one asked and nothing else. In the evaluation report it cost under $0.20 a conversation. `chat --recheck` instead of `--paid` judges a stored conversation again with today's checks, for free.

- `--who` (only `run`, required): `planners` for every planner, one planner's name, or `agent` for Claude's review. The planners are `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come`. `rl` needs a policy trained for the plant: without one, `planners` leaves it out and says so.
- `--config PATH`: the plant config (default `configs/small.toml`).
- `--seeds` (not `chat`): such as `0-19` or `0-2,7` (default `0`).
- `--ticks` (not `chat`): ticks per run (default 50).
- `--cover N` (only `run`, and not with `--who agent`): run the plant with a stock cover of N ticks, a whole number from 0, for every family made to stock (default: the config's own covers). The runs are stored under the config name `<name>_cover<N>`, and the evaluation report has a section of its own on them, "How much stock to keep".
- `--planner NAME` (only for a review): the planner whose schedule Claude reviews (default `family_batch`).
- `--model`: the Claude model (default `claude-opus-5-5`). Only models whose price the budget guard knows can run: this one and `claude-haiku-5-5`.
- `--paid`: allow runs on Claude.
- `--runs-dir FOLDER`: where runs are stored (default `runs/`).

Each run gets a folder, `runs/<config>__<who>__seed<k>/`, with the plant's history and decision log (`plant.db`) and its result (`result.json`). A planner's run of another length than 50 ticks has the length in its folder's name too, such as `small__planner-rl__seed0__200ticks`. A run that has a `result.json` is skipped; delete its folder to run it again. The budget guard checks the $125.00 ceiling, which covers all paid runs together, before a run starts and while it goes on. It keeps the spend in `runs/ledger.jsonl`.

Free, what to do with stored runs:

```bash
python -m digital_factory.evaluation records --run runs/small__planner-family_batch__seed0 --out records.jsonl
python -m digital_factory.evaluation report
python -m digital_factory.evaluation budget
```

- `records` exports a run's tick records, one JSON line per tick. Without `--out` it prints them.
- `report` writes the evaluation report from the runs in `runs/`, over the one in `docs/`. It compares planners only on seeds that `rl`, `hand_set` and `family_batch` all ran, for 50 ticks or more. It compares stock covers only for a plant whose chosen cover has a config, such as `configs/small_cover18.toml`, on the seeds of the longest runs at that cover, and needs runs with `--cover` at the plant's own cover too. It takes the paid checks of the chat, and of Claude's review only paid runs of 50 ticks on the default model and planner. It names the runs it leaves out. `--runs FOLDER` and `--out FILE` choose other paths.
- `budget` prints what paid runs have spent, what remains, and an estimate per model. The "stages" it prints are groups of past paid runs, not the stages on the way to a digital twin. `--settle` enters a paid run that was killed in the ledger, and `--runs-dir FOLDER` names another runs folder.

## Plant configs

| | The small plant | The large plant |
|---|---|---|
| With a stock cover of 18 ticks | `configs/small_cover18.toml` (the app's default) | `configs/large_cover18.toml` |
| With a stock cover of 6 ticks | `configs/small.toml` (the evaluation's and the training's default) | `configs/large.toml` |
| SKUs | 20 | 5,000 |
| Product families | 4, of which 2 made to stock | 40, of which 10 made to stock |
| SKUs made to stock | 10, which take half of the orders | 50, which take 60% of the orders |
| Machines | 4 in 2 groups, 12 units a tick each | 20 in 5 groups, 15 units a tick each |
| Orders | about 3 a tick | about 20 a tick |
| Starting cash | $37,974 | $244,641 |
| Running cost | $934 a tick | $3,434 a tick |

Two more are variants: `configs/small_limited.toml` is the small plant at 6 ticks with write-back limits, and `configs/large_no_stock.toml` is the large plant with no stock kept, for one row of the evaluation report.

**To add a plant**, generate its config from the shape you want, then run the planners on it, which is free:

```bash
python scripts/make_plant_config.py --name medium --skus 200 --families 10 --stock-families 3 --groups 3 --machines 8 --orders-per-tick 8
python -m digital_factory.evaluation run --config configs/medium.toml --who planners
```

This writes `configs/medium.toml`. The generator draws each family's cost, price and daily cycle, and sets the machines' speed so that the expected work fills a share of their capacity. That share is `--load` (default 0.85). Leave room in it for changeovers: the more families share a group's machines, the more time those take. `--stock-skus` and `--stock-order-share` set how many of the SKUs are made to stock and what share of the orders they take, for a plant that keeps a few fast sellers in stock. Its other options are `--running-cost-share`, `--due-in LOW HIGH`, `--max-probability` (of a breakdown), `--seed` and `--out`. The same settings give the same file.

You can also write or edit a config by hand. A mistake in it is reported with the name of the key.

A config can start with `extends = "<file>"`, a path relative to it. It then takes every top-level key of that file, except those it sets itself, which replace them whole. Only one level is allowed. Give each config its own `name`, because the evaluation harness names a run's folder after it.

A family made to stock has a `stock_cover`: how much of each product the planner keeps in stock, in ticks of expected demand. The optional top-level key `stock_cover`, a whole number from 0, sets it for all of them at once. This is the small plant with a cover of 12:

```toml
extends = "small.toml"
name = "small_cover12"
trained_planner = "small"  # the same machines and products, so the small plant's policy
stock_cover = 12
```

`run --cover 12 --config configs/small.toml` runs the same plant without a file.

### Training a policy for your own plant

A policy of the RL planner fits one plant. A new plant has none, so the app runs it on `family_batch` until you train one, which is free and needs no credentials:

```bash
python -m digital_factory.training --config configs/medium.toml
```

- **How long it takes:** about 6 minutes for the small plant and 10 for the large one, on an Apple M1 with 6 processes. `--processes N` sets another number of processes. It needs no graphics card.
- **What it prints:** every 50,000 steps, how the policy does against `family_batch` on orders that it isn't trained on. A step is one choice of a job.
- **What it writes:** the best policy, `digital_factory/policies/models/medium.zip`, over an earlier one, and the facts about it in `medium.json` beside it. From then on the app runs the plant with it. `--out FILE.zip` writes elsewhere, where the app doesn't look.
- **Check that it pays:** run `--who planners` with `--seeds 0-19`, and compare `rl` with `family_batch` and `hand_set`, in the fill rate as well as the profit. At a stock cover of 18 ticks the training shows no clear gain over `hand_set` on either included plant, and at 6 only on the large one.
- **Train again when you change the plant.** The policy is found by the config's `name`, and nothing notices that the plant has changed. Delete the plant's stored runs too, or they are skipped. A config that is the same plant under another name can use its policy with `trained_planner = "medium"`.

The [developer notes](dev.md#training-and-policy-files) explain the settings and the files.

### Write-back limits

A config's optional `[limits]` table caps the changes Claude makes in a tick, in the chat and in its review. Each limit is optional. These are the ones in `configs/small_limited.toml`:

```toml
[limits]
max_changes_per_tick = 3  # accepted changes, of any kind
max_spend_per_tick = 500.0  # $ for repairs, where they are allowed
allowed_actions = ["move_job", "hold_job", "release_job", "set_stock_cover"]  # no repairs
```

Each change is checked before it reaches the plant. One that would pass a limit is refused whole: nothing changes, Claude is told which limit it was, and the decision log records the refusal. Claude is told the limits beforehand. In the chat all your messages at one tick count together, and the count starts again with the next tick.

The limits cap moving, holding and releasing a job, repairs and stock covers. They don't cap dropping a lock or the autopilot, nor what you do yourself with a button or a command. The planner isn't limited either: it stands for a plant's existing control logic.

### Replaying an order history

A config can take its orders from a CSV file. This one replays the included sample on the small plant; save it as `configs/small_replay.toml`:

```toml
extends = "small.toml"
name = "small_replay"
trained_planner = "small"  # the same machines and products, so the small plant's policy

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
- The plant can't run past the file's last tick. The autopilot stops there, and the evaluation refuses a longer run before it starts.

`configs/orders/sample_week.csv` is a synthetic week for the small plant: 508 orders over 168 ticks. No company's records are in it. `python scripts/make_sample_orders.py` writes it again, byte for byte.
