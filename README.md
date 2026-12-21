# Digital Factory

**Digital Factory** is the autonomous control loop of a digital twin for a manufacturing plant. An AI agent observes the plant's state (stock, cash, machine health and the demand forecast), decides what to produce and when to repair, and applies those decisions itself, once per decision cycle.

Today the loop runs against an **emulated plant**: a simulated factory that stands in for a physical one. It becomes a digital twin when a real plant's data feeds it and its decisions are written back to that plant. [From emulated plant to digital twin](#from-emulated-plant-to-digital-twin) describes that path.

## Features

- **Control logic**: Claude (Opus 5.5 by default) through LangChain, running as a LangGraph tool-calling loop. It acts as the plant's operational policy: what to produce, when to repair, which shift to run.
- **Emulated plant**: A Python simulation of a factory (the state engine), with machines of limited capacity, sales limited by each hour's demand, unsold stock, and running costs every tick. It enforces the plant's hard constraints (cash, machine capacity, machine health): a decision the plant couldn't carry out is refused, not applied.
- **Plant configs**: Each plant is a TOML file in `configs/`: its products, machines, costs, demand and, optionally, limits on the agent's actions. Its numbers drive the simulation and are written into what the agent is told (the system instruction and the tool descriptions). `configs/simple.toml`, one line making one product, is the default; `--config` or `DIGITAL_FACTORY_CONFIG` picks another.
- **The complex plant**: `configs/complex.toml`, of no particular industry: three machines, two products, changeovers and random breakdowns. See [The complex plant](#the-complex-plant).
- **Demand profile**: Market demand and prices follow a daily cycle, with noise; the agent sees a forecast of the coming ticks (8 on the simple plant, 10 on the complex one). A seed fixes every random draw: the same seed gives the same demand, prices and breakdown draws, however often anyone reads the forecast, so the agent and every rule face the same market.
- **Demand replay**: Instead of the daily cycle, demand and prices can be replayed from a CSV file, where a plant's own demand data would connect. A synthetic sample week is included. See [Replaying demand from a file](#replaying-demand-from-a-file).
- **State feed and write-back path**: The agent reaches the plant only through 8 tools. Three read its state (status, financials, forecast), four send control signals (start or cancel a job, repair the machine, change shift), and one records a request it can't carry out.
- **Closed-loop control (autopilot)**: Claude runs the factory on its own, one decision cycle per tick, for a set number of ticks, and leaves a one-sentence note each tick, which the decision log keeps. The run ends early and control returns to you if you stop it, or once the factory can do nothing more (nothing in stock, no job that can still finish, and too little cash to start a job or repair a machine; a broken-down machine's jobs can't finish until it is repaired).
- **Fallback**: When a turn of the autopilot fails (the API is overloaded, say) or Claude refuses it, a benchmark rule stands in for the plant's existing control logic and runs that tick, so the plant keeps going: the rule decides on the plant as the failed turn left it, its actions are applied, and both the failed turn and the rule's decision go into the decision log. Claude's next message says how many ticks the rule ran. After three fallback ticks in a row the run stops. The rule is `match_forecast` unless the command line's `--fallback` names another, or `none` to stop the run at the first failed turn instead. The evaluation harness uses `match_forecast` and records each run's fallback ticks.
- **Write-back limits**: A config's optional `[limits]` table caps the agent's write-back path: units started and money spent per tick, and which kinds of action it may send. An action over a limit is refused before it reaches the plant, and the decision log records the refusal. The benchmark rules and the fallback are not limited. See [Write-back limits](#write-back-limits).
- **Supervised mode (chat)**: A person directs the agent turn by turn: asks for specific actions, questions its decisions, or overrides them. This is the mode for demonstrations, testing and oversight.
- **Benchmark policies**: Three fixed rules decide from the same state and forecast as the agent: `idle` never acts, `max_production` keeps every machine as full as the cash allows, and `match_forecast` starts what the forecast says will sell. They stand in for a plant's existing control logic: the agent is measured against them, and they serve as the driver in shadow mode and as the fallback.
- **Shadow mode**: A benchmark rule runs the plant while the agent decides every tick on a copy of it. The agent's actions are recorded, never applied, and its decisions are compared with the rule's: how often both started the same units, how far apart they were, and the largest disagreements, with the agent's notes.
- **Decision log**: Every decision, the agent's or a rule's, is a row in the plant's SQLite file: the tick, who decided, the mode (supervised, closed-loop, shadow or fallback), the message that started the turn, the state and forecast seen, the read tools called, each action with the plant's answer, and the note. It is a record to inspect and evaluate, not a saved conversation.
- **Operational metrics**: Profit, met demand, line utilization, throughput, average stock, repairs, downtime and changeovers, for the whole plant and per product and machine, computed from a run's history and decision log. The chat UI's sidebar shows the session's so far.
- **Evaluation harness**: Runs the agent and the benchmark policies on the same plant config and seeds, stores each run with its metrics and cost, and skips a run already stored. Runs on Claude are billed: they need `--paid`, and a budget guard keeps a ledger of their spend and refuses to pass a $50 ceiling. Its `report` command writes the [evaluation report](docs/evaluation.md) from the stored runs alone. See [Evaluation results](#evaluation-results) and [the harness's commands](#evaluation-harness).
- **Persistent Memory**: Factory state, job history and the decision log are written to a local SQLite database (`factory.db`), with the run's seed, plant config and start time. Conversations are not stored there. A `factory.db` written by an older version is kept: it is renamed to `factory.db.bak-<version>` and a new file is started.
- **Session Memory**: Each session's conversation is checkpointed by LangGraph, so the agent remembers earlier turns (in memory, for the life of the process).
- **Long Sessions**: Every request resends the whole conversation, so the agent uses prompt caching (the repeated part is read from Anthropic's cache at a fraction of the price) and server-side compaction (once a request reaches 150,000 input tokens, Claude summarizes the earlier conversation and continues from the summary). Token and cache figures for each request are logged.

## The control loop

```
START -> agent -> tools -> agent -> ... -> advance_clock -> END
```

The `agent` node sends the conversation to Claude together with the 8 factory tools. If Claude answers with tool calls, the `tools` node runs them against the emulated plant and hands the results back; when Claude answers with plain text, the turn ends and that text is the reply.

Before the turn ends, the `advance_clock` node moves the simulation on by one tick (about one hour). So every turn is one decision cycle, and every message you send is one tick of factory time: a job started now finishes five messages later, and its units then sell as demand allows. A turn that fails, or that Claude refuses, ends without moving the clock; on autopilot the fallback rule then runs that tick.

In closed-loop control (the autopilot), each tick is a turn started by a standing message such as "Autopilot (3 of 10): manage the factory for this tick." The system instruction tells Claude what such a turn asks for: check the status and the forecast, act (or wait), and leave a one-sentence note of what it did and why. Each note goes into the decision log, with the state the agent saw and what it did. The autopilot's turns go into the same conversation as yours, so you can ask about them afterwards.

A stop never cuts a turn short. It takes effect once the current tick is over, because a turn stopped between a tool call and its result would leave the conversation in a state the API rejects.

## The emulated plant's rules

A plant is defined by a TOML file. `configs/simple.toml` is the plant below, the default; its numbers reach both the simulation and what the agent is told: the system instruction and the tool descriptions are written from the config.

| | |
|---|---|
| Starting cash | $5,000 |
| Materials | $50 per unit, paid when a job starts |
| Production | A job's units are finished 5 ticks after it starts (the cycle time). The line holds at most 30 units in production at once (its capacity). |
| Sales | Each tick, buyers take up to that tick's demand (about 1 to 7 units) from stock at that tick's price (about $125 to $175). Demand and price rise and fall together over a 24-tick day. Demand the stock can't meet is lost. |
| Running costs | $300 per tick for wages, power and rent, busy or idle; cash can go below zero |
| Storage | $2 per unsold unit per tick |
| Machine | Each unit started wears it by 1 health point (1.6 on the night shift). A repair costs $200 and restores it to 100%. |

These numbers make the sensible strategy a modest one. In runs of the fixed-rule benchmark policies on seeds 0 to 19 (72 ticks, or three days, each), producing to match the forecast demand earned $946 on average (from $189 to $1,792, every run in profit), under 3% of its sales. Producing as much as possible lost $5,751 on average to unsold stock, and an idle factory loses $7,200 a day. The [evaluation report](docs/evaluation.md) lists these figures, and the evaluation harness reproduces them:

```bash
python -m digital_factory.v1.evaluation run --config configs/simple.toml --who rules --seeds 0-19 --ticks 72
```

### The complex plant

`configs/complex.toml` is a harder plant, of no particular industry: three machines, two products and random breakdowns.

| | |
|---|---|
| Starting cash | $8,000 |
| Product A | $40 of materials per unit, finished 4 ticks after its job starts, $2 storage per unsold unit per tick. Demand about 1 to 9 units per tick, at about $91 to $129. |
| Product B | $120 of materials per unit, finished 7 ticks after its job starts, $5 storage per unsold unit per tick. Demand about 0 to 4 units per tick, at about $280 to $380. |
| Market | Both follow a 24-tick day, half a day apart: B sells best when A sells least. The agent sees a 10-tick forecast. |
| Machines | M2 makes only A and holds 12 units in production; M3 makes only B and holds 12. M1 makes both and holds 16, but a job of the other product than its last job takes 2 ticks longer (a changeover). |
| Running costs | $500 per tick, busy or idle |
| Wear and breakdowns | Each unit started wears its machine by 1 health point (1.5 on M3), more on the night shift. Below 60 health a machine may break down at the start of a tick, the likelier the lower its health, up to a 25% chance at 0. A broken-down machine's jobs are paused until it is repaired, which costs $250 for M1, $200 for M2 and $300 for M3 and restores it to 100%. |

The benchmark policies send each product's units to the machines that make it, first those that need no changeover, so M1 changes over only when a product doesn't fit elsewhere, and they repair a broken-down machine at once. On seeds 0 to 19 (72 ticks each), producing to match the forecast demand earned $4,251 on average (from $1,331 to $5,598, every run in profit), 6.4% of its sales, and met 76% of the demand. It loses sales to breakdowns, to the delay of M1's changeovers, and to forecast errors, since it keeps no stock in reserve. Producing as much as possible lost $7,189 on average to unsold stock of A, and an idle factory loses $12,000 a day. To reproduce the figures, and to run the agent on this plant:

```bash
python -m digital_factory.v1.evaluation run --config configs/complex.toml --who rules --seeds 0-19 --ticks 72
python -m digital_factory --config configs/complex.toml
```

For the chat UI, set `DIGITAL_FACTORY_CONFIG=configs/complex.toml`.

### Write-back limits

A config's optional `[limits]` table caps the agent's write-back path, as a first step towards limited write-back. Each limit is optional:

```toml
[limits]
max_units_started_per_tick = 8  # units started per tick, across all jobs
max_spend_per_tick = 1000.0  # $ per tick for job materials and repairs
allowed_actions = ["start_job", "repair_machine"]  # the kinds of action the agent may send
```

The agent's tools check each action against the limits before it reaches the plant. Only actions the plant accepted count toward a tick's limits, and an action that would pass one is refused whole: the plant is unchanged, and the agent reads a message that starts with "Refused by the write-back limits" and names the limit. The decision log records it as refused. The system instruction tells the agent the limits. They bind only the agent: the benchmark rules, the driver in shadow mode and the fallback stand for the plant's existing control logic and are not limited.

`configs/limited.toml` is the complex plant with the limits above. A config can start with `extends = "<file>"`, a path relative to it: it then takes every top-level key of that file, and each key it sets itself (a whole table, or all of a list of tables) replaces that file's. Only one level is allowed. Give it its own `name`, since the evaluation harness names a run's folder after it.

```bash
python -m digital_factory --config configs/limited.toml
```

## Replaying demand from a file

Instead of the synthetic daily cycle, a plant can replay demand and prices from a CSV file. This is where a plant's own demand data would connect. Set the config's `[demand]` table to:

```toml
[demand]
source = "csv"
path = "demand/sample_week.csv"  # relative to the config file
forecast_noise = { demand = 1, price = 5.0 }
```

The file has the columns `tick,product,demand,price` and one row per product for every tick from 1 to its last. Each tick's demand and price are exactly the file's. The forecast is the file's coming rows, each off by up to `forecast_noise` either way (units and dollars), drawn from the plant's seed. Each product still needs its `[products.demand]` table: its `base_price` is the typical price that the financials report. A plant can't run past the file's last tick, and a run longer than the file fails at start, with a message that says so.

`configs/demand/sample_week.csv` is a synthetic week, 168 ticks for the simple plant's `unit`: its daily cycle, half the demand on the last two days, and a spike of demand at ticks 79 to 81. The data is made up; no company's records are in it. `scripts/make_sample_demand.py` wrote it from a fixed seed, and running the script again reproduces it byte for byte:

```bash
python scripts/make_sample_demand.py
```

## Evaluation results

The [evaluation report](docs/evaluation.md) measures the agent against the benchmark policies on both plants, 72 ticks a run. In short, with the report's figures rounded:

- On seeds 0-2, the agent (Claude Opus 5.5) in closed-loop control averaged $2,096 profit on the simple plant and $7,605 on the complex plant, against $924 and $4,686 for the best rule, `match_forecast`, on the same seeds. It made more profit than every rule on each seed.
- `max_production` met more demand than the agent on the simple plant (92.5% against 83.7%) but lost money.
- In shadow mode beside `match_forecast` on the complex plant, the agent started the same units as the rule on 0 to 3% of ticks. Its jobs are never applied, so they never fill its copy of the plant; outcomes are compared in the closed-loop runs.
- The 9 runs on Claude Opus 5.5 cost $23.66, about $0.02 to $0.06 a decision.
- Three seeds give a rough comparison, not a statistically strong one, and every run was on the emulated plant, whose rules are invented.

`python -m digital_factory.v1.evaluation report` writes the report from the stored runs alone; [Evaluation harness](#evaluation-harness) has the commands that make them.

## From emulated plant to digital twin

In the strict sense, a digital twin exchanges data with a physical system in both directions: the plant's state flows in and the twin's decisions flow back. This project has the control loop, and a simulation where the plant will be. The path from here:

| Stage | The plant | The agent's decisions |
|---|---|---|
| 1. Emulated plant (today) | Simulated by the state engine | Applied to the simulation |
| 2. Shadow mode | A real plant's data, read-only | Logged and compared with what the plant actually did; nothing is written back |
| 3. Limited write-back | A real plant | Applied to part of the plant, within write-back limits, with a fallback to its existing control logic |
| 4. Full closed loop | A real plant | Applied continuously |

The project is at stage 1, and the mechanics of stages 2 and 3 already run against the emulated plant:

- Shadow mode runs against the emulated plant, with a benchmark rule standing in for a plant's existing control logic: the rule runs the plant, and the agent's decisions are recorded beside the rule's and compared. Running it on a real plant's data, read-only, is the next step.
- Stage 3's safeguards exist too: the write-back limits cap what the agent may send each tick, and the fallback hands a tick to a rule when the agent's turn fails. So far they act only on the emulated plant.
- The emulated plant's rules are invented. Stage 2 starts by rebuilding it from a real plant's demand, equipment specifications, layout and operating policy. The agent and its tool interface are the part that carries over.
- Nothing here has been validated against a real plant. The tests verify that the system follows its own rules.
- The emulated plant stays useful after stage 1, as the safe test environment for the write-back path and for what-if analysis.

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

4.  **Set up your Claude credentials**:
    Sign in with the Anthropic CLI (`ant auth login`), or export an API key from the [Claude Console](https://platform.claude.com/):
    ```bash
    export ANTHROPIC_API_KEY="your_api_key_here"
    ```

5.  **(Optional) Choose a different Claude model**:
    ```bash
    export DIGITAL_FACTORY_MODEL="claude-sonnet-5-5"
    ```

## Usage

The chat UI and the command line call Claude on every turn, so they are billed to your Claude account, like any use of the API. The budget guard covers only the evaluation harness's paid runs.

### Chat UI

```bash
streamlit run app.py
```

This opens a chat page in your browser, in supervised mode. Claude's replies stream in as they are written, and each tool call it makes (starting a job, checking the forecast, repairing the machine) appears as a step you can expand to see its input and result. The sidebar shows the factory after every turn: tick, shift, cash, unsold stock, what the last tick sold and cost, machine health, the jobs in production, the session's operational metrics so far (met demand, line utilization and throughput), and a chart of cash over time. Its small print shows the model and the plant's seed.

To switch to closed-loop control, set **Ticks to run** under **Autopilot** in the sidebar (up to 50) and click **Start autopilot**. The ticks run one after another and show up in the chat as they happen; **Stop** ends the run once the current tick is over. Every tick is a billed Claude turn, much like a message you send. A tick whose turn failed is run by the fallback rule `match_forecast`, shown in the chat as a step of its own.

Each browser tab gets its own emulated plant and conversation; **New session** in the sidebar starts over, with a new seed. To run another plant config, name its file in `DIGITAL_FACTORY_CONFIG` (default `configs/simple.toml`).

### Command line

```bash
python -m digital_factory
```

Interact with the agent in the terminal. Type `autopilot 10` at the prompt to let it run the factory closed-loop for 10 ticks, or start with the autopilot:

```bash
python -m digital_factory --autopilot 10
```

The banner prints the plant's seed, a new random one each time. To face the same demand and prices again, pass it back:

```bash
python -m digital_factory --seed 42
```

The options, which `python -m digital_factory --help` lists:

- `--autopilot TICKS`: start with this many ticks of closed-loop control, then the prompt.
- `--seed N`: the plant's seed (default: a new random one).
- `--config PATH`: the plant config (default `configs/simple.toml`).
- `--fallback RULE`: the benchmark rule that runs a tick of the autopilot whose turn failed: `match_forecast` (the default), `max_production`, `idle`, or `none` to stop the autopilot at the first failed turn.

At the prompt, `autopilot N` runs N ticks of closed-loop control, `status` prints the plant's raw status line, and `exit` or `quit` ends the session. Ctrl+C stops the autopilot after the current tick (press it again to stop at once). The plant's history and the decision log go to `factory.db` in the working directory. In either interface you can also ask the agent to:
- "Start a job for 10 units"
- "Check factory status"
- "Get market forecast"
- "Analyze financials"

### Evaluation harness

```bash
python -m digital_factory.v1.evaluation run|shadow|report|budget [options]
```

Each command lists its options with `--help`. `run` and `shadow` share `--config PATH` (default `configs/simple.toml`), `--seeds` (ranges and lists such as `0-19` or `0-2,7`; default `0`), `--ticks` (default 72), `--model` (default `claude-opus-5-5`) and `--paid`. Each run is stored in its own folder, `runs/<config>__<who>__seed<k>/`, with the plant's history and decision log (`plant.db`) and its result and metrics (`result.json`), and a run whose `result.json` exists is skipped. The commands print a row per run.

Free, the benchmark policies: `--who rules` runs all three, or name one rule.

```bash
python -m digital_factory.v1.evaluation run --config configs/simple.toml --who rules --seeds 0-19 --ticks 72
```

**Paid**: these call Claude and are billed. They refuse to start without `--paid`. The budget guard checks each run against its $50.00 ceiling before the run starts, from the spend ledger `runs/ledger.jsonl` and an estimate of the run, and stops a run after a tick once another tick could take the spend past it.

```bash
# The agent in closed-loop control, with match_forecast as the fallback
python -m digital_factory.v1.evaluation run --config configs/complex.toml --who agent --seeds 0-2 --ticks 72 --model claude-opus-5-5 --paid
# The agent in shadow mode while the --driver rule (default match_forecast) runs the plant
python -m digital_factory.v1.evaluation shadow --config configs/complex.toml --driver match_forecast --seeds 0-2 --ticks 72 --model claude-opus-5-5 --paid
```

Free, the report and the budget:

```bash
python -m digital_factory.v1.evaluation report   # writes docs/evaluation.md from the runs in runs/
python -m digital_factory.v1.evaluation budget   # what paid runs have spent, what remains, and each model's estimate
```

`report` reads only the runs' `result.json` files (`--runs FOLDER` and `--out PATH` choose others), so the same runs give the same report.

## Components

The code is in the `digital_factory` package, in layers. Each imports only from those below it: `ui`, `evaluation`, `agent`, `policies`, `decision_log`, then `plant`, which imports none of them, so the emulated plant can be replaced by a real plant's data feed.

- `digital_factory/__main__.py`: The entry point of `python -m digital_factory`, the command line.
- `digital_factory/plant/interface.py`: The plant interface the agent, the rules and the UI use: snapshots, forecasts, actions and their results.
- `digital_factory/plant/config.py`: The plant's config: its products, machines, costs, demand source and write-back limits, read from a TOML file in `configs/`.
- `digital_factory/plant/demand.py`: Where demand comes from: the synthetic daily cycle, or a CSV file replayed tick by tick.
- `digital_factory/plant/rules_text.py`: The plant's rules in words, written from its config, for the system instruction.
- `digital_factory/plant/emulated.py`: The emulated plant: the factory simulation and its rules, time-stepped and fixed by a seed.
- `digital_factory/plant/history.py`: The plant's history: its state, sales and jobs per tick, per product and per machine, and the run's seed, in a SQLite file.
- `digital_factory/decision_log.py`: The decision log: one row per decision, in the plant's SQLite file.
- `digital_factory/policies/base.py`: What a benchmark rule is (a decision from a snapshot, the forecast and the config), and one tick of a rule running a plant.
- `digital_factory/policies/rules.py`: The benchmark rules `idle`, `max_production` and `match_forecast`.
- `digital_factory/agent/control.py`: The control logic: a LangGraph graph that drives Claude and the factory tools.
- `digital_factory/agent/tools.py`: The agent's state feed and write-back path: the interface between the agent and the plant, which enforces the write-back limits.
- `digital_factory/agent/autopilot.py`: Closed-loop control, one tick at a time, with the fallback to a benchmark rule.
- `digital_factory/agent/usage.py`: The tokens of each request to Claude, as the API reports them, for the budget guard.
- `digital_factory/agent/system_instruction.txt`: The agent's system prompt: its role, with the plant's rules filled in where it says `{rules}`.
- `digital_factory/evaluation/__main__.py`: The commands of `python -m digital_factory.v1.evaluation`: `run`, `shadow`, `report` and `budget`.
- `digital_factory/evaluation/harness.py`: The evaluation harness: one stored run of a rule or of the agent, in closed-loop control or shadow mode.
- `digital_factory/evaluation/runner.py`: A benchmark rule running a plant for a number of ticks.
- `digital_factory/evaluation/shadow.py`: Shadow mode: the agent decides on a copy of the plant while a rule runs it, and the comparison of their decisions.
- `digital_factory/evaluation/metrics.py`: A run's operational metrics, from its plant's SQLite file.
- `digital_factory/evaluation/budget.py`: The budget guard: prices, the spend ledger and the $50.00 ceiling for paid runs.
- `digital_factory/evaluation/report.py`: The evaluation report, written from the stored runs alone.
- `digital_factory/ui/chat.py`: The chat UI (Streamlit), for supervised mode and the autopilot.
- `digital_factory/ui/cli.py`: The command-line interface, run with `python -m digital_factory`.

Around it:

- `app.py`: A small launcher for the chat UI, for `streamlit run app.py`.
- `configs/simple.toml`: The simple plant's config, the default.
- `configs/complex.toml`: The complex plant's config: three machines, two products and random breakdowns.
- `configs/limited.toml`: The complex plant with write-back limits on the agent's actions.
- `configs/demand/sample_week.csv`: A synthetic week of demand to replay, written by `scripts/make_sample_demand.py`.
- `docs/evaluation.md`: The evaluation report, written by `python -m digital_factory.v1.evaluation report`.
- `docs/dev.md`: Developer notes: setup, the checks CI runs, the layout and the architecture rules.
- `tests/`: The tests, listed under [Tests](#tests).

## Tests

None of the tests need an API key or network access: Claude is replaced by a scripted stand-in, and nothing calls the Claude API.

```bash
python -m unittest discover -s tests -t .
```

The tests are in `tests/`:

- `tests/test_simulation.py`: The emulated plant, through its interface and the tools; seeds; and a check that what the agent is told states the config's numbers.
- `tests/test_history.py`: The plant's history and its schema version.
- `tests/test_config.py`: Plant configs in TOML, and the rules the agent is told.
- `tests/test_demand.py`: Demand replayed from a file, and the script that writes the sample week.
- `tests/test_machines.py`: A plant with several machines and products.
- `tests/test_breakdowns.py`: Random breakdowns.
- `tests/test_complex_plant.py`: The complex plant, run by the agent and by the rules.
- `tests/test_limits.py`: Write-back limits, and configs that extend another.
- `tests/test_decision_log.py`: The decision log: what the agent's turns leave in it, and its file.
- `tests/test_policies.py`: The benchmark rules and their runner.
- `tests/test_metrics.py`: The operational metrics, on a small hand-built history.
- `tests/test_agent.py`: The agent loop, offline, and what each request to a mocked Claude API carries.
- `tests/test_autopilot.py`: Closed-loop control with the fallback rule.
- `tests/test_shadow.py`: Shadow mode, and the comparison of the agent's decisions with the rule's.
- `tests/test_evaluation.py`: The evaluation harness and the budget guard's token accounting.
- `tests/test_report.py`: The evaluation report, from a small synthetic folder of runs.
- `tests/test_app.py`: The chat UI, run headless.
- `tests/test_main.py`: The command line and its autopilot.
