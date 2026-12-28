# Developer notes

How to set up a development copy of Digital Factory, run the checks that CI runs, and find your way around the code. For what the project does, see the [README](../README.md); for how to use it, see [Usage](usage.md).

## Setup

Use Python 3.13 in a virtual environment named `venv` at the repository root, and install both requirement files. Every dependency is pinned to an exact version.

```bash
python3.13 -m venv venv
venv/bin/pip install -r requirements.txt -r requirements-dev.txt
```

On Linux, install PyTorch's CPU build first: the default build brings gigabytes of GPU libraries that nothing here uses. It satisfies the pin in `requirements.txt`, and CI does the same.

```bash
venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)"
```

- `requirements.txt`: what the app needs (LangGraph, LangChain, Streamlit, Altair, pandas), and what a policy is trained and run with (Stable-Baselines3 and its companion sb3-contrib, Gymnasium, PyTorch, NumPy).
- `requirements-dev.txt`: the checking tools (ruff, import-linter).

Run Python through `venv/bin/python`, so the pinned versions are the ones in use. Messages to Claude, in the chat page and the command line, need Claude credentials, as the README describes. The checks and the tests don't.

## Checks

CI runs these on every push and pull request to `main` (`.github/workflows/ci.yml`). Run them locally before you push:

```bash
venv/bin/ruff check .
venv/bin/ruff format --check .
PYTHONPATH=. venv/bin/lint-imports
grep -rnE '^\s*(import random|from random)' digital_factory | grep -vE '^digital_factory/(plant|training)/'
venv/bin/python -m unittest discover -s tests -t .
```

- `ruff check` lints, and `ruff format --check` checks formatting. `venv/bin/ruff format .` fixes the formatting.
- `lint-imports` checks the import rules below.
- The `grep` must print nothing: only `digital_factory/plant/` and `digital_factory/training/` may import `random`.
- The tests replace Claude with a scripted chat model, so they need no credentials and make no paid calls. CI has no secrets and never calls the Claude API. Keep tests small: a few smoke tests for each change.

The settings for ruff and import-linter are in `pyproject.toml`. It holds tool settings only: the package isn't built or published.

## Layout

```
digital_factory/
  __init__.py
  __main__.py               python -m digital_factory: the command line
  decision_log.py           DecisionLog: one row per decider per tick, in the plant's SQLite file
  plant/
    interface.py            the plant as the control logic sees it: Plant, Action, ActionResult, Snapshot
    config.py               PlantConfig: the families of SKUs, machine groups, machines, costs and write-back limits, and load() from TOML (with extends)
    generate.py             generate: a plant config's TOML text from a handful of shape settings
    orders.py               OrderSource: SyntheticOrders (drawn from a seed) or CsvOrders (an order history replayed), and the forecast
    emulated.py             EmulatedPlant: the emulated plant, which runs tick by tick and is fixed by a seed
    history.py              History: the plant's ticks, orders and jobs, and what defines the run, in SQLite
    summary.py              summarize: the plant's state in a summary that doesn't grow with the SKUs
    rules_text.py           the plant's rules in words, written from its config, for the system instruction
  policies/
    base.py                 Planner, Plan and PlannerSettings; planner_tick: one tick of a planner's part
    registry.py             make_planner: a planner by its name; runnable_planners: those that can run a plant; default_planner: the one that does when nobody names one; and which ones Claude can review
    rl.py                   the RL planner: a policy, trained beforehand, makes the choices of sequence.py
    rl_network.py           JobPolicy: the policy's network, which scores each job to choose from
    policy_files.py         where the policies are, whether a plant has one, and whether it fits the code
    models/                 the policies the app loads: a .zip and a .json for each plant that has one
    loop.py                 ControlLoop: a planner runs a plant without Claude, plans around a person's changes, and runs on autopilot
    planners.py             the dispatch planners first_come, earliest_due and family_batch, and the steps every planner shares
    sequence.py             hand_set, which decides again every tick what each machine makes next, and the choices such a planner makes
    locks.py                Lock: a job a person placed, which every planner schedules the rest around, and the rules for keeping locks
  training/
    __main__.py             python -m digital_factory.training: train a policy for a plant
    train.py                train: PPO, the trials on the choosing seeds, and the policy file
    env.py                  GroupEnv: a machine group of the emulated plant as a Gymnasium environment
    person.py               asked_move: a scripted person who moves jobs, which are then locked
    seeds.py                the seeds a training uses, which can be asked for without loading PyTorch
  agent/
    claude.py               make_claude: the Claude model class through LangChain, its settings and the API's limits
    conversation.py         Conversation: a LangGraph loop around Claude, which calls tools; its turns as events. The review and the operator are two of them
    control.py              FactoryAgent: the control logic, Claude's review of the schedule, a turn for each tick
    tools.py                PlantTools: the review's state feed and write-back path, which enforces the write-back limits; ScheduleTools: the part the operator's tools share
    answers.py              the text of the tools' answers, each kept under a size limit
    operator.py             Operator: Claude in the chat, which answers and carries out what a person asks and takes no part in a tick
    operator_tools.py       OperatorTools: Claude's tools as the operator in the chat, on a ControlLoop: lookups, the autopilot, and changes the planner works around
    operator_answers.py     the text of the answers that only the operator reads
    autopilot.py            closed_loop_tick: one tick of closed-loop control, with the fallback to the planner's schedule
    usage.py                RequestUsage: the tokens of each request to Claude, as the API reports them
    system_instruction.txt  the review's system prompt; the plant's rules go where it says {rules}
    operator_instruction.txt  the operator's, in the same way
  evaluation/
    __main__.py             python -m digital_factory.evaluation run|shadow|chat|records|report|budget
    harness.py              run_planner_run, run_agent and run_agent_in_shadow: one run into runs/<config>__<who>__seed<k>/, skipped once done; what every paid run accounts for
    chat_check.py           run_chat: a check of the chat, twelve messages to the operator, and recheck, which judges a stored one again
    chat_script.py          the twelve messages, and how the names in them are picked from the plant's state
    chat_verdicts.py        verdict: whether Claude did what a message asked, and nothing else
    chat_figures.py         whether the figures in a reply are the plant's
    budget.py               the budget guard: prices, the spend ledger and the $125.00 ceiling for paid runs
    runner.py               run_planner: a planner runs a plant, its decisions in the decision log
    metrics.py              compute: a run's operational metrics, from its plant's SQLite file
    records.py              tick_records: each tick of a stored run as one object
    shadow.py               shadow mode: ShadowPlant, run_shadow (Claude reviews a copy while a planner runs the plant) and compare
    report.py               write_report: docs/evaluation.md, written from the runs' result.json files; its opening, its summary and its limits
    report_measured.py      its sections on what was measured and how to reproduce it
    report_planners.py      its sections on the planners: each plant, more seeds and longer runs, the stock sales lost
    report_training.py      its section on the RL planner's training, from the facts beside the policies
    report_chat.py          its section on the check of the chat
    report_review.py        its sections on Claude's review and on the costs
    report_runs.py          the stored runs as the report compares them, sorted into sets on the same seeds, and which it leaves out
    report_text.py          how the report writes numbers, seeds and tables
  ui/
    chat.py                 the Streamlit chat page: its session, the chat, and how the page is drawn again while the plant runs
    sidebar.py              the page's sidebar: the autopilot, the plant's totals and tables, and the locked and held jobs
    formatting.py           text and numbers as the page writes them
    worker.py               Worker: the one thread that runs a session's plant and has Claude answer, and what it publishes for the page
    cli.py                  the command line: a planner runs the plant, and a person steps it, sets the autopilot and talks to the operator
    review_cli.py           the command line of Claude's review (--review): supervised mode and closed-loop control
    session.py              what they start a session with: the plant's config, a new operator or review on a new plant, and its history
app.py                      launcher for the chat page: streamlit run app.py
configs/
  small.toml                the default plant: 20 SKUs, 4 machines; written by make_plant_config.py
  large.toml                5,000 SKUs, 20 machines; written by make_plant_config.py
  small_limited.toml        extends small.toml with write-back limits on Claude's changes
  large_no_stock.toml       large.toml with no stock kept
  orders/sample_week.csv    a synthetic week of orders to replay on the small plant
scripts/
  make_plant_config.py      writes a plant config from shape settings
  make_sample_orders.py     writes configs/orders/sample_week.csv, the same bytes every time
tests/                      unit tests (unittest), one file per area
docs/
  how-it-works.md           the control loop, the emulated plant's rules, what is stored, and scale
  usage.md                  every command and its options, and plant configs
  demo.md                   showing the app to a company
  dev.md                    these notes
  evaluation.md             the evaluation report, written by the report command: don't edit it by hand
pyproject.toml              ruff and import-linter settings
requirements.txt            app dependencies, exact pins
requirements-dev.txt        checking tools, exact pins
.github/workflows/ci.yml    CI
```

Data the app and the harness write is git-ignored: `factory.db` and its `factory.db.bak-*` backups, and `runs/`.

## Running

```bash
venv/bin/streamlit run app.py                     # the chat page; DIGITAL_FACTORY_CONFIG picks the plant config
venv/bin/python -m digital_factory --help         # the command line: --config, --seed, --planner, --autopilot, --review
venv/bin/python -m digital_factory.evaluation --help   # run, shadow, chat, records, report and budget
venv/bin/python -m digital_factory.training --help     # train a policy for a plant
```

Both call Claude only for a message; the command line's `--review` calls it on every tick. They write the plant's history and the decision log to `factory.db` in the working directory. Every session starts at tick 0 in that file and replaces rows only as it reaches them, so rows of an earlier session stay between its own; the chat page reads its metrics from a temporary file that holds its session's rows alone (`SessionHistory` in `ui/session.py`). A `factory.db` of an older schema version is renamed to `factory.db.bak-<version>` and a new one started; nothing deletes it. `DIGITAL_FACTORY_MODEL` picks the interactive model (default `claude-opus-5-5`).

## Runs, the ledger and the report

The evaluation harness (`evaluation/harness.py`, through the `run`, `shadow` and `chat` commands) keeps four things apart:

- **A run** is one decider on one plant config and seed, for a set number of ticks: a planner alone (`run --who planners` or a planner's name, free), Claude reviewing a planner's schedule in closed-loop control (`run --who agent --paid`), or the same in shadow mode beside that planner (`shadow --paid`). It is stored in `runs/<config>__<who>__seed<k>/`, where `<config>` is the config's `name` (not its file name) and `<who>` is `planner-<name>`, `agent-<model>-with-<planner>` or `shadow-<model>-vs-<planner>`. The folder of a planner's run of another length than 50 ticks ends in the length, as in `small__planner-rl__seed0__200ticks`. The folder holds `plant.db`, the plant's history and decision log, started fresh, and `result.json`: what was run, how far it got, its operational metrics, the commit measured and when the run finished, and for a run on Claude its tokens, cost, failed turns and how Claude changed the planner's schedule. A run whose `result.json` exists is skipped, even if its config file changed since, so delete its folder to measure it again. A run cut short by an exception or Ctrl+C writes no `result.json`, so it runs again next time, and that attempt first moves the leftover files into `interrupted-<n>/` in the run's folder.
- **A check of the chat** (`chat --paid`) is a run of another kind: a fixed conversation of twelve messages with Claude as the operator, on seed 0 after 20 ticks of autopilot. Code, not a model, decides whether each message passed: from what changed on the plant and, for some, from the reply's words. It is stored in `runs/<config>__chat-<model>__seed0/`, and its `result.json` keeps everything the verdicts rest on. So when a check itself proves wrong, correct it and use `chat --recheck`, which judges the stored conversation again for free.
- **The ledger**, `runs/ledger.jsonl`, has one line per paid run, however it ended: its tokens by type and its cost. The budget guard (`evaluation/budget.py`) reads it. Before a paid run starts, it refuses the run if the ledger's total plus the run's estimate would pass $125.00; the estimate is a fixed first guess for each model and kind of run (a review or a check of the chat) until a complete one is in the ledger (stage 1's lines, from the first version, don't count), then the largest cost per turn of such a run, times the run's turns, times 1.25. A turn is a tick of a review or a message of the chat. During the run, it refuses a request, and stops the run after a turn, once another could take the spend past the ceiling. `budget` prints what is spent, what remains and each model's estimate. A paid run whose process is killed leaves `runs/open-run.json`, and no other paid run starts until `budget --settle` enters it in the ledger. Deleting a run's folder doesn't take its cost out of the ledger.
- **The report**, `docs/evaluation.md`, is written by `report` from the `result.json` files in `runs/` (`--runs` and `--out` choose other paths) and the facts beside the RL planner's policies. It takes only runs that can be compared: complete ones of 50 ticks or more by the planners, sorted into sets in which every planner ran the same seeds for the same number of ticks, paid checks of the chat, and of Claude's review only paid runs of 50 ticks in closed-loop control on the default model and planner. A set needs `rl`, `hand_set` and `family_batch`. It names the runs it leaves out. It reads no ledger and no clock, so the same files give the same report, and every number in it is computed: costs are the reported runs' own, not the ledger's total. It is committed; `runs/` is not. To change it, change the `evaluation/report*.py` modules or the runs, then run `report` again. After a training, make the RL planner's runs again first: the report describes the policies that are in the repository.

Tests run the harness on the scripted model in temporary folders, so they make no paid calls and never add to the ledger.

## Training and policy files

The RL planner (`policies/rl.py`) plans every tick as `hand_set` does, except that a policy chooses which waiting job a free machine makes next. A policy is a small network trained for one plant with PPO (`MaskablePPO` from sb3-contrib) in the emulated plant. Training is a command of its own, free and offline. When the planner runs, its policy is fixed. The small and the large plant have one.

```bash
venv/bin/python -m digital_factory.training --config configs/small.toml
```

- **What it does.** Two starts, one after the other, each on six processes. A step is one choice, and an episode is 100 ticks of one machine group. At the beginning, every 50,000 steps and at the end, the policy as it is runs the whole plant for 100 ticks on the choosing seeds, which training never uses, beside `family_batch`; the command prints the gain, and the best policy of the two starts is written. The trial at the beginning shows what an untrained network does and is never the one kept: only trained policies are published, and a test checks each one in the repository. `training/env.py` explains the reward, and `--help` lists the settings.
- **Settings that depend on the plant.** A plant with up to 10 machines gets 400,000 steps a start and 40 choosing seeds, a larger one 800,000 and 12. `--steps` and `--choosing-seeds` set others.
- **Seeds.** The choosing seeds start at 50000. The training's order sets start at 1000000 for `--seed 0` and at 2000000 for `--seed 1`, 80 for each process. Keep any seed you test a policy on out of both. The length is counted in steps, so the same command gives the same policy on the same machine. Another processor may round differently, so no test compares the planner's profit with a stored figure.
- **The files.** `policies/models/<name>.zip` holds the policy in Stable-Baselines3's format, without the state of the training. `<name>.json` beside it holds the features it was trained on, the settings, the trials, the package versions and the command. `<name>` is the config's `name`, or its optional top-level key `trained_planner`, with which plants that differ only in their limits share a policy. `--out` writes elsewhere.
- **A policy fits one version of the features.** The planner refuses one that was trained on other features than those in `policies/sequence.py`, and names the command that trains it again.
- **Only load policy files you trust.** A Stable-Baselines3 file can run code when it is loaded, for example with `MaskablePPO.load`. The app loads only the ones in its own folder, `policies/models/`, and reads nothing but the weights from them. Don't add a policy file from elsewhere: train it.

## Architecture rules

Seven rules keep the code easy to change, and the large plant cheap and quick to run. CI checks what a tool or a test can check.

1. **Imports go downward only:** `ui` > `evaluation` > `agent` > `training` > `policies` > `decision_log` > `plant`, and `plant/` imports none of the others, so the emulated plant can be replaced by a real data feed. `agent/` doesn't import `training/` either, so the control logic doesn't depend on it (import-linter).
2. **The agent and the planners see only the plant interface:** `agent/` and `policies/` use `plant/interface.py`, `plant/config.py` and `plant/summary.py`, never `plant/emulated.py` or `plant/history.py`, so the same control logic and planners run against any plant. `training/` may use the emulated plant (import-linter).
3. **Claude and LangChain stay in `agent/`, and the learning packages in `training/` and the RL planner:** `anthropic`, `langchain_core`, `langchain_anthropic` and `langgraph` are imported only in `agent/`; `stable_baselines3`, `sb3_contrib`, `gymnasium` and `torch` only in `training/`, `policies/rl.py` and `policies/rl_network.py`, which `policies/registry.py` imports only when an RL planner is asked for. So the plant and the planners run offline and free, and the app starts quickly on the other planners (import-linter and `tests/test_training.py`).
4. **Random numbers come only from `random.Random` instances created in `plant/` or `training/`, seeded with a string,** and while a policy is trained from Stable-Baselines3 with a fixed seed. Planning draws none. The module-level functions of `random` are banned everywhere, so every decider faces the same orders and a training can be repeated (ruff `TID251` and the `grep` above).
5. **Functions stay small and honest:** complexity at most 10, at most 6 arguments, no blind or silent `except`, and type hints on public functions; the only deliberate `except Exception` are where `agent/conversation.py` turns any failure of a turn into an event, and `agent/control.py` into a reply, each marked `# noqa: BLE001` with a comment, and where `ui/cli.py` and `ui/review_cli.py` end the command, and `ui/worker.py`'s thread ends and keeps the message for the page, on a failure of the planner or the plant (ruff).
6. **Nothing Claude is sent grows with the number of SKUs:** on `configs/large.toml`, with its 5,000 SKUs, the system instruction and the tool descriptions together stay under 16,000 characters, for the review and for the operator, each tool answer under 6,000 (`agent/answers.py` cuts longer ones and says how to narrow the search), and the summary of the state that the decision log stores under 20,000 (`tests/test_agent.py`, `test_operator.py`, `test_tools.py`, `test_operator_tools.py` and `test_summary.py`).
7. **A tick's work grows with the orders, jobs and machines in play, never with the square of anything:** three ticks of the large plant, with their history, take under 15 seconds (`tests/test_large_plant.py`).

`tests/` is exempt from rule 5's size and type-hint checks, and tests may import anything, including `plant/emulated.py` and LangChain.
