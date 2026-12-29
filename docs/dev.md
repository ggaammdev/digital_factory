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

Run Python through `venv/bin/python`, so the pinned versions are the ones in use. Only what calls Claude needs credentials, as the README describes. The checks and the tests don't.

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
- The tests replace Claude with a scripted chat model (`ScriptedChatModel` in `tests/test_agent.py`), so they need no credentials and make no paid calls. CI has no secrets and never calls the Claude API. Keep tests small: a few smoke tests for each change.

The settings for ruff and import-linter are in `pyproject.toml`. It holds tool settings only: the package isn't built or published.

## Layout

```
digital_factory/
  __init__.py
  __main__.py               python -m digital_factory: the command line
  decision_log.py           DecisionLog: one row per decider per tick, in the plant's SQLite file
  plant/
    interface.py            the plant as the control logic sees it: Plant, Action, ActionResult, Snapshot
    config.py               PlantConfig: the families of SKUs, machine groups, machines, costs and write-back limits; load() reads it from TOML
    generate.py             generate: a plant config's TOML text from a handful of shape settings
    orders.py               OrderSource: SyntheticOrders (drawn from a seed) or CsvOrders (an order history replayed), and the forecast
    emulated.py             EmulatedPlant: the emulated plant, which runs tick by tick and is fixed by a seed
    history.py              History: the plant's ticks, orders and jobs, and what defines the run, in SQLite
    summary.py              summarize: the plant's state in a summary that doesn't grow with the SKUs
    rules_text.py           the plant's rules in words, written from its config, for the system instruction
  policies/
    base.py                 Planner, Plan and PlannerSettings (stock covers and locks); planner_tick: one tick of a planner's part
    registry.py             the planners by name: which can run a plant, which one does by default, and which ones Claude can review
    rl.py                   the RL planner: a policy, trained beforehand, makes the choices of sequence.py
    rl_network.py           JobPolicy: the policy's network, which scores each job to choose from
    policy_files.py         where the policies are, whether a plant has one, and whether it fits the code
    models/                 the policies the app loads: small and large, a .zip and a .json each
    loop.py                 ControlLoop: a planner runs a plant, a tick at a time or on autopilot, and plans around a person's changes. No Claude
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
    conversation.py         Conversation: a LangGraph loop around Claude, which calls tools; its turns as events. The operator and the review are two of them
    operator.py             Operator: Claude in the chat, which answers and carries out what a person asks and takes no part in a tick
    operator_tools.py       OperatorTools: the operator's tools, on a ControlLoop: lookups, the autopilot, and changes the planner works around
    operator_answers.py     the text of the answers that only the operator reads
    operator_instruction.txt  the operator's system prompt; the plant's rules go where it says {rules}
    control.py              FactoryAgent: Claude's review of the schedule, a turn for each tick
    autopilot.py            closed_loop_tick: one tick of the review on autopilot, with the fallback to the planner's schedule
    tools.py                ScheduleTools: the lookups and changes that both share, and the write-back limits; PlantTools: the review's tools
    answers.py              the text of the tools' answers, each kept under a size limit
    system_instruction.txt  the review's system prompt, in the same way
    usage.py                RequestUsage: the tokens of each request to Claude, as the API reports them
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
    report_stock.py         its section on the stock cover: what each one brings, which was chosen and how, and the planners at it
    report_training.py      its section on the RL planner's training, from the facts beside the policies
    report_chat.py          its section on the check of the chat
    report_review.py        its sections on Claude's review and on the costs
    report_runs.py          the stored runs as the report compares them, sorted into sets on the same seeds, and which it leaves out
    report_text.py          how the report writes numbers, seeds and tables
  ui/
    chat.py                 the Streamlit chat page: its session, the chat, and how the page is drawn again while the plant runs
    sidebar.py              the page's sidebar: the autopilot, the plant's totals and tables, and the locked and held jobs
    formatting.py           text and numbers as the page and the command line write them
    worker.py               Worker: the one thread that runs a session's plant and has Claude answer, and what it publishes for the page
    cli.py                  the command line: a planner runs the plant, and a person steps it, sets the autopilot and talks to the operator
    review_cli.py           the command line of Claude's review (--review): supervised mode and closed-loop control
    session.py              what they start a session with: the plant's config, a new operator or review on a new plant, and its history
app.py                      launcher for the chat page: streamlit run app.py
configs/
  small.toml                20 SKUs, 4 machines; written by make_plant_config.py. The default of the evaluation and the training
  large.toml                5,000 SKUs, 20 machines; written by make_plant_config.py
  small_cover18.toml        small.toml with a stock cover of 18 ticks instead of 6. The default of the chat page and the command line
  large_cover18.toml        large.toml with a stock cover of 18 ticks instead of 6
  small_limited.toml        small.toml with write-back limits on Claude's changes
  large_no_stock.toml       large.toml with no stock kept
  orders/sample_week.csv    a synthetic week of orders to replay on the small plant
scripts/
  make_plant_config.py      writes a plant config from shape settings
  make_sample_orders.py     writes configs/orders/sample_week.csv, the same bytes every time
tests/                      unit tests (unittest), one file per area; test_fingerprints.py pins what mustn't change
docs/
  how-it-works.md           the control loop, the planners, Claude's tools, the emulated plant's rules, what is stored, and scale
  usage.md                  every command and its options, and plant configs
  demo.md                   showing the app to a company
  dev.md                    these notes
  evaluation.md             the evaluation report, written by the report command: don't edit it by hand
README.md                   the front page
pyproject.toml              ruff and import-linter settings
requirements.txt            app dependencies, exact pins
requirements-dev.txt        checking tools, exact pins
.github/workflows/ci.yml    CI
```

Data the app and the harness write is git-ignored: `factory.db` and its `factory.db.bak-*` backups, and `runs/`.

## Running

```bash
venv/bin/streamlit run app.py                          # the chat page
venv/bin/python -m digital_factory --help              # the command line
venv/bin/python -m digital_factory.evaluation --help   # run, shadow, chat, records, report and budget
venv/bin/python -m digital_factory.training --help     # train a policy for a plant
```

[Usage](usage.md) describes them. The first two write to `factory.db` in the working directory. Every session starts at tick 0 in that file and replaces rows only as it reaches them, so rows of an earlier session stay between its own. The chat page therefore reads its metrics from a temporary file that holds its session's rows alone (`SessionHistory` in `ui/session.py`). Nothing deletes a `factory.db` of an older schema version: it is renamed.

In the chat page one thread owns the `ControlLoop`, its plant and the operator (`ui/worker.py`). The page only asks it for things, and draws what it publishes.

## Runs, the ledger and the report

The evaluation harness (`evaluation/harness.py`) keeps four things apart:

- **A run** is one decider on one plant config and seed, for a set number of ticks: a planner alone (free), Claude reviewing a planner's schedule, or the same in shadow mode.
  - Its folder is `runs/<config>__<who>__seed<k>/`. `<config>` is the config's `name`, not its file name, and `<who>` is `planner-<name>`, `agent-<model>-with-<planner>` or `shadow-<model>-vs-<planner>`. A planner's run of another length than 50 ticks ends in its length, as in `small__planner-rl__seed0__200ticks`.
  - `plant.db` holds the plant's history and the decision log. `result.json` holds what was run, how far it got, its operational metrics, the commit measured and when it finished, and for a run on Claude its tokens, cost, failed turns and changes.
  - A run whose `result.json` exists is skipped, even if its config file or its policy changed since. Delete its folder to measure it again. A run that was cut short has no `result.json` and runs again next time; its files are first moved into `interrupted-<n>/`.
- **A check of the chat** (`chat --paid`) is a run of another kind: twelve fixed messages to the operator, on seed 0 after 20 ticks of autopilot, in `runs/<config>__chat-<model>__seed0/`. Code, not a model, decides whether each message passed. The `result.json` keeps everything the verdicts rest on, so when a check itself proves wrong, correct it and use `chat --recheck`, which judges the stored conversation again for free.
- **The ledger**, `runs/ledger.jsonl`, has one line per paid run, however it ended: its tokens by type and its cost. Deleting a run's folder doesn't take its cost out. The budget guard (`evaluation/budget.py`) reads it:
  - Before a paid run, it refuses the run if the ledger's total plus the run's estimate would pass $125.00. The estimate is the largest cost per turn of a complete run of that kind on that model, times the run's turns, times 1.25, or a fixed first guess until there is one. A turn is a tick of a review or a message of the chat.
  - During the run, it refuses a request, and stops the run after a turn, once another could pass the ceiling.
  - A paid run whose process is killed leaves `runs/open-run.json`. No other paid run starts until `budget --settle` enters it in the ledger.
- **The report**, `docs/evaluation.md`, is computed by `report` from the `result.json` files and the facts beside the RL planner's policies. It reads no ledger and no clock, so the same files give the same report. It takes only runs that can be compared, and names those it leaves out. It is committed; `runs/` is not. To change it, change the `evaluation/report*.py` modules or the runs, then run `report` again. After a training, make the RL planner's runs again first: the report describes the policies that are in the repository.

Tests run the harness on the scripted model in temporary folders, so they never add to the ledger.

## Training and policy files

The RL planner (`policies/rl.py`) plans every tick as `hand_set` does, except that a policy chooses which waiting job a free machine makes next. A policy is a small network trained for one plant with PPO (`MaskablePPO` from sb3-contrib) in the emulated plant. When the planner runs, its policy is fixed.

```bash
venv/bin/python -m digital_factory.training --config configs/small.toml
```

- **Two starts,** one after the other, each on six processes. A step is one choice, and an episode is 100 ticks of one machine group. `training/env.py` explains the reward and the episodes in which a scripted person locks jobs, and `--help` lists the settings.
- **Trials.** At the beginning, every 50,000 steps and at the end, the policy as it is runs the whole plant for 100 ticks on the choosing seeds, beside `family_batch`. The best policy of the two starts is written. The trial at the beginning shows what an untrained network does and is never the one kept: only trained policies are published, and a test checks each one in the repository.
- **Settings that depend on the plant.** A plant with up to 10 machines gets 400,000 steps a start and 40 choosing seeds, a larger one 800,000 and 12. `--steps` and `--choosing-seeds` set others.
- **Seeds.** The choosing seeds start at 50000. The training's order sets start at 1000000 for `--seed 0` and at 2000000 for `--seed 1`, 80 for each process. Keep any seed you test a policy on out of both.
- **Repeating it.** The length is counted in steps, so the same command gives the same policy on the same machine. Another processor may round differently, so no test compares the planner's profit with a stored figure.
- **The files.** `policies/models/<name>.zip` holds the policy in Stable-Baselines3's format, without the state of the training. `<name>.json` beside it holds the features it was trained on, the settings, the trials, the package versions and the command. `<name>` is the config's `name`, or its optional top-level key `trained_planner`, with which plants that differ only in their limits share a policy.
- **A policy fits one version of the features.** The planner refuses one that was trained on other features than those in `policies/sequence.py`, and names the command that trains it again.
- **Only load policy files you trust.** A Stable-Baselines3 file can run code when it is loaded, for example with `MaskablePPO.load`. The app loads only the ones in its own folder, `policies/models/`, and reads nothing but the weights from them. Don't add a policy file from elsewhere: train it.

## Architecture rules

Nine rules keep the code easy to change, the large plant cheap and quick to run, and the published results true. CI checks what a tool or a test can check.

1. **Imports go downward only:** `ui` > `evaluation` > `agent` > `training` > `policies` > `decision_log` > `plant`, and `plant/` imports none of the others, so the emulated plant can be replaced by a real data feed. `agent/` doesn't import `training/` either (import-linter).
2. **Claude's part and the planners see only the plant interface:** `agent/` and `policies/` use `plant/interface.py`, `plant/config.py` and `plant/summary.py`, never `plant/emulated.py` or `plant/history.py`, so they run against any plant. `training/` may use the emulated plant (import-linter).
3. **Claude and LangChain stay in `agent/`, and the learning packages in `training/` and the RL planner:** `anthropic`, `langchain_core`, `langchain_anthropic` and `langgraph` are imported only in `agent/`; `stable_baselines3`, `sb3_contrib`, `gymnasium` and `torch` only in `training/`, `policies/rl.py` and `policies/rl_network.py`, which `policies/registry.py` imports only when an RL planner is asked for. So the plant and the planners run offline and free, and the app starts quickly on the other planners (import-linter and `tests/test_training.py`).
4. **Random numbers come only from `random.Random` instances created in `plant/` or `training/`, seeded with a string,** and while a policy is trained from Stable-Baselines3 with a fixed seed. The module-level functions of `random` are banned everywhere, so every decider faces the same orders and a training can be repeated (ruff `TID251` and the `grep` above).
5. **Functions stay small and honest:** complexity at most 10, at most 6 arguments, no blind or silent `except`, and type hints on public functions (ruff). A broad `except` stands only where a failure is passed on in words or raised again:
   - `agent/conversation.py` and `agent/control.py` turn a failed turn into an event or a reply, and `ui/worker.py` ends its thread and keeps the message for the page. Each is marked `# noqa: BLE001`, with a comment.
   - `ui/cli.py` and `ui/review_cli.py` end the command with a message, and `policies/loop.py` notes that the loop is broken and raises the error again.
6. **Nothing Claude is sent grows with the number of SKUs:** on `configs/large.toml`, with its 5,000 SKUs, the system instruction and the tool descriptions together stay under 16,000 characters, for the operator and for the review, each tool answer under 6,000 (`agent/answers.py` cuts longer ones and says how to narrow the search), and the summary of the state that the decision log stores under 20,000 (`tests/test_operator.py`, `test_agent.py`, `test_operator_tools.py`, `test_tools.py` and `test_summary.py`).
7. **A tick's work grows with the orders, jobs and machines in play, never with the square of anything:** three ticks of the large plant, with their history, take under 15 seconds (`tests/test_large_plant.py`).
8. **Planners are pure:** a plan depends only on the state, the forecast, the planner's settings and the config. A planner has no access to the plant, does no input or output and draws no random numbers; the RL planner reads its policy once, when it is made. So the same state gives the same plan (`tests/test_planners.py` and `test_sequence.py` check it on one planner of each kind, `first_come` and `hand_set`).
9. **What was measured stays as it was:** while nobody locks a job, the dispatch planners `first_come`, `earliest_due` and `family_batch` plan exactly as they did, and the instruction, tool descriptions and answers of Claude's review stay the same, byte for byte. So the runs in the evaluation report still describe today's code. `tests/test_fingerprints.py` compares fingerprints of them. Change one only together with the runs that were measured on it.

`tests/` is exempt from rule 5's size and type-hint checks, and tests may import anything, including `plant/emulated.py` and LangChain.
