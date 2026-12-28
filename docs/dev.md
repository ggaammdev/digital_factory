# Developer notes

How to set up a development copy of Digital Factory, run the checks that CI runs, and find your way around the code. For what the project does, see the [README](../README.md); for how to use it, see [Usage](usage.md).

## Setup

Use Python 3.13 in a virtual environment named `venv` at the repository root, and install both requirement files. Every dependency is pinned to an exact version.

```bash
python3.13 -m venv venv
venv/bin/pip install -r requirements.txt -r requirements-dev.txt
```

- `requirements.txt`: what the app needs (LangGraph, LangChain, Streamlit, Altair, pandas).
- `requirements-dev.txt`: the checking tools (ruff, import-linter).

Run Python through `venv/bin/python`, so the pinned versions are the ones in use. Running the app needs Claude credentials, as the README describes. The checks and the tests don't.

## Checks

CI runs these on every push and pull request to `main` (`.github/workflows/ci.yml`). Run them locally before you push:

```bash
venv/bin/ruff check .
venv/bin/ruff format --check .
PYTHONPATH=. venv/bin/lint-imports
grep -rnE '^\s*(import random|from random)' digital_factory | grep -vE '^digital_factory/plant/'
venv/bin/python -m unittest discover -s tests -t .
```

- `ruff check` lints, and `ruff format --check` checks formatting. `venv/bin/ruff format .` fixes the formatting.
- `lint-imports` checks the import rules below.
- The `grep` must print nothing: only `digital_factory/plant/` may import `random`.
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
    registry.py             make_planner: a planner by its name; which planner is the default, and which ones Claude can review
    loop.py                 ControlLoop: a planner runs a plant without Claude, plans around a person's changes, and runs on autopilot
    planners.py             the dispatch planners first_come, earliest_due and family_batch, and the steps every planner shares
    sequence.py             hand_set, which decides again every tick what each machine makes next, and the choices such a planner makes
    locks.py                Lock: a job a person placed, which every planner schedules the rest around, and the rules for keeping locks
  agent/
    control.py              FactoryAgent: the control logic, a LangGraph loop around Claude's review of the schedule
    tools.py                PlantTools: the state feed and write-back path, which enforces the write-back limits
    answers.py              the text of the tools' answers, each kept under a size limit
    autopilot.py            closed_loop_tick: one tick of closed-loop control, with the fallback to the planner's schedule
    usage.py                RequestUsage: the tokens of each request to Claude, as the API reports them
    system_instruction.txt  the agent's system prompt; the plant's rules go where it says {rules}
  evaluation/
    __main__.py             python -m digital_factory.evaluation run|shadow|records|report|budget
    harness.py              run_planner_run, run_agent and run_agent_in_shadow: one run into runs/<config>__<who>__seed<k>/, skipped once done
    budget.py               the budget guard: prices, the spend ledger and the $125.00 ceiling for paid runs
    runner.py               run_planner: a planner runs a plant, its decisions in the decision log
    metrics.py              compute: a run's operational metrics, from its plant's SQLite file
    records.py              tick_records: each tick of a stored run as one object
    shadow.py               shadow mode: ShadowPlant, run_shadow (Claude reviews a copy while a planner runs the plant) and compare
    report.py               write_report: docs/evaluation.md, written from the runs' result.json files alone
  ui/
    chat.py                 the Streamlit chat page: supervised mode and closed-loop control
    cli.py                  the command line: supervised mode and closed-loop control
    session.py              what both start a session with: the plant's config, a new agent and its history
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
venv/bin/streamlit run app.py                     # the chat UI; DIGITAL_FACTORY_CONFIG picks the plant config
venv/bin/python -m digital_factory --help         # the command line: --config, --seed, --planner, --autopilot
venv/bin/python -m digital_factory.evaluation --help   # run, shadow, records, report and budget
```

The chat UI and the command line call Claude on every turn, and write the plant's history and the decision log to `factory.db` in the working directory. Every session starts at tick 0 in that file and replaces rows only as it reaches them, so rows of an earlier session stay between its own; the chat UI reads its metrics from a temporary file that holds its session's rows alone (`SessionHistory` in `ui/session.py`). A `factory.db` of an older schema version is renamed to `factory.db.bak-<version>` and a new one started; nothing deletes it. `DIGITAL_FACTORY_MODEL` picks the interactive model (default `claude-opus-5-5`).

## Runs, the ledger and the report

The evaluation harness (`evaluation/harness.py`, through the `run` and `shadow` commands) keeps three things apart:

- **A run** is one decider on one plant config and seed, for a set number of ticks: a planner alone (`run --who planners` or a planner's name, free), Claude reviewing a planner's schedule in closed-loop control (`run --who agent --paid`), or the same in shadow mode beside that planner (`shadow --paid`). It is stored in `runs/<config>__<who>__seed<k>/`, where `<config>` is the config's `name` (not its file name) and `<who>` is `planner-<name>`, `agent-<model>-with-<planner>` or `shadow-<model>-vs-<planner>`. The folder holds `plant.db`, the plant's history and decision log, started fresh, and `result.json`: what was run, how far it got, its operational metrics, the commit measured and when the run finished, and for a run on Claude its tokens, cost, failed turns and how Claude changed the planner's schedule. A run whose `result.json` exists is skipped, even if its config file changed since, so delete its folder to measure it again. A run cut short by an exception or Ctrl+C writes no `result.json`, so it runs again next time, and that attempt first moves the leftover files into `interrupted-<n>/` in the run's folder.
- **The ledger**, `runs/ledger.jsonl`, has one line per paid run, however it ended: its tokens by type and its cost. The budget guard (`evaluation/budget.py`) reads it. Before a paid run starts, it refuses the run if the ledger's total plus the run's estimate would pass $125.00; the estimate is a fixed first guess per model until a complete run on that model is in the ledger (among the lines with `"stage": 2`), then the largest cost per tick of such a run, times the run's ticks, times 1.25. During the run, it refuses a request, and stops the run after a tick, once another could take the spend past the ceiling. `budget` prints what is spent, what remains and each model's estimate. A paid run whose process is killed leaves `runs/open-run.json`, and no other paid run starts until `budget --settle` enters it in the ledger. Deleting a run's folder doesn't take its cost out of the ledger.
- **The report**, `docs/evaluation.md`, is written by `report` from the `result.json` files in `runs/` alone (`--runs` and `--out` choose other paths). It takes only runs that can be compared: complete ones of 50 ticks by the dispatch planners, and of Claude's review only paid ones in closed-loop control on the default model and planner. It names the runs it leaves out. It reads no ledger and no clock, so the same runs give the same file, and every number in it comes from the runs: costs are the reported runs' own, not the ledger's total. It is committed; `runs/` is not. To change it, change `evaluation/report.py` or the runs, then run `report` again.

Tests run the harness on the scripted model in temporary folders, so they make no paid calls and never add to the ledger.

## Architecture rules

Seven rules keep the code easy to change, and the large plant cheap and quick to run. CI checks what a tool or a test can check.

1. **Imports go downward only:** `ui` > `evaluation` > `agent` > `policies` > `decision_log` > `plant`, and `plant/` imports none of the others, so the emulated plant can be replaced by a real data feed (import-linter).
2. **The agent and the planners see only the plant interface:** `agent/` and `policies/` use `plant/interface.py`, `plant/config.py` and `plant/summary.py`, never `plant/emulated.py` or `plant/history.py`, so the same control logic and planners run against any plant (import-linter).
3. **Claude and LangChain stay in `agent/`:** `anthropic`, `langchain_core`, `langchain_anthropic` and `langgraph` are imported nowhere else, so the plant and the planners run offline and free (import-linter).
4. **Random numbers come only from `random.Random` instances created in `plant/`:** the module-level functions of `random` are banned everywhere, so every decider faces the same orders (ruff `TID251` and the `grep` above).
5. **Functions stay small and honest:** complexity at most 10, at most 6 arguments, no blind or silent `except`, and type hints on public functions; the only deliberate `except Exception` are where `agent/control.py` turns any failure of a turn into an event, each marked `# noqa: BLE001` with a comment, and where `ui/cli.py` ends the command, and `ui/chat.py`'s worker thread keeps the message for the page, on a failure of the planner or the plant (ruff).
6. **Nothing Claude is sent grows with the number of SKUs:** on `configs/large.toml`, with its 5,000 SKUs, the system instruction and the tool descriptions together stay under 16,000 characters, each tool answer under 6,000 (`agent/answers.py` cuts longer ones and says how to narrow the search), and the summary of the state that the decision log stores under 20,000 (`tests/test_agent.py`, `test_tools.py` and `test_summary.py`).
7. **A tick's work grows with the orders, jobs and machines in play, never with the square of anything:** three ticks of the large plant, with their history, take under 15 seconds (`tests/test_large_plant.py`).

`tests/` is exempt from rule 5's size and type-hint checks, and tests may import anything, including `plant/emulated.py` and LangChain.
