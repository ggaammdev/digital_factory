# Developer notes

How to set up a development copy of Digital Factory, run the checks that CI runs, and find your way around the code. For what the project does and how to use it, see the [README](../README.md).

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
grep -rnE '^\s*(import random|from random)' digital_factory | grep -vE '^digital_factory/(v1/)?plant/'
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
  decision_log.py           DecisionLog: one row per decision, in the plant's SQLite file
  plant/
    interface.py            the plant as the control logic sees it: Plant, Action, ActionResult, Snapshot
    config.py               PlantConfig: the plant's products, machines, costs and write-back limits, and load() from TOML (with extends)
    demand.py               DemandSource: SyntheticDemand (the daily cycle) or CsvDemand (a file replayed)
    rules_text.py           the plant's rules in words, written from its config, for the system instruction
    emulated.py             EmulatedPlant: the emulated plant, a time-stepped simulation fixed by a seed
    history.py              History: the plant's state, sales and jobs per tick, and what defines the run, in SQLite
  agent/
    control.py              FactoryAgent: the control logic, a LangGraph loop around Claude
    tools.py                PlantTools: the state feed and write-back path, which enforces the write-back limits
    autopilot.py            closed_loop_tick: one tick of closed-loop control, with the fallback to a benchmark rule
    usage.py                RequestUsage: the tokens of each request to Claude, as the API reports them
    system_instruction.txt  the agent's system prompt; the plant's rules go where it says {rules}
  policies/
    base.py                 Policy and Decision: a benchmark rule decides from a snapshot, the forecast and the config; rule_tick: one tick of a rule running a plant
    rules.py                the benchmark rules idle, max_production and match_forecast, in POLICIES by name
  evaluation/
    __main__.py             python -m digital_factory.v1.evaluation run|shadow|report|budget
    harness.py              run_rule, run_agent and run_agent_in_shadow: one run into runs/<config>__<who>__seed<k>/, skipped once done
    budget.py               the budget guard: prices, the spend ledger and the $50.00 ceiling for paid runs
    runner.py               run_policy: a benchmark rule runs a plant, its decisions in the decision log
    metrics.py              compute: a run's operational metrics, from its plant's SQLite file
    shadow.py               shadow mode: ShadowPlant, run_shadow (the agent decides on a copy while a rule runs the plant) and compare
    report.py               write_report: docs/evaluation.md, written from the runs' result.json files alone
  ui/
    chat.py                 the Streamlit chat page: supervised mode and closed-loop control
    cli.py                  the command line: supervised mode and closed-loop control
app.py                      launcher for the chat page: streamlit run app.py
configs/
  simple.toml               the evaluation harness's default plant: one line, one product
  complex.toml              three machines, two products, changeovers and random breakdowns
  limited.toml              extends complex.toml with write-back limits on the agent
  demand/sample_week.csv    a synthetic week of demand to replay
scripts/
  make_sample_demand.py     writes configs/demand/sample_week.csv, the same bytes every time
tests/                      unit tests (unittest), one file per area; the README lists them
docs/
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
venv/bin/python -m digital_factory.v1.evaluation --help   # run, shadow, report and budget
```

The chat UI and the command line call Claude on every turn, and write the plant's history and the decision log to `factory.db` in the working directory. Every session starts at tick 0 in that file and replaces rows only as it reaches them, so rows of an earlier session stay between its own; the chat UI reads its metrics from a temporary file that holds its session's rows alone (`SessionHistory` in `ui/session.py`). A `factory.db` of an older schema version is renamed to `factory.db.bak-<version>` and a new one started; nothing deletes it. `DIGITAL_FACTORY_MODEL` picks the interactive model (default `claude-opus-5-5`).

## Runs, the ledger and the report

The evaluation harness (`evaluation/harness.py`, through the `run` and `shadow` commands) keeps three things apart:

- **A run** is one decider on one plant config and seed: a rule (`run --who rules` or a rule's name, free), the agent in closed-loop control (`run --who agent --paid`) or the agent in shadow mode beside a driver rule (`shadow --paid`). It is stored in `runs/<config>__<who>__seed<k>/`, where `<config>` is the config's `name` (not its file name) and `<who>` is `rule-<name>`, `agent-<model>` or `shadow-<model>-vs-<rule>`. The folder holds `plant.db`, the plant's history and decision log, started fresh, and `result.json`: what was run, how far it got, its operational metrics, the fallback ticks, for the agent its tokens, cost and whether compaction happened, in shadow mode the comparison with the driver, and the commit measured and when the run finished. A run whose `result.json` exists is skipped, even if its config file changed since, so delete its folder to measure it again. A run cut short by an exception or Ctrl+C writes no `result.json`, so it runs again next time, and that attempt first moves the leftover files into `interrupted-<n>/` in the run's folder.
- **The ledger**, `runs/ledger.jsonl`, has one line per paid run, however it ended: its tokens by type and its cost. The budget guard (`evaluation/budget.py`) reads it. Before a paid run starts, it refuses the run if the ledger's total plus the run's estimate would pass $50.00; the estimate is a fixed first guess per model until a complete 72-tick run on that model is in the ledger, then the costliest such run times 1.25, scaled to the run's ticks. During the run, it stops the run after a tick once another tick could take the spend past $50.00. `budget` prints what is spent, what remains and each model's estimate. Deleting a run's folder doesn't take its cost out of the ledger.
- **The report**, `docs/evaluation.md`, is written by `report` from the `result.json` files in `runs/` alone (`--runs` and `--out` choose other paths). It reads no ledger and no clock, so the same runs give the same file, and every number in it comes from the runs: costs are the reported runs' own, not the ledger's total. It is committed; `runs/` is not. To change it, change `evaluation/report.py` or the runs, then run `report` again.

Tests run the harness on the scripted model in temporary folders, so they make no paid calls and never add to the ledger.

## Architecture rules

Five rules keep the code easy to change. CI checks what a tool can check.

1. **Imports go downward only:** `ui` > `evaluation` > `agent` > `policies` > `decision_log` > `plant`, and `plant/` imports none of the others, so the emulated plant can be replaced by a real data feed (import-linter).
2. **The agent and the benchmark policies see only the plant interface:** `agent/` and `policies/` use `plant/interface.py` and `plant/config.py`, never `plant/emulated.py` or `plant/history.py`, so the same control logic and rules run against any plant (import-linter).
3. **Claude and LangChain stay in `agent/`:** `anthropic`, `langchain_core`, `langchain_anthropic` and `langgraph` are imported nowhere else, so the plant and the benchmark policies run offline and free (import-linter).
4. **Random numbers come only from `random.Random` instances created in `plant/`:** the module-level functions of `random` are banned everywhere, so the agent and the rules face identical demand (ruff `TID251` and the `grep` above).
5. **Functions stay small and honest:** complexity at most 10, at most 6 arguments, no blind or silent `except`, and type hints on public functions; the only deliberate `except Exception` are where `agent/control.py` turns any failure of a turn into an event, each marked `# noqa: BLE001` with a comment, and where `ui/cli.py` ends the command, and `ui/chat.py`'s worker thread keeps the message for the page, on a failure of the planner or the plant (ruff).

`tests/` is exempt from rule 5's size and type-hint checks, and tests may import anything, including `plant/emulated.py` and LangChain.
