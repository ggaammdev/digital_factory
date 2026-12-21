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
grep -rnE '^\s*(import random|from random)' digital_factory | grep -v '^digital_factory/plant/'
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
    __main__.py             python -m digital_factory.evaluation run|shadow|report|budget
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
configs/                    plant configs in TOML: simple.toml is the default plant, complex.toml the complex one, limited.toml the complex one with write-back limits
  demand/sample_week.csv    a synthetic week of demand to replay
scripts/
  make_sample_demand.py     writes configs/demand/sample_week.csv, the same bytes every time
tests/                      unit tests (unittest)
docs/                       documentation for users and contributors
pyproject.toml              ruff and import-linter settings
requirements.txt            app dependencies, exact pins
requirements-dev.txt        checking tools, exact pins
.github/workflows/ci.yml    CI
```

Running the app writes the plant's history to `factory.db` in the repository root. It is git-ignored, and so is `runs/`, the folder for evaluation run data: one folder per run (`plant.db` and `result.json`), and `runs/ledger.jsonl`, the cost of every paid run. Agent runs of the evaluation harness are billed: they need `--paid`, and the budget guard refuses one that could take the ledger's total past $50.00. `python -m digital_factory.evaluation budget` prints what is spent and what remains. `python -m digital_factory.evaluation report` writes the evaluation report, `docs/evaluation.md`, from the `result.json` files in `runs/` alone (`--runs` and `--out` choose other paths); it reads no ledger and no clock, so the same runs give the same file, and every number in it comes from the runs. Tests run the harness on the scripted model, in temporary folders, so they never add to the ledger.

## Architecture rules

Five rules keep the code easy to change. CI checks what a tool can check.

1. **Imports go downward only:** `ui` > `evaluation` > `agent` > `policies` > `decision_log` > `plant`, and `plant/` imports none of the others, so the emulated plant can be replaced by a real data feed (import-linter).
2. **The agent and the benchmark policies see only the plant interface:** `agent/` and `policies/` use `plant/interface.py` and `plant/config.py`, never `plant/emulated.py` or `plant/history.py`, so the same control logic and rules run against any plant (import-linter).
3. **Claude and LangChain stay in `agent/`:** `anthropic`, `langchain_core`, `langchain_anthropic` and `langgraph` are imported nowhere else, so the plant and the benchmark policies run offline and free (import-linter).
4. **Random numbers come only from `random.Random` instances created in `plant/`:** the module-level functions of `random` are banned everywhere, so the agent and the rules face identical demand (ruff `TID251` and the `grep` above).
5. **Functions stay small and honest:** complexity at most 10, at most 6 arguments, no blind or silent `except`, and type hints on public functions; the only deliberate `except Exception` are where `agent/control.py` turns any failure of a turn into an event, each marked `# noqa: BLE001` with a comment (ruff).

`tests/` is exempt from rule 5's size and type-hint checks, and tests may import anything, including `plant/emulated.py` and LangChain.
