"""Tick records: each tick of a stored run in one object, as a training example would need it.

A record joins the rows a tick left in the run's `plant.db`, the decision
log's (one per decider) and the history's `ticks` row:

- `tick`: the plant's tick,
- `state`: the summary of the state the planner planned from
  (`plant/summary.py`), before anything was done at the tick,
- `proposed`: the planner's actions, each with the plant's answer,
- `changes`: Claude's changes to that schedule, in the same form,
- `settings`: the planner settings `proposed` was planned with: `stock_cover`, and
  `locks`, the jobs a person had placed, each with its `job`, its `machine` and how
  many waiting jobs may be made before it (`ahead`). Runs stored before locks
  existed have no `locks`,
- `note`: Claude's reply, or the planner's note at a tick without a review,
- `outcome`: what the tick brought, its `ticks` row: the money, and the orders,
  units and jobs counted. None if the run broke off before the tick was worked.

`state` and `settings` come from the planner's row even when Claude has one:
they are what `proposed` was decided on. Claude's own row describes the plant
after the planner's part, which `state` and `proposed` give already. A stock
cover Claude changes is in `changes` at its tick, and in `settings` from the
next one. As the operator in the chat, though, Claude changes the schedule on a
control loop (`policies/loop.py`), which plans the tick again after each change:
`proposed` then has the planner's actions before and after it, and `settings`
the new cover.

`changes` is empty for a planner alone, and also when Claude changed nothing
or had stopped. In shadow mode each of them has `applied` false, with `ok`
true when the plant would have accepted it: the outcome is the planner's
alone, and `settings` never holds a cover Claude set. In closed-loop control
the accepted ones have `applied` true. The note of a turn that failed starts
with "The turn failed: ", and the changes made before the failure stand.

A record's length grows with what the planner does at the tick. On the small
plant one takes a few thousand characters. On the large plant most take 13,000
to 17,000, but the first about 77,000, because the planner fills the empty
stock with some 300 jobs at once; raising many stock covers does the same.
"""

import json
import sqlite3
from typing import Any

from digital_factory.evaluation.metrics import read_only

DECISIONS_QUERY = """
    SELECT tick, state, actions, settings, note, who LIKE 'agent:%' AS claude
    FROM decisions ORDER BY tick
"""
OUTCOMES_QUERY = "SELECT * FROM ticks"


def tick_records(db_path: str) -> list[dict[str, Any]]:
    """The tick records of the run stored in `db_path`, one per tick the planner planned.

    The file is only read. Raises FileNotFoundError if there is none, and
    ValueError if it has another schema version.
    """
    with read_only(db_path) as conn:
        conn.row_factory = sqlite3.Row
        decisions = conn.execute(DECISIONS_QUERY).fetchall()
        outcomes = {row["tick"]: dict(row) for row in conn.execute(OUTCOMES_QUERY)}
    for outcome in outcomes.values():
        del outcome["tick"]
    reviews = {row["tick"]: row for row in decisions if row["claude"]}
    return [
        _record(row, reviews.get(row["tick"]), outcomes.get(row["tick"]))
        for row in decisions
        if not row["claude"]
    ]


def _record(
    planned: sqlite3.Row, review: sqlite3.Row | None, outcome: dict[str, Any] | None
) -> dict[str, Any]:
    return {
        "tick": planned["tick"],
        "state": json.loads(planned["state"]),
        "proposed": json.loads(planned["actions"]),
        "changes": json.loads(review["actions"]) if review else [],
        "settings": json.loads(planned["settings"]),
        "note": (review or planned)["note"],
        "outcome": outcome,
    }


def json_lines(records: list[dict[str, Any]]) -> str:
    """The records as JSON Lines: an object per line, with no spaces it doesn't need."""
    return "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)
