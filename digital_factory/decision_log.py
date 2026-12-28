"""The decision log: one row per decider per tick, stored in the plant's SQLite file.

Each tick a planner decides, and Claude may review its schedule. Each of them
leaves a row: who decided at which tick and in which mode, the message that
started Claude's turn, the summary of the state the decider saw
(`plant/summary.py`), which read tools Claude called, what was done (each
action with the plant's answer: the planner's actions in its row, Claude's
changes in Claude's), the planner settings in force afterwards, and the
note: Claude's reply or the planner's own. As the operator in the chat Claude
may take several turns at a tick (`agent/operator.py`). They share its row,
which then has all their messages, reads, changes and replies, in order. It is
a record to inspect and evaluate, not a saved conversation: nothing reads it
back to restore a chat. What the tick brought is in the history's `ticks` table.

The table shares the file, and the file's schema version, with the plant's
history, so a change to its columns needs a new `SCHEMA_VERSION` in
`plant/history.py`. Either of the two can open the file first.
"""

import json
import logging
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from typing import Any

from digital_factory.plant.history import connection, prepare_file
from digital_factory.plant.interface import Action, ActionResult

# supervised: a person's message started Claude's turn; closed-loop: the
# autopilot's standing message did; shadow: Claude's changes were recorded
# and not applied; planner: a planner ran the plant, without a turn of Claude's.
MODES = ("supervised", "closed-loop", "shadow", "planner")

TABLE = """
    CREATE TABLE IF NOT EXISTS decisions (
        tick INTEGER NOT NULL,
        who TEXT NOT NULL,
        mode TEXT NOT NULL,
        prompt TEXT,
        state TEXT NOT NULL,
        reads TEXT NOT NULL,
        actions TEXT NOT NULL,
        settings TEXT,
        note TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (tick, who)
    )
"""

COLUMNS = (
    "tick",
    "who",
    "mode",
    "prompt",
    "state",
    "reads",
    "actions",
    "settings",
    "note",
    "created_at",
)
JSON_COLUMNS = ("state", "reads", "actions", "settings")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecisionRecord:
    """One decision: who made it, at which tick and in which mode, on what, and what came of it.

    `who` is `agent:<model>` or `planner:<name>`, and `mode` one of `MODES`.
    `state` is the summary of the state the decider saw when its turn began
    (`plant/summary.py`'s `summarize`). `prompt` is the text of the message
    that started Claude's turn (None for a planner), `reads` the read tools
    called, in order, and `actions` each action with what became of it, as
    `action_entry` gives it. `settings` holds the planner settings in force
    after the decision (the stock cover and a person's locks), as a mapping or a
    dataclass, or None. `note` is Claude's reply or the planner's note.
    """

    who: str
    mode: str
    tick: int
    state: Mapping[str, Any]
    prompt: str | None = None
    reads: Sequence[str] = ()
    actions: Sequence[Mapping[str, Any]] = ()
    settings: Any = None
    note: str = ""


def action_entry(action: Action, result: ActionResult, applies_actions: bool) -> dict[str, Any]:
    """An action and what became of it, as the decision log stores it.

    `applied` is true only when the plant performed it: the plant accepted it
    (`ok`) and its actions change it (`applies_actions`; false in shadow mode).
    """
    return {
        "kind": action.kind,
        "args": dict(action.args),
        "ok": result.ok,
        "message": result.message,
        "applied": result.ok and applies_actions,
    }


def _plain(value: Any) -> Any:
    """What `json.dumps` can't write itself: dataclasses (the planner settings) and other
    mappings."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} can't be written as JSON")


def _json(value: Any) -> str | None:
    return None if value is None else json.dumps(value, default=_plain)


class DecisionLog:
    """The `decisions` table of a plant's SQLite file, keyed by (tick, who)."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.failed_writes = 0  # decisions that couldn't be stored, each logged
        prepare_file(db_path)
        with connection(db_path) as conn:
            conn.execute(TABLE)

    def record(self, decision: DecisionRecord) -> None:
        """Store a decision.

        A decision already stored with the same tick and decider is replaced:
        every run restarts the clock at 0, as the history replaces its ticks.
        A failed write is logged and counted in `failed_writes`, and doesn't
        stop the plant.
        """
        if decision.mode not in MODES:
            raise ValueError(f"Unknown mode {decision.mode!r}: expected one of {MODES}.")
        row = (
            decision.tick,
            decision.who,
            decision.mode,
            decision.prompt,
            _json(decision.state),
            _json(list(decision.reads)),
            _json(list(decision.actions)),
            _json(decision.settings),
            decision.note,
            datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        placeholders = ", ".join("?" for _ in COLUMNS)
        try:
            with connection(self.db_path) as conn:
                conn.execute(
                    f"INSERT OR REPLACE INTO decisions ({', '.join(COLUMNS)}) "
                    f"VALUES ({placeholders})",
                    row,
                )
        except sqlite3.Error as e:
            self.failed_writes += 1
            logger.error("Failed to record a decision: %s", e)

    def read(self) -> list[dict[str, Any]]:
        """Every stored decision, by tick and then in the order recorded.

        One dict per row, keyed by column, with the JSON columns decoded.
        """
        with connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(COLUMNS)} FROM decisions ORDER BY tick, rowid"
            ).fetchall()
        decisions = [dict(zip(COLUMNS, row, strict=True)) for row in rows]
        for decision in decisions:
            for column in JSON_COLUMNS:
                if decision[column] is not None:
                    decision[column] = json.loads(decision[column])
        return decisions
