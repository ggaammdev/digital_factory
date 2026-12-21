"""The decision log: one row per decision, stored in the plant's SQLite file.

Each row says who decided at which tick and in which mode, the message that
started the turn, what the decider saw (the plant's state and the forecast),
which read tools it called, what it did (each action with the plant's answer)
and what it said. It is a record to inspect and evaluate, not a saved
conversation: nothing reads it back to restore a chat.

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

from digital_factory.v1.plant.history import connection, prepare_file
from digital_factory.v1.plant.interface import Action, ActionResult, Snapshot

# supervised: a person's message started the turn; closed-loop: the autopilot's
# standing message did, or a rule ran the plant; shadow: the decision was
# recorded but not applied; fallback: a rule ran the tick the agent failed.
MODES = ("supervised", "closed-loop", "shadow", "fallback")

TABLE = """
    CREATE TABLE IF NOT EXISTS decisions (
        tick INTEGER NOT NULL,
        who TEXT NOT NULL,
        mode TEXT NOT NULL,
        prompt TEXT,
        snapshot TEXT NOT NULL,
        forecast TEXT,
        reads TEXT NOT NULL,
        actions TEXT NOT NULL,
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
    "snapshot",
    "forecast",
    "reads",
    "actions",
    "note",
    "created_at",
)
JSON_COLUMNS = ("snapshot", "forecast", "reads", "actions")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecisionRecord:
    """One decision: who made it, in which mode, on what, and what came of it.

    `who` is `agent:<model>` or `rule:<name>`, and `mode` one of `MODES`.
    `snapshot` is the state the decider saw when its turn began; its tick is
    the decision's tick. `note` is the agent's reply or the rule's note.
    `prompt` is the text of the message that started an agent's turn (None
    for a rule). `forecast` is the forecast last returned (None if none was
    asked for), `reads` the read tools called, in order, and `actions` each
    action with what became of it, as `action_entry` gives it.
    """

    who: str
    mode: str
    snapshot: Snapshot
    note: str
    prompt: str | None = None
    forecast: Any = None
    reads: Sequence[str] = ()
    actions: Sequence[Mapping[str, Any]] = ()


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
    """What `json.dumps` can't write itself: dataclasses (a snapshot) and other mappings."""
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
        prepare_file(db_path)
        with connection(db_path) as conn:
            conn.execute(TABLE)

    def record(self, decision: DecisionRecord) -> None:
        """Store a decision.

        Every run restarts the clock at 0, so a decision an earlier run stored
        with the same tick and decider is replaced, as the history replaces
        its ticks. A failed write is logged and doesn't stop the plant.
        """
        if decision.mode not in MODES:
            raise ValueError(f"Unknown mode {decision.mode!r}: expected one of {MODES}.")
        row = (
            decision.snapshot.tick,
            decision.who,
            decision.mode,
            decision.prompt,
            _json(decision.snapshot),
            _json(decision.forecast),
            _json(list(decision.reads)),
            _json(list(decision.actions)),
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
