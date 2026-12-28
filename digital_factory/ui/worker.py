"""The worker behind the chat page: one thread that runs the plant and has Claude answer.

The page's script runs come and go with every click, each in a thread of its
own. The autopilot has to go on meanwhile, and a turn of Claude's has to end. So
one thread owns the `ControlLoop`, its plant and the `Operator`, and nobody else
touches them. The page holds a `Worker`:

- It asks with the worker's methods, which only put a request in line. The thread
  takes the requests in order, and works a due tick of the autopilot only when
  none waits. So a message waits for the tick in progress, the plant waits while
  Claude answers, and then the autopilot goes on unless it was paused.
- It draws `Worker.published`: the plant as it is, and the chat's entries. That
  object never changes. The thread replaces it whole, so a script run may read it
  at any moment, without a lock.

What the plant or the loop refuses is a line in the chat. A failure of Claude's
turn is one of the turn's events, and the plant doesn't notice. After an
exception of the planner or the plant nobody may go on with the loop: `failure`
says what failed, and the thread ends.

The thread also ends when the `Worker` is closed, or when nothing refers to it
any more: Streamlit just drops the objects of a closed browser tab. The thread
doesn't refer to the `Worker` itself, or that would never happen.
"""

import logging
import queue
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Protocol

from digital_factory.agent.answers import State
from digital_factory.agent.conversation import AgentEvent
from digital_factory.agent.operator import Operator
from digital_factory.agent.tools import TurnActivity
from digital_factory.evaluation.metrics import Metrics, compute
from digital_factory.plant.interface import Action
from digital_factory.policies.loop import ControlLoop
from digital_factory.ui.session import no_tick_reason

PACE = 0.5  # seconds from the start of an autopilot tick to the start of the next

FAILED = "the planner or the plant failed"

logger = logging.getLogger(__name__)


# --- What the page draws ---


@dataclass(frozen=True)
class View:
    """The plant at one moment, with its next tick planned."""

    state: State  # with the planner's settings, and so the locks
    note: str  # what the planner did at that tick
    metrics: Metrics  # of the session's ticks so far


@dataclass(frozen=True)
class Message:
    """A person's message, and Claude's turn on it as far as it has got. The events are kept here,
    because the conversation doesn't have the error of a turn that failed."""

    prompt: str
    events: tuple[AgentEvent, ...] = ()  # the pieces of a reply joined into one
    refused: frozenset[str] = frozenset()  # the answers to the changes that were refused
    over: bool = False

    def unsuccessful(self, result: AgentEvent) -> bool:
        """Whether a tool call failed, or asked for a change that was refused."""
        return result.is_error or result.text in self.refused

    def and_event(self, event: AgentEvent, refused: frozenset[str] = frozenset()) -> "Message":
        """The message with the turn's next event. The partial text of a refused reply goes."""
        events = self.events
        if events and events[-1].kind == "text" and event.kind in ("text", "refusal"):
            if event.kind == "text":
                event = replace(event, text=events[-1].text + event.text)
            events = events[:-1]
        return replace(self, events=(*events, event), refused=self.refused | refused)


@dataclass(frozen=True)
class Ticks:
    """Ticks worked one after another, as one entry that grows: a run of the autopilot, or ticks
    a person had worked by hand. The figures are those of all its ticks together."""

    first: int  # the tick it starts at
    asked: int | None = None  # the ticks the autopilot was set to run; None by hand
    worked: int = 0
    shipped: int = 0  # orders
    late: int = 0  # of the orders shipped
    cancelled: int = 0  # orders
    units_lost: int = 0  # for want of stock
    cash: float = 0.0  # $ by which the plant's cash changed, as the page shows it at rest
    ended: str = ""  # how a run ended, in a sentence; empty while it is on

    @property
    def last(self) -> int:
        """The last tick worked. Before the first one is, it is the tick before it."""
        return self.first + self.worked - 1

    @property
    def is_on(self) -> bool:
        """Whether this is a run of the autopilot that hasn't ended."""
        return self.asked is not None and not self.ended

    def and_tick(self, totals: Mapping[str, Any], cash: float) -> "Ticks":
        """The entry with one more tick, whose totals these are. The plant's cash changed by
        `cash` from the tick before at rest to the next one at rest: a change of a person's
        between two ticks isn't in it."""

        def total(name: str) -> Any:
            return totals.get(name, 0)

        return replace(
            self,
            worked=self.worked + 1,
            shipped=self.shipped + total("orders_shipped"),
            late=self.late + total("orders_shipped_late"),
            cancelled=self.cancelled + total("orders_cancelled"),
            units_lost=self.units_lost + total("units_lost"),
            cash=self.cash + cash,
        )


@dataclass(frozen=True)
class Line:
    """What came of something a person did with a button."""

    text: str
    refused: bool = False


type Entry = Message | Ticks | Line


@dataclass(frozen=True)
class Published:
    """All that the page draws, at one moment."""

    view: View
    entries: tuple[Entry, ...] = ()  # the chat's, in the order things were done
    waiting: tuple[Message, ...] = ()  # sent but not taken up yet: they go below the entries
    busy: bool = False  # whether something waits or goes on, so that there is more to come
    pausing: bool = False  # whether a pause waits, as it does while Claude answers
    failure: str | None = None  # what failed, when it was the planner or the plant: it's all over
    version: int = 0  # another one with every change

    @property
    def run(self) -> Ticks | None:
        """The autopilot's run that is on, if any."""
        return next((e for e in self.entries if isinstance(e, Ticks) and e.is_on), None)

    @property
    def remaining(self) -> int:
        """The ticks the autopilot has left."""
        run = self.run
        return run.asked - run.worked if run else 0

    @property
    def answering(self) -> bool:
        """Whether Claude is answering a message, or one waits for it."""
        messages = (entry for entry in self.entries if isinstance(entry, Message))
        return bool(self.waiting) or not all(message.over for message in messages)


def at_rest(published: Published) -> bool:
    """Whether nothing waits or goes on."""
    return not published.busy


def read_view(loop: ControlLoop, metrics: Metrics) -> View:
    plant = loop.plant
    state = State(plant.snapshot(), plant.forecast(), loop.settings, plant.config)
    return View(state, loop.plan.note, metrics)


def _steps_by_hand(published: Published) -> Ticks | None:
    """The ticks worked by hand that another one belongs to: those that nothing came after."""
    last = published.entries[-1] if published.entries else None
    return last if isinstance(last, Ticks) and last.asked is None else None


def _whereabouts(state: State, name: str) -> str:
    """Where a job is and when it is expected to finish, in a sentence."""
    job, position = state.jobs[name], state.positions[name]
    place = "being made" if position is None else f"place {position}"
    held = ", held" if job.state == "held" else ""
    finish = job.expected_finish
    expected = "" if finish is None else f", and is expected to finish in tick {finish}"
    return f"It is on {job.machine}, {place}{held}{expected}."


def _cut_off(entry: Entry) -> Entry:
    """An entry as it stays once the planner or the plant has failed."""
    if isinstance(entry, Ticks) and entry.is_on:
        return replace(entry, ended=f"Stopped: {FAILED}.")
    if isinstance(entry, Message) and not entry.over:
        return replace(entry.and_event(AgentEvent("error", text=FAILED)), over=True)
    return entry


class _Board:
    """What is published: `now`, replaced as a whole under a lock at each change."""

    def __init__(self, view: View) -> None:
        self.now = Published(view)
        self.lock = threading.Condition()

    def put(self, **changes: Any) -> None:
        with self.lock:
            self.now = replace(self.now, version=self.now.version + 1, **changes)
            self.lock.notify_all()

    def write[E: Entry](self, entry: E, old: Entry | None = None, **changes: Any) -> E:
        """Put an entry in the chat, at its end or in the place of the entry `old`, and make the
        other changes with it."""
        with self.lock:
            entries = self.now.entries
            if old is None:
                entries = (*entries, entry)
            else:
                entries = tuple(entry if e is old else e for e in entries)
            self.put(entries=entries, **changes)
        return entry


# --- The thread ---


class HasOwnPath(Protocol):
    """The history of a session: its rows alone are in the file at `own_path`."""

    own_path: str


class _Runner:
    """The thread's side of a `Worker`: `serve` is what the thread runs. Only the methods up to
    `close` are called from other threads."""

    def __init__(self, operator: Operator, history: HasOwnPath, pace: float) -> None:
        self.operator = operator
        self.loop = operator.loop
        self.history = history  # its file may be deleted with it
        self.pace = pace
        self.board = _Board(read_view(self.loop, compute(history.own_path)))
        self.closed = False
        # The requests in line. `close` may be called while memory is freed, in the middle of
        # anything: this kind of queue allows it, a lock wouldn't.
        self._requests: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._due = 0.0  # when the autopilot's next tick is, by the monotonic clock
        # How far `_claudes_changes` has read.
        self._activity: TurnActivity | None = None
        self._changes_read = 0

    # --- From any thread ---

    def ask(self, work: Callable[..., None], *args: Any) -> None:
        """Put a request in line. It is ignored once the worker is closed or has failed."""
        with self.board.lock:
            if not self.closed:
                self.board.put(busy=True)
                self._requests.put(partial(work, *args))

    def ask_claude(self, prompt: str) -> None:
        """Put a message in line. It is published at once, so that it shows while it waits."""
        with self.board.lock:
            if not self.closed:
                self.board.put(waiting=(*self.board.now.waiting, Message(prompt)))
                self.ask(self.answer)

    def ask_to_pause(self) -> None:
        """Put a pause in line, and publish that it waits."""
        with self.board.lock:
            if not self.closed:
                self.board.put(pausing=True)
                self.ask(self.pause)

    def close(self) -> None:
        self.closed = True
        self._requests.put(lambda: None)  # wakes the thread if it waits

    # --- One thing after another ---

    def serve(self) -> None:
        """Do what was asked and work the due ticks, until closed or something fails."""
        try:
            while not self.closed:
                self._next()()
            self.board.put(busy=False)
        except Exception as error:  # noqa: BLE001
            # Any failure of the planner or the plant: nobody may go on with the loop after it.
            # The page says what failed, and the server's log gets the rest.
            self._fail(error)

    def _next(self) -> Callable[[], None]:
        """What is to be done next, once there is something: the first request in line, or the
        autopilot's tick when none came before it was due."""
        if not self.loop.remaining:
            self._rest()
            return self._requests.get()
        try:
            return self._requests.get(timeout=max(0.0, self._due - time.monotonic()))
        except queue.Empty:
            return self._work

    def _rest(self) -> None:
        with self.board.lock:  # so that no request comes in between
            if self.board.now.busy and self._requests.empty():
                self.board.put(busy=False)

    def _fail(self, error: Exception) -> None:
        with self.board.lock:
            self.closed = True
            now = self.board.now
            tick = now.view.state.snapshot.tick
            logger.error("At tick %d %s.", tick, FAILED, exc_info=error)
            self.board.put(
                entries=tuple(_cut_off(entry) for entry in (*now.entries, *now.waiting)),
                waiting=(),
                busy=False,
                pausing=False,
                failure=f"At tick {tick} {FAILED} ({type(error).__name__}: {error}).",
            )

    # --- Ticks ---

    def step(self) -> None:
        """Work one tick because a person asked for it. It counts as one of the autopilot's if
        that is on."""
        if reason := no_tick_reason(self.loop.plant):
            self._refuse(f"No tick can be worked. {reason}")
        else:
            self._work()

    def _work(self) -> None:
        """Work the planned tick, and add it to the entry it belongs to: the autopilot's run, or
        the steps by hand when they were the last thing in the chat."""
        self._due = time.monotonic() + self.pace
        self.loop.step()
        tick, now = self.loop.recent[-1], self.board.now
        entry = now.run or _steps_by_hand(now)
        # The metrics take 23 ms after 500 ticks of the large plant, and grow with the ticks.
        view = read_view(self.loop, compute(self.history.own_path))
        change = view.state.snapshot.cash - now.view.state.snapshot.cash
        grown = (entry or Ticks(tick.tick)).and_tick(tick.totals, change)
        if grown.is_on and not self.loop.remaining:
            grown = replace(grown, ended=self.loop.stopped or "Finished.")
        self.board.write(grown, old=entry, view=view)

    # --- The autopilot ---

    def start(self, ticks: int) -> None:
        try:
            self.loop.start(ticks)
        except ValueError as error:  # not a number of ticks it can run
            self._refuse(str(error))
            return
        if self.loop.stopped:
            self._end_run(self.loop.stopped)
            self._refuse(f"The autopilot can't run a tick. {self.loop.stopped}")
        else:
            self._begin_run(ticks)

    def pause(self) -> None:
        self.loop.pause()
        self._end_run("Paused by you.")
        self.board.put(pausing=False)

    def _begin_run(self, ticks: int) -> None:
        self._end_run("Replaced by a new run.")
        self.board.write(Ticks(self.board.now.view.state.snapshot.tick, asked=ticks))

    def _end_run(self, how: str) -> None:
        """End the autopilot's entry, if a run is on."""
        run = self.board.now.run
        if run is not None:
            self.board.write(replace(run, ended=how), old=run)

    # --- A person's changes ---

    def drop_lock(self, job: str) -> None:
        # Asked here, not left to the loop to refuse: a ValueError of its planner is a failure.
        if all(lock.job != job for lock in self.loop.settings.locks):
            self._refuse(f"{job} isn't locked any more.")
            return
        self.loop.drop_lock(job)
        self._changed(job, "lock dropped")

    def release(self, job: str) -> None:
        result = self.loop.change(Action("release_job", {"job": job}))
        if result.ok:
            self._changed(job, "released")
        else:
            self._refuse(result.message)

    def _changed(self, job: str, what: str) -> None:
        view = self._view_after_a_change()
        self.board.write(Line(f"{job}: {what}. {_whereabouts(view.state, job)}"), view=view)

    def _refuse(self, why: str) -> None:
        self.board.write(Line(why, refused=True))

    def _view_after_a_change(self) -> View:
        """The plant as it is, at the same tick: the metrics count the ticks worked, so they
        stay."""
        return read_view(self.loop, self.board.now.view.metrics)

    # --- Claude ---

    def answer(self) -> None:
        """Claude's turn on the first message in line, published step by step. What Claude has
        changed shows in the plant's view, and as a run in the chat, with the answer to it. When
        the worker is closed meanwhile the turn is broken off: nobody reads the rest."""
        with self.board.lock:
            message, *waiting = self.board.now.waiting
            self.board.write(message, waiting=tuple(waiting))
        with closing(self.operator.stream_message(message.prompt)) as events:
            for event in events:
                if self.closed:
                    return
                if event.kind == "tool_result":
                    message = self._write_result(message, event)
                else:
                    message = self.board.write(message.and_event(event), old=message)
        self.board.write(replace(message, over=True), old=message)

    def _write_result(self, message: Message, result: AgentEvent) -> Message:
        if self.loop.broken is not None:  # Claude was told of the exception, instead of us
            raise self.loop.broken
        changes = self._claudes_changes()
        refused = frozenset(change["message"] for change in changes if not change["ok"])
        view = self._view_after_a_change()
        message = self.board.write(message.and_event(result, refused), old=message, view=view)
        for change in changes:
            if change["ok"] and change["kind"] == "start_autopilot":
                self._begin_run(change["args"]["ticks"])
            elif change["ok"] and change["kind"] == "pause_autopilot":
                self._end_run("Paused by Claude.")
        if self.loop.stopped:  # Claude started a run in which no tick can be worked
            self._end_run(self.loop.stopped)
        return message

    def _claudes_changes(self) -> list[dict[str, Any]]:
        """The changes Claude asked for since the last call, as the decision log stores them. All
        of its turns at a tick add to one list."""
        activity = self.operator.tools.turn
        if activity is not self._activity:
            self._activity, self._changes_read = activity, 0
        changes = activity.actions[self._changes_read :]
        self._changes_read += len(changes)
        return changes


# --- The page's side ---


class Worker:
    """An operator and its control loop, run by a thread of their own (see the module's docstring).

    `history` is that of the loop's plant. Nobody else may use any of them from here on. The
    autopilot works a tick every `pace` seconds. No method but `wait` blocks.
    """

    def __init__(self, operator: Operator, history: HasOwnPath, pace: float = PACE) -> None:
        self._runner = _Runner(operator, history, pace)
        threading.Thread(target=self._runner.serve, name="factory-worker", daemon=True).start()
        weakref.finalize(self, self._runner.close)

    @property
    def published(self) -> Published:
        """What there is to draw now. Take it once for a redraw: the next one may differ."""
        return self._runner.board.now

    def send(self, prompt: str) -> None:
        """Send Claude a person's message."""
        self._runner.ask_claude(prompt)

    def start(self, ticks: int) -> None:
        """Have the autopilot run `ticks` ticks from here, in place of any it has left."""
        self._runner.ask(self._runner.start, ticks)

    def pause(self) -> None:
        """End the autopilot's run. The plant stays at its tick."""
        self._runner.ask_to_pause()

    def step(self) -> None:
        """Work one tick."""
        self._runner.ask(self._runner.step)

    def drop_lock(self, job: str) -> None:
        """Give a locked job back to the planner."""
        self._runner.ask(self._runner.drop_lock, job)

    def release(self, job: str) -> None:
        """Release a held job."""
        self._runner.ask(self._runner.release, job)

    def close(self) -> None:
        """End the thread once the tick or the step of Claude's turn in progress is over. What
        still waits in line is dropped."""
        self._runner.close()

    def wait(self, timeout: float, until: Callable[[Published], bool] = at_rest) -> bool:
        """Wait until what is published meets `until`: by default, until nothing goes on. False
        if it doesn't within `timeout` seconds. A state that is soon replaced may be missed."""
        board = self._runner.board
        with board.lock:
            return board.lock.wait_for(lambda: until(board.now), timeout)
