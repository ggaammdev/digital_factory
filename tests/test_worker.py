"""Offline tests for the worker behind the chat page, on the small plant, with the scripted model
of test_agent in Claude's place. What has to come in the middle of a tick is done by the worker's
own thread in the middle of that tick (`at_tick`), so nothing here depends on timing."""

import gc
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from digital_factory.agent.operator import Operator
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.plant.interface import Action
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.registry import make_planner
from digital_factory.ui.worker import Line, Message, Ticks, Worker
from tests.test_agent import OVERLOADED, SMALL, ScriptedChatModel, tool_calls

SECONDS = 30  # more than anything here takes


def broken(*args):
    raise RuntimeError("the feed is down")


class WorkerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "plant.db")

    def make_worker(self, *replies, pace=0.0):
        """A worker at tick 0. The test may touch `plant` and `loop` while the worker is at rest."""
        self.plant = EmulatedPlant(SMALL, seed=0, history=History(self.path))
        settings = PlannerSettings.default(SMALL)
        self.loop = ControlLoop(self.plant, make_planner("hand_set", SMALL), settings)
        self.llm = ScriptedChatModel(replies=list(replies))
        history = SimpleNamespace(own_path=self.path)
        worker = Worker(Operator(self.loop, llm=self.llm), history, pace)
        kept = weakref.ref(worker)  # a cleanup that referred to it would keep its thread going
        self.addCleanup(lambda: (still := kept()) and still.close())
        return worker

    def at_tick(self, tick, act):
        """Have the worker's thread call `act` when it has worked this tick, and not yet planned
        the next one."""
        work = self.plant.tick

        def work_and_act():
            now = self.plant.clock
            work()
            if now == tick:
                act()

        self.plant.tick = work_and_act

    def rest(self, worker):
        """What is published once nothing goes on any more."""
        self.assertTrue(worker.wait(SECONDS))
        return worker.published

    def waiting(self):
        """The ids of the jobs that wait, the last of a queue first."""
        return [job.id for job in self.plant.snapshot().jobs if job.state == "queued"][::-1]

    def test_a_run_is_one_entry_with_what_its_ticks_brought_together(self):
        worker = self.make_worker()
        self.assertEqual((worker.published.busy, worker.published.entries), (False, ()))

        worker.start(40)
        now = self.rest(worker)

        (run,) = now.entries
        self.assertEqual((run.first, run.last, run.worked, run.asked), (0, 39, 40, 40))
        self.assertEqual((run.ended, now.remaining), ("Finished.", 0))
        # From tick 0 on, the run is all that the metrics, read from the plant's file, count.
        metrics = now.view.metrics
        self.assertEqual(
            (run.shipped, run.late, run.cancelled),
            (metrics.orders_shipped, metrics.orders_shipped_late, metrics.orders_cancelled),
        )
        self.assertGreater(run.shipped, 0)
        self.assertAlmostEqual(run.cash, self.plant.cash - SMALL.starting_cash, places=2)
        self.assertEqual(now.view.state.snapshot, self.plant.snapshot())
        self.assertEqual(now.view.note, self.loop.plan.note)

        worker.step()
        worker.step()
        worker.start(501)
        worker.step()
        _, two, refused, one = self.rest(worker).entries

        self.assertEqual(
            [(e.first, e.worked, e.asked) for e in (two, one)], [(40, 2, None), (42, 1, None)]
        )
        self.assertEqual(
            (refused.refused, refused.text[:27]), (True, "The autopilot runs 1 to 500")
        )

    def test_a_message_during_a_run_is_answered_and_the_run_goes_on_in_its_entry(self):
        worker, seen = self.make_worker(), []

        def ask():
            job = next(j for j in self.plant.snapshot().jobs if j.id == self.waiting()[0])
            move = {"job": job.id, "machine": job.machine, "position": 0}
            calls = tool_calls(("move_job", move), ("hold_job", {"job": "J999"}), text="On it.")
            self.llm.replies += [calls, AIMessage("It is next now.")]
            worker.send(f"Make {job.id} next")
            seen.extend([job.id, worker.published])

        self.at_tick(6, ask)
        self.at_tick(7, lambda: seen.append(worker.published))
        worker.start(10)
        run, message = self.rest(worker).entries

        job, asked, answered = seen
        self.assertEqual(asked.waiting, (Message(f"Make {job} next"),))  # published at once
        self.assertTrue(asked.answering)
        self.assertEqual((answered.answering, answered.remaining), (False, 3))
        self.assertEqual(answered.view.state.snapshot.tick, 7)  # the plant had waited
        self.assertEqual([lock.job for lock in answered.view.state.settings.locks], [job])
        self.assertEqual((run.worked, run.ended), (10, "Finished."))
        text, _, _, moved, held, reply = message.events
        self.assertEqual((text.text, reply.text), ("On it.", "It is next now."))
        self.assertFalse(message.unsuccessful(moved))
        self.assertTrue(message.unsuccessful(held))  # there is no such job

    def test_runs_that_claude_and_the_person_set_pause_and_replace(self):
        worker = self.make_worker(
            tool_calls(("start_autopilot", {"ticks": 5})), AIMessage("They run now."),
            tool_calls(("pause_autopilot", {})), AIMessage("Paused."),
            OVERLOADED,
        )  # fmt: skip
        self.at_tick(2, lambda: worker.send("Make that 5 ticks"))
        self.at_tick(4, lambda: worker.send("Stop"))
        worker.start(10)
        first, _, second, _ = self.rest(worker).entries

        self.assertEqual((first.worked, first.ended), (3, "Replaced by a new run."))
        self.assertEqual((second.first, second.asked, second.worked), (3, 5, 2))
        self.assertEqual((second.ended, self.loop.remaining), ("Paused by Claude.", 0))

        self.at_tick(6, lambda: worker.start(20))
        self.at_tick(8, worker.pause)
        worker.start(10)
        *_, replaced, last = self.rest(worker).entries
        self.assertEqual((replaced.worked, replaced.ended), (2, "Replaced by a new run."))
        self.assertEqual((last.first, last.worked, last.ended), (7, 2, "Paused by you."))

        with self.assertLogs("digital_factory.agent", "ERROR"):
            worker.send("Hello")  # Claude's failure is an event of its turn, and no more
            now = self.rest(worker)
        message = now.entries[-1]
        self.assertEqual((now.view.state.snapshot.tick, now.remaining), (9, 0))
        self.assertEqual([event.kind for event in message.events], ["error"])
        self.assertIsNone(now.failure)

    def test_dropping_a_lock_and_releasing_a_job_are_lines_and_so_is_what_is_refused(self):
        worker = self.make_worker()
        locked, held = self.waiting()[:2]
        machine = next(j.machine for j in self.plant.snapshot().jobs if j.id == locked)
        self.loop.change(Action("move_job", {"job": locked, "machine": machine, "position": 0}))
        self.loop.change(Action("hold_job", {"job": held}))

        for _ in range(2):
            worker.drop_lock(locked)
            worker.release(held)
        now = self.rest(worker)

        self.assertEqual(now.view.state.settings.locks, ())
        self.assertNotIn("held", {job.state for job in now.view.state.snapshot.jobs})
        dropped, released, *refused = now.entries
        self.assertRegex(
            dropped.text, rf"^{locked}: lock dropped\. It is on M\d+, .* in tick \d+\.$"
        )
        self.assertRegex(released.text, rf"^{held}: released\. It is on M\d+, ")
        self.assertEqual((dropped.refused, released.refused), (False, False))
        lines = [f"{locked} isn't locked any more.", f"Job {held} isn't held."]
        self.assertEqual(refused, [Line(text, refused=True) for text in lines])

    def test_where_the_orders_end_the_run_ends_and_nothing_more_is_worked(self):
        worker = self.make_worker()

        def end(ticks):
            raise ValueError("The orders end here.")

        self.at_tick(1, lambda: setattr(self.plant, "check_run", end))
        worker.start(10)
        worker.wait(SECONDS)
        worker.step()
        worker.start(5)
        now = self.rest(worker)

        run, step, start = now.entries
        self.assertEqual((run.worked, run.ended), (2, "The orders end here."))
        self.assertEqual((step.refused, start.refused), (True, True))
        self.assertIn("The orders end here.", step.text)
        self.assertIsNone(now.failure)

    def test_a_failure_of_the_plant_or_the_planner_is_published_and_ends_everything(self):
        def tick_fails(worker):
            self.at_tick(2, lambda: worker.send("Hello"))
            self.at_tick(2, broken)
            worker.start(5)

        def planner_fails_in_a_tool_of_claudes(worker):
            job = self.waiting()[0]
            self.llm.replies += [tool_calls(("hold_job", {"job": job})), AIMessage("Held.")]
            self.loop.planner = SimpleNamespace(name="broken", plan=broken)
            worker.send(f"Hold {job}")

        for fail, tick in ((tick_fails, 2), (planner_fails_in_a_tool_of_claudes, 0)):
            with self.subTest(fail.__name__), self.assertLogs("digital_factory", "ERROR") as logs:
                worker = self.make_worker()
                fail(worker)
                now = self.rest(worker)

                self.assertIn(f"At tick {tick} the planner or the plant failed", now.failure)
                self.assertIn("the feed is down", now.failure)
                self.assertIn("Traceback", logs.output[-1])
                message = now.entries[-1]  # in the first case it was still waiting
                self.assertEqual((message.over, message.events[-1].kind), (True, "error"))
                if isinstance(now.entries[0], Ticks):
                    self.assertIn("Stopped: the planner or the plant failed", now.entries[0].ended)
                worker.step()
                worker.send("Hello?")
                self.assertIs(self.rest(worker), now)

    def test_a_request_is_taken_between_two_ticks_and_the_thread_ends_with_its_worker(self):
        before = set(threading.enumerate())
        worker = self.make_worker(pace=600.0)
        (thread,) = set(threading.enumerate()) - before
        worker.start(5)
        self.assertTrue(worker.wait(SECONDS, lambda now: now.run and now.run.worked == 1))
        worker.step()  # long before the next tick is due
        self.assertTrue(worker.wait(SECONDS, lambda now: now.run and now.run.worked == 2))
        self.assertTrue(worker.published.busy)

        plant = weakref.ref(self.plant)
        del worker, self.plant, self.loop
        thread.join(SECONDS)
        self.assertFalse(thread.is_alive())
        gc.collect()  # the operator and its graph refer to each other
        self.assertIsNone(plant())


if __name__ == "__main__":
    unittest.main()
