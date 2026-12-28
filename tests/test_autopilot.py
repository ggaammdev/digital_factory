"""Offline tests for closed-loop control: a review of the small plant every tick, by the scripted
model of test_agent. Nothing here calls Claude."""

import logging
import unittest

from langchain_core.messages import AIMessage

from digital_factory.agent.autopilot import (
    NOTE_LIMIT,
    ClosedLoop,
    Note,
    closed_loop_stop_reason,
    closed_loop_tick,
    handover,
    review_prompt,
    start_run,
)
from digital_factory.agent.conversation import REFUSAL_TEXT
from tests.test_agent import CLAUDE, OVERLOADED, PLANS, AgentTest, tool_calls

LOOK = tool_calls(("get_overview", {}))
REFUSAL = AIMessage("", response_metadata={"stop_reason": "refusal"})


class TestClosedLoop(AgentTest):
    def run_loop(self, *replies, ticks):
        """Closed-loop control for up to `ticks` ticks: each tick's events, and why it stopped."""
        logging.disable(logging.ERROR)  # a failed turn is logged as an error
        self.addCleanup(logging.disable, logging.NOTSET)
        self.agent, self.loop, steps = self.make_agent(*replies), ClosedLoop(), []
        for step in range(1, ticks + 1):
            steps.append(list(closed_loop_tick(self.agent, self.loop, step, ticks)))
            if reason := closed_loop_stop_reason(self.agent, self.loop):
                return steps, reason
        return steps, None

    def test_each_tick_is_planned_and_reviewed_in_a_conversation_that_carries_only_the_notes(self):
        replies = [reply for n in range(5) for reply in (LOOK, AIMessage(f"Note {n}."))]

        _, reason = self.run_loop(*replies, ticks=5)

        self.assertIsNone(reason)
        self.assertEqual(self.plant.clock, 5)
        self.assertEqual(list(self.rows()), [(t, who) for t in range(5) for who in (PLANS, CLAUDE)])
        self.assertEqual({row["mode"] for row in self.decisions.read()}, {"closed-loop"})
        self.assertEqual((self.loop.reviewed_ticks, self.loop.failed_turns), (5, 0))
        # The first request of each tick: the system instruction and one message, no tool result.
        firsts = self.llm.calls[::2]
        self.assertEqual([[m.type for m in call] for call in firsts], [["system", "human"]] * 5)
        self.assertEqual(firsts[0][1].text, "Autopilot (1 of 5): review this tick's schedule.")
        self.assertEqual(
            firsts[2][1].text,
            "Autopilot (3 of 5): review this tick's schedule.\n\n"
            "Your last notes, oldest first:\n- Tick 0: Note 0.\n- Tick 1: Note 1.",
        )
        # The finished conversations are dropped; the last turn is kept for the caller.
        self.assertEqual(self.agent.checkpointer.storage, {})
        self.assertTrue(self.loop.last_turn.autopilot)
        self.assertEqual(self.loop.last_turn.prompt, firsts[4][1].text)
        self.assertEqual(self.loop.last_turn.events[-1].text, "Note 4.")

    def test_a_failed_turn_leaves_the_schedule_with_its_changes_and_the_plant_moves_on(self):
        job = self.waiting_job()

        steps, reason = self.run_loop(
            tool_calls(("hold_job", {"job": job})), OVERLOADED, REFUSAL, AIMessage("Back."),
            ticks=3,
        )  # fmt: skip

        self.assertIsNone(reason)
        self.assertEqual(self.plant.clock, 3)
        self.assertEqual(
            (self.loop.reviewed_ticks, self.loop.failed_turns, self.loop.failed_in_a_row), (1, 2, 0)
        )
        stood = "The planner's schedule stood, with the 1 change made before the failure."
        self.assertEqual([e.kind for e in steps[0][-2:]], ["error", "fallback"])
        self.assertEqual(steps[0][-1].text, stood)
        self.assertEqual([e.kind for e in steps[1]], ["refusal", "fallback"])
        rows = self.rows()
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0, CLAUDE]["note"], f"The turn failed: overloaded\n{stood}")
        self.assertEqual([a["kind"] for a in rows[0, CLAUDE]["actions"]], ["hold_job"])
        self.assertIn(REFUSAL_TEXT, rows[1, CLAUDE]["note"])
        # The planner's jobs were made while the turn failed, and the change stands.
        self.assertTrue(any(m.last_family for m in self.plant.snapshot().machines))
        self.assertIn((job, "held"), [(j.id, j.state) for j in self.plant.snapshot().jobs])
        self.assertIn(f"- Tick 0: (Your turn failed. {stood})", self.llm.calls[-1][1].text)

    def test_three_failed_turns_in_a_row_stop_the_loop(self):
        steps, reason = self.run_loop(*[OVERLOADED] * 5, ticks=5)

        self.assertEqual(reason, "the agent failed 3 ticks in a row")
        self.assertEqual((len(steps), self.plant.clock, self.loop.failed_turns), (3, 3, 3))
        last = self.loop.last_turn
        self.assertEqual([e.kind for e in last.events], ["error", "fallback"])

    def test_the_persons_next_message_is_told_of_the_ticks_once_and_the_next_run_goes_on(self):
        self.run_loop(*[AIMessage(f"Note {n}.") for n in range(7)], ticks=7)
        self.llm.replies += [AIMessage("I made notes."), AIMessage("Note 8."), AIMessage("Fine.")]

        preface = handover(self.loop)
        self.agent.send_message("What did you do?", preface=preface)

        self.assertIn("the autopilot ran ticks 0 to 6. ", preface)
        self.assertEqual(preface.count("- Tick "), 5)
        self.assertIn("- Tick 6: Note 6.\nThese are the last 5 of 7.", preface)
        sent = self.llm.calls[-1][-1].content
        self.assertEqual([b["text"] for b in sent], [f"{preface}\n\n", "What did you do?"])
        # The conversation keeps it, apart from the person's own words, so it is told once.
        (turn,) = self.agent.turns()
        self.assertEqual((turn.prompt, turn.preface), ("What did you do?", preface))
        self.assertEqual(handover(self.loop), "")

        start_run(self.loop)
        list(closed_loop_tick(self.agent, self.loop, 1, 1))

        self.assertEqual((self.loop.reviewed_ticks, self.plant.clock), (1, 9))
        self.assertIn("- Tick 6: Note 6.", self.llm.calls[-1][-1].text)
        self.agent.send_message("And then?", preface=handover(self.loop))
        told = self.llm.calls[-1][-1].text
        self.assertIn("the autopilot ran tick 8. ", told)
        self.assertNotIn("- Tick 6", told)

    def test_a_failure_of_the_plant_or_the_planner_is_raised_and_not_counted(self):
        def broken(*args):
            raise RuntimeError("the feed is down")

        agent, loop = self.make_agent(AIMessage("Fine.")), ClosedLoop()
        self.plant.apply = broken  # the planner's first action fails
        with self.assertRaisesRegex(RuntimeError, "the feed is down"):
            list(closed_loop_tick(agent, loop, 1, 2))
        self.assertEqual(self.llm.calls, [])  # nothing is planned, so there is nothing to review
        del self.plant.apply
        self.plant.tick = broken
        with self.assertRaisesRegex(RuntimeError, "the feed is down"):
            list(closed_loop_tick(agent, loop, 1, 2))
        self.assertEqual((self.plant.clock, loop.failed_turns), (0, 0))

    def test_the_message_keeps_long_and_empty_notes_short(self):
        prompt = review_prompt(3, 50, [Note(7, "Held J12.\n\n" + "word " * 1000), Note(8, "")])

        first, second = prompt.splitlines()[-2:]
        self.assertTrue(first.startswith("- Tick 7: Held J12. word"))
        self.assertTrue(first.endswith("word ..."))
        self.assertLessEqual(len(first), len("- Tick 7: ") + NOTE_LIMIT)
        self.assertEqual(second, "- Tick 8: (no note)")


if __name__ == "__main__":
    unittest.main()
