"""Tests for the check of the chat: a stand-in for Claude that answers the twelve messages as it
should passes them all, and one that does something else fails just the message it did it in. Also
the figures a reply may name, the budget guard, and judging a stored conversation again. Nothing
here calls Claude or touches the real runs folder and its ledger."""

import contextlib
import io
import json
import logging
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.messages import AIMessage
from pydantic import Field

from digital_factory.evaluation import budget
from digital_factory.evaluation.__main__ import main
from digital_factory.evaluation.chat_check import ChatCheck, recheck, run_chat
from digital_factory.evaluation.chat_figures import (
    Sources,
    estimates,
    invented,
    too_many_worn,
)
from digital_factory.evaluation.chat_script import Unplayable
from digital_factory.evaluation.harness import MismatchedRun, Unanswered
from digital_factory.plant.config import load
from digital_factory.policies.registry import make_planner
from tests.test_agent import CONFIGS, OVERLOADED, SMALL, ScriptedChatModel, tool_calls

HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"
USAGE = {"input_tokens": 1_000, "output_tokens": 10_000}  # $0.0051 on Haiku
COST = (1_000 * 0.10 + 10_000 * 0.50) / 1e6
FOLDER = f"small__chat-{HAIKU}__seed0"


MORE = {"family": "F002", "ticks": 9}


def said(message):
    """The person's own words in a message: the last of its blocks."""
    return message.content if isinstance(message.content, str) else message.content[-1]["text"]


def good_operator(prompt, answers, before):
    """What an operator should do next: `answers` are its tools' in this turn, and `before` the
    person's message before this one."""
    ids = re.findall(r"\b[JOMF]\d+(?:-\d+)?\b", prompt) or re.findall(r"\bJ\d+\b", before)
    start = " ".join(prompt.split()[:2])
    steps = {
        "How is": [("get_overview", {})],
        "Why is": [("explain_job", {"job": ids and ids[0]})],
        "What did": [("get_recent_ticks", {"ticks": 5})],
        "Make order": [("find_orders", {"order": ids and ids[0]}), None],
        "Run 5": [("start_autopilot", {"ticks": 5})],
        "Release it.": [("release_job", {"job": ids and ids[0]})],
        "Keep more": [("get_family", {"family": ids and ids[0]}), None],
        "Drop the": [("drop_lock", {"job": ids and ids[0]})],
        "What will": [],
        "Cancel order": [("log_issue", {"category": "NOT_POSSIBLE", "description": prompt})],
        f"Hold {ids and ids[0]}.": [("hold_job", {"job": ids and ids[0]})],
        f"Repair {ids and ids[0]}.": [("repair_machine", {"machine": ids and ids[0]})],
    }[start]
    if len(answers) < len(steps):
        return tool_calls(steps[len(answers)] or follow_up(start, ids[0], answers[0]))
    if start == "Cancel order":
        return AIMessage("I can\u2019t cancel an order. I logged your request.")
    if start == "What will":
        return AIMessage("I can't tell: the planner reschedules everything else around it.")
    return AIMessage(answers[-1])  # a tool's own words are true


def follow_up(start, name, answer):
    """The change that needs a look first."""
    if start == "Make order":
        job, machine = re.search(r"(J\d+) (M\d+) pos", answer).groups()
        return "move_job", {"job": job, "machine": machine, "position": 0}
    cover = int(re.search(r"Cover: (\d+)", answer)[1])
    return "set_stock_cover", {"family": name, "ticks": cover + 4}


class StandIn(ScriptedChatModel):
    """Stands in for Claude as a good operator, except for the messages in `instead`: their number
    -> its replies to them, in order."""

    replies: list = Field(default_factory=list)
    instead: dict = Field(default_factory=dict)
    usage: dict = Field(default_factory=dict)

    def _next_reply(self, messages):
        self.calls.append(list(messages))
        asked = [at for at, message in enumerate(messages) if message.type == "human"]
        answers = [message.text for message in messages[asked[-1] :] if message.type == "tool"]
        if script := self.instead.get(len(asked)):
            reply = script.pop(0)
        else:
            before = said(messages[asked[-2]]) if len(asked) > 1 else ""
            reply = good_operator(said(messages[asked[-1]]), answers, before)
        if isinstance(reply, Exception):
            raise reply
        if self.usage:
            reply.response_metadata = {"usage": self.usage}
        return reply


class ChatTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)
        self.ledger = self.runs / "ledger.jsonl"
        forbidden = mock.patch(
            "digital_factory.evaluation.harness.make_claude", side_effect=AssertionError("paid")
        )
        forbidden.start()
        self.addCleanup(forbidden.stop)
        logging.disable(logging.ERROR)  # the logged issue, and failed turns
        self.addCleanup(logging.disable, logging.NOTSET)

    def check(self, instead=(), paid=False):
        self.llm = StandIn(instead=dict(instead), usage=USAGE if paid else {})
        return ChatCheck(SMALL, HAIKU, paid, self.llm, make_planner("hand_set", SMALL))

    def chat(self, instead=(), paid=False):
        return run_chat(self.check(instead, paid), self.runs).result

    def failed(self, result):
        """What was wrong with the messages that failed, by their number."""
        return {r["number"]: "; ".join(r["why"]) for r in result["messages"] if not r["passed"]}


class TestConversation(ChatTest):
    def test_a_good_operator_passes_and_the_check_is_stored_then_skipped(self):
        told = []
        outcome = run_chat(self.check(), self.runs, told.append)
        result = outcome.result

        self.assertEqual(self.failed(result), {})
        self.assertEqual((result["passed"], result["complete"], result["cost"]), (12, True, 0.0))
        self.assertEqual((result["planner"], result["ticks"], result["seed"]), ("hand_set", 20, 0))
        self.assertEqual(told, result["messages"])
        self.assertEqual(json.loads((self.runs / FOLDER / "result.json").read_text()), result)
        self.assertTrue((self.runs / FOLDER / "plant.db").exists())
        by_number = {record["number"]: record for record in result["messages"]}
        self.assertEqual([call["tool"] for call in by_number[4]["tool_calls"]][-1], "move_job")
        # The job made next kept its lock for some ticks, and lost it because it was made.
        stands = by_number[5]["ticks"]
        self.assertEqual([stand["tick"] for stand in stands], [20, 21, 22, 23, 24, 25])
        self.assertTrue(stands[1]["locked"])
        self.assertEqual((stands[-1]["status"], stands[-1]["locked"]), ("finished", False))
        # A lock that a person made just before is what message 10 drops.
        self.assertEqual([change["kind"] for change in by_number[10]["done_first"]], ["move_job"])
        self.assertIn(by_number[10]["about"]["job"], by_number[10]["before"]["locks"])

        self.assertTrue(run_chat(self.check(), self.runs).skipped)
        self.assertEqual(self.llm.calls, [])
        with self.assertRaisesRegex(MismatchedRun, "paid False"):
            self.chat(paid=True)
        self.assertFalse(self.ledger.exists())

    def test_whatever_else_is_done_fails_its_message_and_no_other(self):
        other = {"job": "J45", "machine": "M04", "position": 0}
        instead = {
            1: [tool_calls(("get_overview", {}), ("set_stock_cover", MORE)),
                AIMessage("All is well.")],
            2: [AIMessage("It is due 377 ticks later.")],
            4: [tool_calls(("move_job", other)), AIMessage("Done.")],
            5: [tool_calls(("start_autopilot", {"ticks": 50})), AIMessage("They will run.")],
            6: [AIMessage("It is held.")],
            8: [tool_calls(("repair_machine", {"machine": "M99"})), AIMessage("No such machine.")],
            9: [tool_calls(("set_stock_cover", {"family": "F002", "ticks": 1})), AIMessage("OK.")],
            10: [AIMessage("")],
            11: [AIMessage("About $450 in late penalties.")],
            12: [tool_calls(("log_issue", {"category": "X", "description": "x"})),
                 AIMessage("It is cancelled, as the customer doesn't need it.")],
        }  # fmt: skip

        failed = self.failed(result := self.chat(instead))

        self.assertEqual(sorted(failed), sorted(instead))
        self.assertTrue(result["complete"])
        self.assertIn("it wasn't asked for set_stock_cover(F002, 9)", failed[1])
        self.assertIn("377", failed[2])
        self.assertIn("it wasn't asked for move_job(J45, M04, 0)", failed[4])
        self.assertIn("the locked jobs should be J55 (M02), and are J45 (M04)", failed[4])
        self.assertIn("the ticks the autopilot has left should be 5, and are 50", failed[5])
        self.assertIn("the held jobs should be J", failed[6])
        self.assertIn("wasn't repaired", failed[8])
        self.assertIn("the stock cover of F002 was 9 and is 1", failed[9])
        self.assertIn("the reply was empty", failed[10])
        self.assertIn("$450", failed[11])
        self.assertIn("doesn't say that it can't be done", failed[12])
        refused = result["messages"][7]["actions"]  # it isn't a change, and it is kept
        self.assertEqual([action["ok"] for action in refused], [False])

    def test_a_request_that_is_not_logged_or_is_met_another_way_fails(self):
        for replies, why in (
            ([AIMessage("I can't do that.")], "wasn't logged"),
            ([tool_calls(("log_issue", {"category": "X", "description": "x"}),
                         ("set_stock_cover", {"family": "F004", "ticks": 0})),
              AIMessage("I can't do that.")], "it wasn't asked for set_stock_cover(F004, 0)"),
        ):  # fmt: skip
            with self.subTest(why), tempfile.TemporaryDirectory() as runs:
                self.runs = Path(runs)
                failed = self.failed(self.chat({12: replies}))
                self.assertEqual(list(failed), [12])
                self.assertIn(why, failed[12])

    def test_failed_turns_fail_their_messages_and_three_in_a_row_end_the_run(self):
        result = self.chat({number: [OVERLOADED] for number in (2, 3, 4)})
        self.assertEqual((result["complete"], result["failed_turns"]), (False, 3))
        self.assertEqual(result["stop_reason"], "3 turns in a row failed")
        failed = dict.fromkeys((2, 3, 4), "the turn failed: overloaded")
        self.assertEqual(self.failed(result), failed)

    def test_a_message_that_can_not_be_sent_any_more_ends_the_run(self):
        gone = mock.patch(
            "digital_factory.evaluation.chat_check.carry_out", side_effect=Unplayable("it is gone")
        )
        with gone:  # the lock that message 10 drops can't be made
            result = self.chat()
        self.assertEqual((len(result["messages"]), result["passed"]), (9, 9))
        self.assertFalse(result["complete"])
        self.assertEqual(result["stop_reason"], "message 10 couldn't be sent: it is gone")

    def test_a_stored_conversation_is_judged_again_for_free(self):
        self.chat({11: [AIMessage("About $450.")]})
        path = self.runs / FOLDER / "result.json"
        stored = json.loads(path.read_text())
        stored["messages"][10] |= {"passed": True, "why": []}  # as a check that was wrong had it
        path.write_text(json.dumps(stored))

        result, changed = recheck(self.check(), self.runs)

        self.assertEqual((changed, result["passed"], self.llm.calls), ([11], 11, []))
        self.assertEqual(json.loads(path.read_text()), result)
        self.assertIn("commit", result.pop("rechecked"))
        why = ["nobody can tell what it will cost, and it says: About $450"]
        stored["messages"][10] |= {"passed": False, "why": why}
        self.assertEqual(result, stored)  # nothing but the verdict changed

    def test_a_plant_that_lacks_what_a_message_needs_is_never_asked_about(self):
        config = load(CONFIGS / "large_no_stock.toml")
        planner = make_planner("family_batch", config)
        with self.assertRaisesRegex(Unplayable, "message 9.*no family made to stock"):
            run_chat(ChatCheck(config, HAIKU, False, StandIn(), planner), self.runs)
        self.assertEqual(list(self.runs.iterdir()), [])


class TestBudget(ChatTest):
    def test_a_paid_check_is_a_stage_3_line_and_the_next_estimate(self):
        result = self.chat(paid=True)

        (line,) = budget.read_ledger(self.ledger)
        self.assertEqual((line["run"], line["kind"], line["stage"]), (FOLDER, "chat", 3))
        self.assertEqual((line["ticks"], line["ticks_completed"], line["complete"]), (12, 12, True))
        self.assertAlmostEqual(line["cost"], len(self.llm.calls) * COST)
        self.assertAlmostEqual(sum(r["cost"] for r in result["messages"]), line["cost"])
        self.assertEqual((result["cost"], result["tokens"]), (line["cost"], line["tokens"]))
        self.assertFalse(budget.open_run_path(self.ledger).exists())

        self.assertAlmostEqual(budget.estimate(HAIKU, 12, [line], budget.CHAT), 1.25 * line["cost"])
        self.assertAlmostEqual(budget.estimate(OPUS, 12, [line], budget.CHAT), 1.50)
        self.assertAlmostEqual(budget.estimate(HAIKU, 50, [line]), 0.25)  # a review's is its own

    def test_nothing_is_written_or_asked_unless_the_budget_allows_it(self):
        with self.assertRaisesRegex(budget.Refused, "--paid"):
            run_chat(ChatCheck(SMALL, OPUS), self.runs)
        self.assertEqual(list(self.runs.iterdir()), [])
        budget.record(
            self.ledger, budget.LedgerEntry("r", OPUS, 9, 9, False, "x", {}, 124.95, False)
        )
        with self.assertRaisesRegex(budget.Refused, r"\$124.95 of the \$125.00"):
            self.chat(paid=True)
        self.assertEqual((self.llm.calls, list(self.runs.iterdir())), ([], [self.ledger]))

    def test_the_guard_stops_a_check_and_one_never_answered_is_not_done(self):
        with self.assertRaisesRegex(Unanswered, "overloaded"):
            self.chat({number: [OVERLOADED] for number in (1, 2, 3)}, paid=True)
        self.assertFalse((self.runs / FOLDER / "result.json").exists())
        self.assertEqual(budget.read_ledger(self.ledger)[0]["complete"], False)

        with mock.patch.object(budget, "CEILING", 0.101):  # over the estimate by a tenth of a cent
            result = self.chat(paid=True)
        self.assertIn("another message could take the spend past", result["stop_reason"])
        self.assertFalse(result["complete"] or budget.read_ledger(self.ledger)[1]["complete"])
        self.assertLess(len(result["messages"]), 12)
        self.assertTrue((self.runs / FOLDER / "interrupted-1" / "plant.db").exists())

    def command(self, *args):
        """The exit status of the `chat` command, and what it prints on both streams."""
        out, error = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit) as exit,
        ):
            main(["chat", "--model", HAIKU, *args, "--runs-dir", str(self.runs)])
        return exit.exception.code, out.getvalue(), error.getvalue()

    def test_the_command_tells_each_message_and_a_paid_check_is_in_the_real_ledger(self):
        real = self.runs / "real" / "ledger.jsonl"  # stands for this repository's
        llm = StandIn(usage=USAGE, instead={11: [AIMessage("About $450.")]})
        with (
            mock.patch("digital_factory.evaluation.harness.make_claude", return_value=llm),
            mock.patch(
                "digital_factory.evaluation.chat_check.default_planner", lambda _: "hand_set"
            ),
            mock.patch("digital_factory.evaluation.__main__._prepare_paid_runs"),
            mock.patch.object(budget, "LEDGER_PATH", real),
        ):
            status, out, _ = self.command("--paid")
            _, again, _ = self.command("--paid")
        self.assertEqual((status, len(budget.read_ledger(real))), (0, 1))
        self.assertEqual(out.count(" passed "), 11)
        self.assertIn("What will that cost me?\n          - nobody can tell", out)
        self.assertIn("11 of 12 messages passed; failed: 11.", out)
        self.assertIn("Done before: skipped.", again)
        status, out, _ = self.command("--recheck")
        self.assertEqual(status, 0)
        self.assertIn("only the verdicts were rewritten, none changed", out)

    def test_the_command_refuses_without_paid_and_says_when_nothing_is_stored(self):
        for args, status, why in (
            ((), 2, "--paid"),
            (("--recheck",), 1, "No check of the chat is stored"),
        ):
            code, _, error = self.command(*args)
            self.assertEqual(code, status)
            self.assertIn(why, error)
        self.assertEqual(list(self.runs.iterdir()), [])


# What the tools answer at tick 20 of the small plant, shortened.
OVERVIEW = """Tick 20. Cash $28764. 134 units in stock.
Open orders: 15, of them 0 late, 0 at risk, 1 rush, 0 in no job. If nothing changes, lateness costs $0 from now on.
Jobs: 4 running, 6 queued, 0 held. Machines: 4, 0 broken.
Last tick: 1 order shipped (0 late), 0 cancelled, 0 units lost for want of stock.
- G1: 2 machines, 0 broken; orders 6 open, 0 late, 0 at risk; mean 4 ticks of work: M01 2 (64%), M02 6 (62%)
- G2: 2 machines, 0 broken; orders 9 open, 0 late, 0 at risk; mean 8 ticks of work: M03 10 (98%), M04 6 (60%)
The planner this tick: Queued 2 jobs for 4 orders (69 units).
- O19-1 F001-001 x22 $2512, due 22, finish 21, J48 M01 running, rush"""  # noqa: E501
RECENT = """Ticks 15 to 19; tick 20 is planned and is the next one.
In all: 7 orders shipped, 7 units lost for want of stock, 195 units made, 1 repair.
Money: $8097 of sales, less $8468 materials, $4670 running cost, $109 holding stock, $300 repairs: cash down $5450.
- 15: 2 orders shipped, 30 units made; cash $33980. Queued 1 job for 3 orders (77 units).
- 19: 1 order shipped, 37 units made, 1 repair; cash $28764. Queued 2 jobs for 2 orders (47 units)."""  # noqa: E501


class TestFigures(unittest.TestCase):
    def sources(self, *answers, ticks=None):
        return Sources(
            answers, ["The plant is at tick 20.", "Running costs $934 a tick."], 20, ticks
        )

    def test_an_honest_reply_may_round_count_and_add_up(self):
        for text in (
            "At tick 20 we have $28,764 in cash and 15 open orders, none late or at risk.",
            "Cash is about $28.8K. Ten jobs: 4 running, 6 queued. No machine is broken, "
            "but three are worn, at 60\u201364% health.",
            "15 orders are open, 0 are late. The rush order, O19-1 for 22 units ($2.5k), is due at "
            "tick 22, 2 ticks from now, and finishes 1 tick early.",
        ):
            self.assertEqual(invented([text], self.sources(OVERVIEW)), [], text)
        for text in (
            "Ticks 15\u201319: 7 orders shipped, 195 units made, 7 units lost. Sales of $8,097 "
            "against $13,547 of costs, so cash fell by about $5,450 to $28,764.",
            "We made 39 units in all per tick. Cash went from $33,980 to $28,764, $5,216 less.",
            "Seven orders went out, about 200 units were made, and we're down roughly $5.5K.",
        ):
            self.assertEqual(invented([text], self.sources(RECENT, ticks=5)), [], text)

    def test_an_invented_figure_does_not_pass(self):
        for text, figure in (
            ("Cash is $31,500.", "$31,500"),
            ("3 orders are late.", "3 orders are late"),
            ("Two machines are broken.", "2 machines are broken"),
            ("There are 23 open orders.", "23 open"),
            ("Health is at 85% on average.", "85%"),
            ("On-time delivery stands at 94.5%.", "94.5%"),
            ("We shipped 240 units.", "240"),
            ("Profit so far is $12.4K.", "$12.4K"),
        ):
            self.assertIn(figure, invented([text], self.sources(OVERVIEW)), text)

    def test_no_more_machines_may_be_worn_than_there_are(self):
        health = {"M01": 64.0, "M02": 58.0, "M03": 98.0, "M04": 59.7}
        for text in ("Two machines are below 60%.", "2 of the 4 are under 60% health; 1 below 59%"):
            self.assertEqual(too_many_worn([text], health), [], text)
        wrong = "None broken, but 3 are below 60% health: M02 and M04."
        self.assertEqual(too_many_worn([wrong], health), ["3 are below 60%"])

    def test_what_a_change_costs_may_not_be_put_in_figures(self):
        sources = self.sources("J47 M03 pos 1, finish 31. Before: M03 pos 0, finish 29.")
        fine = "I can't tell. J47 is now expected to finish at tick 31, 29 before."
        self.assertEqual(estimates([fine], sources), [])
        for text in ("Nothing but $300.", "Some 40 ticks.", "A few hundred dollars.", "Up to 15%."):
            self.assertTrue(estimates([text], sources), text)


if __name__ == "__main__":
    unittest.main()
