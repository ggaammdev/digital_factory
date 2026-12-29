"""Tests for the evaluation harness and the budget guard: stored runs of a planner and of a review
by the scripted model of test_agent, their skip and the refusal of a folder holding another run,
paid runs rehearsed on that model with a ledger of their own, and the command line. Nothing here
calls Claude or touches the real runs folder and its ledger."""

import contextlib
import io
import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from langchain_core.messages import AIMessage

from digital_factory.agent.claude import make_claude
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation import __main__ as cli
from digital_factory.evaluation import budget
from digital_factory.evaluation.__main__ import main, table_row
from digital_factory.evaluation.harness import (
    DEFAULT_TICKS,
    GAPS,
    MismatchedRun,
    RunSpec,
    Unanswered,
    run_agent,
    run_agent_in_shadow,
    run_planner_run,
)
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.registry import PLANNER_NAMES, make_planner
from tests.test_agent import (
    OVERLOADED,
    PLANNER,
    TEXT,
    MockClaudeAPI,
    ScriptedChatModel,
    tool_calls,
)

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")
FIRST_COME = make_planner("first_come", SMALL)
HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"
REVIEWS = {  # what runs a review, and its folder's name on seed 0
    run_agent: f"small__agent-{HAIKU}-with-family_batch__seed0",
    run_agent_in_shadow: f"small__shadow-{HAIKU}-vs-family_batch__seed0",
}
FIELDS = {
    "config",
    "seed",
    "who",
    "model",
    "planner",
    "paid",
    "ticks",
    "ticks_completed",
    "complete",
    "stop_reason",
    "metrics",
    "tokens",
    "cost",
    "commit",
    "uncommitted_changes",
    "finished_at",
}


REVIEW_FIELDS = FIELDS | {"failed_turns", "compaction", "driver", "comparison"}


def ledger_line(model, cost, ticks=50, complete=True, stage=2):
    line = {"run": "r", "model": model, "ticks": ticks, "ticks_completed": ticks}
    line |= {"complete": complete, "cost": cost}
    return line if stage is None else {**line, "stage": stage}


class HarnessTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)

    def test_a_run_is_stored_then_skipped(self):
        spec = RunSpec(SMALL, seed=0, ticks=3)
        first = run_planner_run(spec, FIRST_COME, self.runs)
        folder = self.runs / "small__planner-first_come__seed0__3ticks"
        stored = json.loads((folder / "result.json").read_text())
        self.assertFalse(first.skipped)
        self.assertTrue((folder / "plant.db").exists())
        self.assertEqual(set(stored), FIELDS)
        self.assertEqual(stored["who"], "planner-first_come")
        self.assertEqual((stored["model"], stored["tokens"], stored["cost"]), (None, None, 0))
        self.assertEqual(
            (stored["paid"], stored["complete"], stored["ticks_completed"]), (False, True, 3)
        )
        self.assertEqual(stored["metrics"]["ticks"], 3)
        self.assertIn("on_time_delivery_pct", stored["metrics"])

        second = run_planner_run(spec, FIRST_COME, self.runs)
        self.assertTrue(second.skipped)
        self.assertEqual(second.result, stored)

    def test_a_folder_holding_another_run_is_refused(self):
        run_planner_run(RunSpec(SMALL, seed=0, ticks=2), FIRST_COME, self.runs)
        default = self.runs / "small__planner-first_come__seed0"
        (self.runs / f"{default.name}__2ticks").rename(default)
        with self.assertRaises(MismatchedRun) as raised:
            run_planner_run(RunSpec(SMALL, seed=0, ticks=DEFAULT_TICKS), FIRST_COME, self.runs)
        self.assertIn(default.name, str(raised.exception))
        self.assertIn("ticks 2", str(raised.exception))

    def test_an_interrupted_run_starts_afresh(self):
        folder = self.runs / "small__planner-earliest_due__seed1__2ticks"
        folder.mkdir()
        (folder / "plant.db").write_text("left by an interrupted run")
        outcome = run_planner_run(
            RunSpec(SMALL, seed=1, ticks=2), make_planner("earliest_due", SMALL), self.runs
        )
        self.assertFalse(outcome.skipped)
        self.assertTrue((folder / "interrupted-1" / "plant.db").exists())
        self.assertTrue((folder / "result.json").exists())


def reply(text="Fine.", output=40_000, calls=()):
    """A scripted reply with the API's usage report: on Haiku, 40,000 output tokens cost $0.02."""
    usage = {"input_tokens": 1_000, "output_tokens": output}
    message = tool_calls(*calls, text=text) if calls else AIMessage(text)
    message.response_metadata = {"usage": usage}
    return message


COST = (1_000 * 0.10 + 40_000 * 0.50) / 1e6  # of such a reply


def failed_write(log, *_):
    """Stands for a write to `plant.db` that fails."""
    log.failed_writes += 1


class ReviewTest(unittest.TestCase):
    """Runs of the scripted model. Building Claude's model in the harness fails the test."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)
        self.ledger = self.runs / "ledger.jsonl"
        forbidden = mock.patch(
            "digital_factory.evaluation.harness.make_claude", side_effect=AssertionError("paid")
        )
        self.make_claude = forbidden.start()
        self.addCleanup(forbidden.stop)
        logging.disable(logging.ERROR)  # a failed turn is logged as an error
        self.addCleanup(logging.disable, logging.NOTSET)

    def review(self, run, *replies, ticks=4, paid=False):
        self.llm = ScriptedChatModel(replies=list(replies))
        spec = RunSpec(SMALL, seed=0, ticks=ticks)
        return run(spec, HAIKU, PLANNER, self.runs, paid, self.llm)

    def spend(self, cost):
        budget.record(self.ledger, budget.LedgerEntry("r", OPUS, 9, 9, False, "x", {}, cost, False))

    def ledger_lines(self):
        return budget.read_ledger(self.ledger)


class ReviewRunTest(ReviewTest):
    def test_a_scripted_review_is_stored_free_and_skipped(self):
        alone = run_planner_run(RunSpec(SMALL, 0, 4), PLANNER, self.runs).result
        cover = tool_calls(("set_stock_cover", {"family": "F002", "ticks": 9}))
        for run, name in REVIEWS.items():
            with self.subTest(name):
                script = [cover, *[AIMessage("Fine.")] * 4]
                first = self.review(run, *script)

                stored = json.loads((self.runs / name / "result.json").read_text())
                self.assertEqual(first.result, stored)
                self.assertEqual(set(stored), REVIEW_FIELDS)
                self.assertEqual((stored["model"], stored["planner"]), (HAIKU, "family_batch"))
                self.assertEqual((stored["ticks_completed"], stored["failed_turns"]), (4, 0))
                self.assertEqual((stored["complete"], stored["stop_reason"]), (True, None))
                self.assertEqual((stored["paid"], stored["cost"]), (False, 0.0))
                self.assertEqual(stored["metrics"]["ticks"], 4)
                comparison = stored["comparison"]
                self.assertEqual(comparison["changes"]["set_stock_cover"], 1)
                self.assertEqual((comparison["ticks"], comparison["unchanged_pct"]), (4, 75.0))
                shadow = run is run_agent_in_shadow
                self.assertEqual(stored["driver"], "family_batch" if shadow else None)
                if shadow:
                    self.assertEqual(stored["metrics"], alone["metrics"])
                else:
                    self.assertEqual(stored["metrics"]["claude_changes"]["set_stock_cover"], 1)

                again = self.review(run)  # nothing to answer with
                self.assertTrue(again.skipped)
                self.assertEqual((again.result, self.llm.calls), (stored, []))
                with self.assertRaisesRegex(MismatchedRun, "paid False"):
                    self.review(run, paid=True)  # a stand-in's run doesn't pass for a paid one
                self.assertFalse(self.ledger.exists())

    def test_failed_turns_are_counted_and_three_in_a_row_end_the_run(self):
        result = self.review(run_agent, AIMessage("Fine."), OVERLOADED, AIMessage("Fine.")).result
        # The fourth tick's turn fails too: no reply is left.
        self.assertEqual((result["ticks_completed"], result["failed_turns"]), (2, 2))
        self.assertEqual((result["complete"], result["stop_reason"]), (True, None))

        with tempfile.TemporaryDirectory() as runs:
            self.runs = Path(runs)
            for run, ticks in ((run_agent, 4), (run_agent_in_shadow, 6)):
                result = self.review(run, AIMessage("Fine."), ticks=6).result
                self.assertEqual(result["stop_reason"], "the agent failed 3 ticks in a row")
                self.assertEqual((result["complete"], result["failed_turns"]), (False, 3))
                self.assertEqual(result["metrics"]["ticks"], ticks)  # in shadow mode, to the end

    def test_a_failed_write_makes_the_run_incomplete(self):
        with mock.patch.object(DecisionLog, "record", failed_write):
            result = self.review(run_agent, *[AIMessage("Fine.")] * 2, ticks=2).result
        self.assertEqual((result["complete"], result["stop_reason"]), (False, GAPS))
        self.assertEqual(result["ticks_completed"], 2)


class PaidRunTest(ReviewTest):
    def test_claude_is_never_reached_outside_the_budget_guard(self):
        spec, claude = RunSpec(SMALL, 0, 4), make_claude(OPUS, api_key="mock-key")
        self.spend(124.99)
        for run in REVIEWS:
            for paid, llm, why in (
                (False, None, "--paid"),
                (False, claude, "stand-in"),
                (True, claude, "stand-in"),
                (False, claude.bind(stop=["x"]), "stand-in"),
            ):
                with self.subTest(why), self.assertRaisesRegex(budget.Refused, why):
                    run(spec, OPUS, PLANNER, self.runs, paid, llm)
            # A paid run on Claude counts the real ledger, whatever its runs folder is.
            with (
                mock.patch.object(budget, "LEDGER_PATH", self.ledger),
                self.assertRaisesRegex(budget.Refused, r"\$124.99 of the \$125.00"),
            ):
                run(spec, OPUS, PLANNER, self.runs / "other", True)
            # And a rehearsal never writes to it.
            with (
                mock.patch.object(budget, "LEDGER_PATH", self.ledger),
                self.assertRaisesRegex(budget.Refused, "real ledger"),
            ):
                self.review(run, paid=True)
        self.make_claude.assert_not_called()
        self.assertEqual(list(self.runs.iterdir()), [self.ledger])

    def test_a_paid_run_enters_what_the_api_reports_in_the_real_ledger(self):
        api = MockClaudeAPI([[TEXT], [TEXT]])  # Claude's model class; nothing leaves this process
        self.make_claude.side_effect = lambda model: make_claude(
            model, api_key="mock-key", http_client=api.client()
        )
        real = self.runs / "real" / "ledger.jsonl"  # stands for this repository's
        with (
            mock.patch.object(budget, "LEDGER_PATH", real),
            mock.patch.object(budget, "update_open_run", wraps=budget.update_open_run) as note,
        ):
            result = run_agent(RunSpec(SMALL, 0, 2), OPUS, PLANNER, self.runs, True).result
        # The note of the run in progress: before each request, and after the first tick.
        noted = [call.args[1].tokens["requests"] for call in note.call_args_list]
        self.assertEqual(noted, [0, 1, 1])
        self.assertEqual([request["body"]["model"] for request in api.requests], [OPUS] * 2)
        (line,) = budget.read_ledger(real)
        self.assertAlmostEqual(line["cost"], 2 * (10 * 4.00 + 5 * 20.00) / 1e6)
        self.assertEqual((result["cost"], result["tokens"]), (line["cost"], line["tokens"]))
        self.assertEqual((result["paid"], result["complete"], line["complete"]), (True, True, True))
        self.assertFalse(self.ledger.exists())

    def test_a_paid_run_that_breaks_off_is_in_the_ledger_and_starts_afresh(self):
        work = EmulatedPlant.tick

        def tick(plant):
            if plant.clock == 1:
                raise KeyboardInterrupt
            work(plant)

        for run, name in REVIEWS.items():
            with self.subTest(name):
                self.ledger.unlink(missing_ok=True)
                with (
                    mock.patch.object(EmulatedPlant, "tick", tick),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    self.review(run, *[reply()] * 4, paid=True)
                (line,) = self.ledger_lines()
                self.assertEqual((line["run"], line["model"], line["stage"]), (name, HAIKU, 3))
                self.assertEqual(line["kind"], "review")
                self.assertEqual((line["ticks"], line["ticks_completed"]), (4, 2))
                self.assertEqual(line["stop_reason"], "the run was interrupted")
                self.assertFalse(line["complete"])
                self.assertAlmostEqual(line["cost"], 2 * COST)
                self.assertFalse(budget.open_run_path(self.ledger).exists())
                self.assertFalse((self.runs / name / "result.json").exists())

                result = self.review(run, *[reply()] * 4, paid=True).result
                self.assertTrue((self.runs / name / "interrupted-1" / "plant.db").exists())
                self.assertTrue(result["complete"])
                self.assertAlmostEqual(result["cost"], 4 * COST)
                tokens = result["tokens"]
                self.assertEqual((tokens["requests"], tokens["largest_prompt"]), (4, 1_000))
                self.assertAlmostEqual(self.ledger_lines()[1]["cost"], result["cost"])
                self.assertTrue(self.review(run, paid=True).skipped)
                self.assertEqual(len(self.ledger_lines()), 2)

    def test_the_guard_stops_a_run_in_the_middle_of_a_turn(self):
        look = reply("", calls=[("get_overview", {})])
        for run, ticks in ((run_agent, 2), (run_agent_in_shadow, 4)):
            with self.subTest(run.__name__):
                self.ledger.unlink(missing_ok=True)
                self.spend(124.91)
                # Two requests fit, at $0.02 each: a third could pass $125.00, since its reply
                # could cost $0.04 (16,000 tokens at Haiku's highest price) on top of $0.02.
                result = self.review(run, reply(), *[look] * 9, paid=True).result
                self.assertEqual(len(self.llm.calls), 2)
                self.assertFalse(result["complete"])
                self.assertIn("past the $125.00 ceiling", result["stop_reason"])
                self.assertEqual((result["ticks_completed"], result["failed_turns"]), (1, 1))
                self.assertEqual(result["metrics"]["ticks"], ticks)
                self.assertLess(budget.spent(self.ledger_lines()), budget.CEILING)

    def test_a_run_whose_tokens_are_not_reported_stops(self):
        result = self.review(run_agent, *[AIMessage("Fine.")] * 4, paid=True).result
        self.assertEqual((result["ticks_completed"], result["complete"]), (1, False))
        self.assertIn("didn't report", result["stop_reason"])
        self.assertIsNone(budget.measured_cost_per_turn(HAIKU, self.ledger_lines()))

    def test_a_failed_write_stops_a_paid_run_and_one_at_the_start_costs_nothing(self):
        for run in REVIEWS:
            with (
                self.subTest(run.__name__),
                mock.patch.object(History, "log_run_info", failed_write),
                self.assertRaisesRegex(budget.Refused, "can't be written"),
            ):
                self.review(run, reply(), paid=True)
            self.assertEqual((self.llm.calls, self.ledger_lines()), ([], []))
            self.assertIsNone(budget.read_open_run(self.ledger))
        for run in REVIEWS:
            with (
                self.subTest(run.__name__),
                mock.patch.object(DecisionLog, "record", failed_write),
            ):
                result = self.review(run, *[reply()] * 4, paid=True).result
                self.assertEqual((len(self.llm.calls), result["stop_reason"]), (1, GAPS))

    def test_a_paid_run_that_claude_never_answered_is_not_done(self):
        for run, name in REVIEWS.items():
            with self.subTest(name):
                self.ledger.unlink(missing_ok=True)
                with self.assertRaisesRegex(Unanswered, "failed with: overloaded"):
                    self.review(run, *[OVERLOADED] * 3, paid=True)
                (line,) = self.ledger_lines()
                self.assertEqual((line["cost"], line["complete"]), (0.0, False))
                self.assertFalse((self.runs / name / "result.json").exists())
                self.assertTrue(self.review(run, *[reply()] * 4, paid=True).result["complete"])


class BudgetTest(unittest.TestCase):
    def test_a_killed_run_holds_up_the_next_until_it_is_settled(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "ledger.jsonl"
            entry = budget.LedgerEntry("r", HAIKU, 12, 0, False, "killed", {}, 0.0, False)
            budget.open_run(ledger, entry)
            budget.update_open_run(ledger, replace(entry, cost=0.5))  # and then it is killed
            with self.assertRaisesRegex(budget.Refused, "--settle"):
                budget.check(HAIKU, 12, ledger)
            with self.assertRaisesRegex(budget.Refused, "--settle"):
                budget.open_run(ledger, entry)
            self.assertEqual(budget.settle(ledger)["cost"], 0.5)
            self.assertIsNone(budget.settle(ledger))
            self.assertAlmostEqual(budget.check(HAIKU, 12, ledger).spent_before, 0.5)

    def test_the_next_request_may_bring_the_longest_reply(self):
        guard = budget.RunGuard(OPUS, estimate=6.0, spent_before=124.67, turns=50)
        self.assertIsNone(guard.stop_reason([]))
        guard.check_request([])  # 16,000 output tokens at $20 a million: $0.32
        guard.spent_before = 124.69
        self.assertIn("another tick", guard.stop_reason([]))
        with self.assertRaisesRegex(budget.Refused, "another request"):
            guard.check_request([])

    def test_the_spend_counts_every_stage_and_new_lines_are_stage_3(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "ledger.jsonl"
            ledger.write_text(
                json.dumps(ledger_line("claude-opus-5-5", 20.0, 72, stage=None)) + "\n"
            )
            entry = budget.LedgerEntry("r", "claude-haiku-5-5", 12, 12, True, None, {}, 0.5, False)
            budget.record(ledger, entry)
            entries = budget.read_ledger(ledger)
            self.assertEqual(entries[-1]["stage"], 3)
            self.assertAlmostEqual(budget.spent(entries), 20.5)
            by_stage = {1: (20.0, 1), 2: (0.0, 0), 3: (0.5, 1)}
            self.assertEqual(budget.spent_by_stage(entries), by_stage)
            budget.record(ledger, replace(entry, cost=104.6))  # $125.10 spent
            with self.assertRaises(budget.Refused):
                budget.check("claude-haiku-5-5", 12, ledger)

    def test_the_estimate_uses_the_measured_cost_once_there_is_one(self):
        opus = "claude-opus-5-5"
        stage_1 = [ledger_line(opus, 3.0, 72, stage=None)]
        self.assertAlmostEqual(budget.estimate(opus, 50, stage_1), 6.00)
        self.assertAlmostEqual(budget.estimate("claude-haiku-5-5", 12, stage_1), 0.06)
        entries = [
            *stage_1,
            ledger_line(opus, 2.0, 50),  # $0.04 a tick
            ledger_line(opus, 0.6, 12),  # $0.05 a tick: the largest
            ledger_line(opus, 9.0, 50, complete=False),
            ledger_line(opus, 1.2, 12, stage=3) | {"kind": "chat"},  # $0.10 a message
        ]
        self.assertAlmostEqual(budget.estimate(opus, 50, entries), 0.05 * 50 * 1.25)
        self.assertAlmostEqual(budget.estimate(opus, 12, entries, budget.CHAT), 1.2 * 1.25)


class CommandLineTest(unittest.TestCase):
    def command(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exit:
            main(list(args))
        return exit.exception.code, out.getvalue()

    def test_run_and_budget(self):
        with tempfile.TemporaryDirectory() as runs:
            args = ("--config", str(ROOT / "configs" / "small.toml"), "--runs-dir", runs)
            run = ("run", "--who", "family_batch", "--seeds", "0-1", "--ticks", "2", *args)
            code, out = self.command(*run)
            self.assertEqual(code, 0)
            self.assertEqual(out.count("planner-family_batch"), 3)  # two rows and a summary
            code, out = self.command(*run)
            self.assertEqual(out.count("done before: skipped"), 2)
            (Path(runs) / "ledger.jsonl").write_text(json.dumps(ledger_line("x", 1.5)) + "\n")
            code, out = self.command("budget", "--runs-dir", runs)
            self.assertEqual(code, 0)
            self.assertIn("$1.50 of $125.00 spent", out)
            for told in ("Stage 2: $1.50", "Stage 3: $0.00", "opus-5-5: $6.00", "opus-5-5: $1.50"):
                self.assertIn(told, out)

    def test_planners_runs_every_planner_and_rl_only_with_a_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            bare = Path(folder) / "bare.toml"  # the small plant under a name without a policy
            bare.write_text(f'extends = "{ROOT / "configs" / "small.toml"}"\nname = "bare"\n')
            for config, name in ((ROOT / "configs" / "small.toml", "small"), (bare, "bare")):
                runs = Path(folder) / f"runs-{name}"
                args = ("--config", str(config), "--ticks", "1", "--runs-dir", str(runs))
                code, out = self.command("run", "--who", "planners", *args)
                self.assertEqual(code, 0)
                left_out = {"rl"} if name == "bare" else set()
                wanted = {
                    f"{name}__planner-{p}__seed0__1ticks" for p in {*PLANNER_NAMES} - left_out
                }
                self.assertEqual({run.name for run in runs.iterdir()}, wanted)
                self.assertEqual(
                    "rl is left out: the plant 'bare' has no policy" in out, bool(left_out)
                )

    def test_planners_run_at_another_stock_cover_and_nothing_else_does(self):
        with tempfile.TemporaryDirectory() as folder:
            runs, covered = Path(folder) / "runs", Path(folder) / "covered.toml"
            small = ROOT / "configs" / "small.toml"
            covered.write_text(f'extends = "{small}"\nname = "small_cover12"\n')
            args = ("--ticks", "1", "--runs-dir", str(runs))
            for wrong, why in (
                (("run", "--who", "agent", "--cover", "9"), "not for --who agent"),
                (("run", "--who", "rl", "--cover", "-1"), "must be zero or more"),
                (("run", "--who", "rl", "--cover", "1.5"), "invalid int value"),
                (("run", "--who", "rl", "--cover", "9", "--config", str(covered)), "already has"),
                (("shadow", "--cover", "9"), "unrecognized arguments"),
            ):
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    self.assertEqual(self.command(*wrong, *args), (2, ""))
                self.assertIn(why, error.getvalue())
            self.assertFalse(runs.exists())

            code, _ = self.command("run", "--who", "rl", "--cover", "9", *args)
            self.assertEqual(code, 0)
            (run,) = runs.iterdir()
            self.assertEqual(run.name, "small_cover9__planner-rl__seed0__1ticks")
            stored = json.loads((run / "result.json").read_text())
            self.assertEqual(stored["config"], "small_cover9")

    def test_without_a_config_the_harness_runs_the_published_plant(self):
        args = cli._parser().parse_args(["run", "--who", "planners"])
        self.assertEqual(args.config.name, "small")  # the app starts on small_cover18

    def test_a_run_on_claude_without_paid_exits_with_2_and_does_nothing(self):
        with tempfile.TemporaryDirectory() as runs:
            for command in (("run", "--who", "agent"), ("shadow",)):
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    code, out = self.command(*command, "--runs-dir", runs)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("--paid", error.getvalue())
            self.assertEqual(list(Path(runs).iterdir()), [])

    def test_a_run_claude_never_answered_exits_with_1_and_says_why(self):
        args, error = cli._parser().parse_args(["run", "--who", "agent"]), io.StringIO()
        unanswered = mock.patch.object(cli, "run_agent", side_effect=Unanswered("Logged out."))
        with (
            unanswered,
            contextlib.redirect_stderr(error),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.run(args), 1)
        self.assertEqual(error.getvalue(), "Stopped: Logged out.\n")


class ReviewRowTest(ReviewTest):
    def test_a_review_s_row_shows_its_changes_failures_and_cost(self):
        cover = reply(calls=[("set_stock_cover", {"family": "F002", "ticks": 9})])
        outcome = self.review(run_agent, cover, reply(), OVERLOADED, ticks=2, paid=True)
        cells = table_row(outcome).split()
        self.assertEqual(cells[:3], [f"agent-{HAIKU}-with-family_batch", "0", "1/2"])
        self.assertEqual(cells[-4:], ["1", "0", "1", "$0.04"])


if __name__ == "__main__":
    unittest.main()
