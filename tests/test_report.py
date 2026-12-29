"""Tests for the evaluation report, on a small synthetic runs folder: nothing here reads the real
runs or calls Claude."""

import contextlib
import io
import json
import re
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from digital_factory.evaluation import report_runs
from digital_factory.evaluation.__main__ import _parser, main
from digital_factory.evaluation.report import write_report
from digital_factory.evaluation.report_measured import PLANNER_WORDS
from digital_factory.evaluation.report_planners import MORE_SEEDS
from digital_factory.evaluation.report_review import CHANGE_WORDS
from digital_factory.evaluation.report_runs import NoRuns
from digital_factory.plant.config import CHANGE_KINDS
from digital_factory.policies.policy_files import MODELS
from digital_factory.policies.registry import PLANNER_NAMES

OPUS, HAIKU = "claude-opus-5-5", "claude-haiku-5-5"
REVIEW = f"agent-{OPUS}-with-family_batch"
RULE, HAND_SET, RL = "planner-family_batch", "planner-hand_set", "planner-rl"


def result(
    config,
    who,
    seed,
    profit,
    on_time=80.0,
    fill=60.0,
    ticks=50,
    stock=50.0,
    penalties=100.0,
    materials=1000.0,
):
    """A run's result.json as the harness writes it, with the fields the report reads."""
    data = {
        "config": config,
        "seed": seed,
        "who": who,
        "model": None,
        "planner": who.removeprefix("planner-"),
        "paid": False,
        "ticks": ticks,
        "complete": True,
        "metrics": {
            "profit": profit,
            "revenue": 2 * profit,
            "penalties": penalties,
            "materials_cost": materials,
            "orders_placed": 10,
            "on_time_delivery_pct": on_time,
            "fill_rate_pct": fill,
            "orders_lost": 4,
            "orders_cancelled": 0,
            "average_stock": stock,
            "changeover_ticks": 3.0,
            "claude_changes": dict.fromkeys(CHANGE_KINDS, 0),
        },
        "tokens": None,
        "cost": 0.0,
        "commit": "aaaaaaaaaa",
        "uncommitted_changes": False,
        "finished_at": "2026-12-22T06:00:00+00:00",
    }
    if who.startswith("planner-"):
        return data
    data["metrics"]["claude_changes"]["move_job"] = 7
    return data | {
        "model": OPUS,
        "paid": True,
        "planner": "family_batch",
        "tokens": {"requests": 12, "largest_prompt": 1500},
        "cost": 0.5,
        "failed_turns": 0,
        "driver": "family_batch" if who.startswith("shadow-") else None,
        "comparison": {"ticks": 50, "unchanged_pct": 26.0, "refused": 0},
        "commit": "bbbbbbbbbb",
    }


def message(number, prompt, answer="the same", asked=None, reply="Done.", why=()):
    """A message of a check of the chat, with one call of a tool."""
    change = {"kind": "hold_job", "args": {"job": "J1"}}
    return {
        "number": number,
        "asks": f"question {number}",
        "prompt": prompt,
        "asked": change if asked else None,
        "actions": [{**change, "ok": True}] if asked else [],
        "tool_calls": [{"tool": "explain_job", "args": {"job": "J1"}, "result": answer}],
        "said_before": [],
        "reply": reply,
        "before": {"health": {"M01": 50.0}},
        "seconds": 2.0,
        "cost": 0.01,
        "why": list(why),
        "passed": not why,
    }


def chat(model, messages, commit="cccccccccc"):
    """A check's result.json as `chat_check.py` writes it, with the fields the report reads."""
    return {
        "config": "small",
        "seed": 0,
        "who": f"chat-{model}",
        "model": model,
        "planner": "rl",
        "paid": True,
        "ticks": 20,
        "complete": True,
        "passed": sum(one["passed"] for one in messages),
        "failed_turns": 0,
        "tokens": {"requests": 5, "largest_prompt": 1700},
        "cost": 0.03,
        "messages": messages,
        "commit": commit,
        "uncommitted_changes": False,
        "finished_at": "2026-12-28T06:00:00+00:00",
        "rechecked": {"commit": "dddddddddd"},
    }


class ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name) / "runs"
        self.out = Path(folder.name) / "docs" / "evaluation.md"
        self.store_planners([900.0, 7100.0], [800.0, 3200.0], [1000.0, 3000.0])

    def store(self, data):
        length = "" if data["ticks"] == 50 else f"__{data['ticks']}ticks"
        folder = self.runs / f"{data['config']}__{data['who']}__seed{data['seed']}{length}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(data))

    def store_planners(self, rl, hand_set, rule, first=0, ticks=50, config="small", **of_rl):
        """The three planners compared, by default with a lower fill rate of the RL planner."""
        measures = {"fill": 45.0, "on_time": 95.0, "stock": 30.0, "penalties": 10.0} | of_rl
        for seed, profits in enumerate(zip(rl, hand_set, rule, strict=True), first):
            self.store(result(config, RL, seed, profits[0], ticks=ticks, **measures))
            by_hand = {"fill": 50.0, "on_time": 94.0}
            self.store(result(config, HAND_SET, seed, profits[1], ticks=ticks, **by_hand))
            self.store(result(config, RULE, seed, profits[2], ticks=ticks))

    def report(self):
        write_report(self.runs, self.out)
        return self.out.read_text()

    def assert_all_in(self, text, *parts):
        self.assertEqual([part for part in parts if part not in text], [])

    def test_the_rl_planner_against_the_others_with_the_seeds_where_it_is_worse(self):
        self.assert_all_in(
            self.report(),
            "| `rl`, the RL planner | $4,000 | 45.0% | 95.0% | 4 | 3 | $900 | $7,100 |",
            "- **Against `family_batch`:** $2,000 more profit a run (100.0% more: $4,000 against "
            "$2,000), at a fill rate 15.0 points lower (45.0% against 60.0%). It earned more on 1 "
            "of 2 seeds; seed by seed, from $100 less to $4,100 more. **It earned less on seed 0 "
            "($100 less).**",
            "On seed 0 the RL planner earned less than `family_batch`.",
            "less than `family_batch` on 1 of 2 seeds of the small plant (seed 0 is one)",
            "| small | 50 | 0-1 | 45.0% / 50.0% / 60.0% | 30 / 50 / 50 | 95.0% / 94.0% / 80.0% |",
            "**What that doesn't explain.** `hand_set` was about as punctual",
            "| small | 50 | 0-1 | +$2,000 (+100.0%) | -15.0 points | $0 (+0.0%) | -10.0 points |",
            "**Kept apart:** the runs in this report are on seeds 0-1.",
        )

    def test_a_clear_lead_is_told_as_one_and_what_the_runs_do_not_bear_out_goes(self):
        self.store_planners([1500.0, 3600.0], [900.0, 3000.0], [1000.0, 3100.0])
        text = self.report()
        self.assert_all_in(
            text,
            "**The RL planner clearly earned more than `family_batch`, a fixed rule, on the small "
            "plant, but sold less from stock.**",
            "**What it gets for that.** Against `family_batch` it kept less stock",
            "one that is 12 ticks late is cancelled",
        )
        self.assertNotIn("A single run can go the other way", text)
        self.store_planners([1500.0, 3600.0], [900.0, 3000.0], [1000.0, 3100.0], fill=70.0)
        text = self.report()
        self.assertIn("at a fill rate 10.0 points higher (70.0% against 60.0%)", text)
        for gone in ("sold less from stock", "The stock sales the RL planner loses", MORE_SEEDS):
            self.assertNotIn(gone, text)
        self.store_planners([1500.0, 3600.0], [900.0, 3000.0], [1000.0, 3100.0], on_time=70.0)
        self.assertNotIn("What it gets for that", self.report())

    def test_runs_that_do_not_fit_are_left_out_and_a_loss_is_told_in_dollars(self):
        self.store_planners([1500.0, 3600.0], [900.0, 3000.0], [1000.0, 3100.0])
        self.store(result("small", "planner-first_come", 1, 500.0))
        self.store(result("small", RULE, 7, 500.0, fill=None))
        text = self.report()
        self.assert_all_in(
            text,
            "**The RL planner clearly earned more than `family_batch`",
            "didn't all run: `small__planner-first_come__seed1`.",
            "Without orders from stock, or without any that fell due: `small__planner-family",
        )
        self.store_planners([500.0, 700.0], [100.0, 100.0], [-1000.0, -900.0])
        self.assertIn("$1,550 more profit a run ($1,550 more: $600 against -$950)", self.report())

    def test_a_first_lead_that_other_seeds_and_longer_runs_do_not_bear_out(self):
        rule = [1000.0, 1100.0]
        self.store_planners([2000.0, 2110.0], [1000.0, 1100.0], rule)
        for seed in (0, 1):  # every planner ran these seeds, so they are a set apart
            for who in ("planner-first_come", "planner-earliest_due"):
                self.store(result("small", who, seed, 500.0))
        self.store_planners([1010.0, 1080.0], [1000.0, 1100.0], rule, first=2000)
        long = ([9000.0, 9900.0], [9900.0, 9100.0], [8000.0, 8000.0])
        self.store_planners(*long, first=2000, ticks=200)
        text = self.report()
        self.assert_all_in(
            text,
            "**Don't go by this lead over `family_batch` and `hand_set` alone:**",
            "## 3. More seeds and longer runs",
            "| small | 200 | 2000-2001 | `hand_set` | $9,500 | 50.0% |",
            "**On the small plant it didn't clearly earn more than `hand_set`:** 95.7% more on "
            "seeds 0-1 over 50 ticks, 0.5% less on seeds 2000-2001 over 50 ticks and 0.5% less on "
            "seeds 2000-2001 over 200 ticks, at a fill rate 5.0 points lower.",
            "comes from those seeds more than from the length of the runs",
            "On the small plant the RL planner made 95.7% more on seeds 0-1, and on others 0.5% "
            "less over 50 ticks and 0.5% less over 200 ticks, so the training shows no clear gain "
            "there.",
            "--who rl --seeds 2000-2001 --ticks 200",
        )

    def test_the_training_beside_what_needs_none(self):
        self.store_planners([1500.0, 3600.0], [1400.0, 3400.0], [1000.0, 3100.0])
        facts = json.loads((MODELS / "small.json").read_text())
        untrained = [trials[0]["mean_profit"] for trials in facts["trials"].values()]
        text = self.report()
        self.assertIn("| 0-1 | +$500 (+24.4%) | -15.0 points | +$350 (+17.1%) | -10.0", text)
        self.assertIn(f"for {facts['steps']:,} choices", text)
        better = facts["choosing"]["mean_profit"] > max(untrained)
        most = 100 * (max(untrained) / facts["choosing"]["benchmark_mean_profit"] - 1)
        self.assertIn(f"the best untrained network made {most:+.1f}%", text)
        self.assertIn(f"the training {'adds something' if better else 'shows no clear gain'}", text)
        self.store_planners([9000.0] * 2, [9000.0] * 2, [8000.0] * 2, first=50_000)
        self.assertIn("**Not kept apart:** seeds 50000-50001 of this report's runs", self.report())

    def test_the_check_of_the_chat_with_what_failed_and_what_cannot_be_compared(self):
        wrong = {"reply": "3 are below 60%.", "why": ["no answer bears out: 3 are below 60%"]}
        first = message(1, "How is it?")
        held = message(3, "Hold J1.", asked=True)
        self.store(chat(HAIKU, [first, message(2, "Why is J2 behind J1?"), held]))
        other = [message(1, "How is it?", "changed", **wrong), message(2, "Why is J4 behind J3?")]
        self.store(chat(OPUS, [*other, held], commit="eeeeeeeeee"))
        text = self.report()
        self.assert_all_in(
            text,
            f"| small | `{HAIKU}` | 3 of 3 | $0.030 | $0.010 | 2.0 | 2.0 |",
            "carried out all 2 requests its tools allow, and changed nothing it wasn't asked to",
            f'- `{OPUS}` on the small plant, message 1, "How is it?": it miscounted worn '
            'machines, "3 are below 60%", where 1 is right.',
            "different versions of the code, and the answer of a tool (`explain_job`) changed",
            f'message 2 was "Why is J2 behind J1?" for `{HAIKU}` and "Why is J4 behind J3?" for '
            f"`{OPUS}`, so those answers can't be compared.",
            "| 3 | question 3 | Hold J1. |",
        )
        self.assertNotIn("Reading the replies found", text)  # of the real runs only

    def test_claude_s_review_with_whoever_comes_out_ahead(self):
        self.store_planners([1800.0, 100.0], [800.0, 900.0], [1000.0, 3000.0], fill=50.0)
        self.store(result("small", REVIEW, 0, 1500.0, on_time=90.0, fill=70.0, penalties=20.0))
        text = self.report()
        self.assert_all_in(
            text,
            "The review made $500 more than `family_batch` alone (50.0% more), at a fill rate 10.0 "
            "points higher. The RL planner alone made $300 more than the review, at a fill rate "
            "20.0 points lower. Late orders cost $20 with the review and $100 without, so $80 of "
            "the $500 is late penalties saved. Over seeds 0-1 they cost `family_batch` $100 on",
            "| small | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 26.0% | 0 |",
            "**There is 1 run on the small plant: examples, not proof of a gain.**",
            "$0.010 a tick on the small plant",
            "git diff bbbbbbb aaaaaaa -- configs/small.toml digital_factory/plant",
        )
        self.store(result("small", REVIEW, 0, 400.0))
        text = self.report()
        self.assertIn("The review made $600 less than `family_batch` alone (60.0% less)", text)
        self.assertNotIn("late penalties saved", text.split("## ")[-5])

    def test_the_plant_with_no_stock_is_a_row_of_its_table(self):
        self.store_planners([12_000.0], [11_000.0], [10_000.0], config="large")
        self.store(result("large_no_stock", RULE, 0, 4000.0, fill=0.0))
        text = self.report()
        self.assertNotIn("The large_no_stock plant", text)
        self.assert_all_in(
            text,
            "| `family_batch`, no stock kept | $4,000 | 0.0% |",
            "`family_batch` then made $6,000 less a run than with stock, at a fill rate of 0.0% "
            "against 60.0%.",
        )

    def test_the_stock_covers_in_a_section_that_leaves_the_others_as_they_are(self):
        self.store_planners([1500.0, 3600.0], [900.0, 3000.0], [1000.0, 3100.0])
        self.store(chat(HAIKU, [message(1, "How is it?")]))
        before = self.report()
        # Only 18 has a config file. At 12 a little more is earned than there, but less delivered.
        long = {"first": 2000, "ticks": 200}
        rule = [800.0, 900.0]
        self.store_planners([1000.0, 1100.0], [900.0, 1010.0], rule, config="small_cover6", **long)
        at_12 = {"config": "small_cover12", "fill": 55.0}
        self.store_planners([1200.0, 1310.0], [1100.0, 1200.0], rule, **at_12, **long)
        at_18 = {"config": "small_cover18", "fill": 65.0, "materials": 1500.0}
        self.store_planners([1195.0, 1303.0], [1200.0, 1290.0], rule, **at_18, **long)
        self.store_planners([1400.0, 3480.0], [1390.0, 3490.0], [900.0, 3000.0], **at_18)
        text = self.report()
        self.assert_all_in(
            text,
            "## 4. How much stock to keep",
            "| 6 ticks, as in the config | $1,050 / 45.0% / 95.0% | $955 / 50.0% / 94.0% |",
            "| 12 ticks | $1,255 / 55.0% / 95.0% |",
            "| **18 ticks, chosen** | $1,249 / 65.0% / 95.0% |",
            "by profit alone 18 ticks wasn't the best here. 12 ticks made $6 more a run (0.5% "
            "more, clear), at a fill rate 10.0 points lower. The rule would choose 18 again.",
            "- **The others at 18 ticks against 6:** `hand_set` earned more.",
            "- **The RL planner at 18 ticks against 6:** $199 more profit a run (19.0% more:",
            "clearly earned more over 200 ticks on the small plant, but less over 50 ticks.**",
            "| small | 50 | 0-1 | 6 / 18 | $2,550 / $2,440 | 45.0% / 65.0% | 95.0% / 95.0% | "
            "$1,000 / $1,500 |",
            "Over 50 ticks the RL planner clearly earned less at the chosen cover: 4.3% less on",
            "**On the small plant it no longer clearly earned more than `hand_set`:** 0.0% more "
            "over 50 ticks (not clear) and 0.3% more over 200 ticks (not clear), at a fill rate "
            "15.0 points higher. At 6 ticks its lead was clear",
            "| small, at a stock cover of 6, 12 and 18 ticks | `rl`, `hand_set` and `family_batch`"
            " | 2000-2001 | 200 ticks | 18 |",
            "from 31 stored runs",
            "**The RL planner was trained at a stock cover of 6 ticks,**",
            "**The runs on Claude began at a stock cover of 6 ticks.**",
            "and unless a line says otherwise, the figures are at 6 ticks.",
            "it didn't clearly earn more than the best fixed cover",
            "No stored run is left out.",
        )
        file_of = report_runs._config_file  # a config file for another cover doesn't make it chosen
        with patch.object(
            report_runs, "_config_file", lambda name: file_of(name.replace("cover12", "cover18"))
        ):
            self.assertEqual(self.report(), text)
        self.assertNotIn("were made again for this", text)  # none of them is in another section
        self.assertNotIn("the leftovers explain", text)  # that was measured in other runs
        lines = [line for line in text.splitlines() if " --cover " in line]
        found = [_parser().parse_args(shlex.split(line)[3:]) for line in lines]
        covers = [(args.cover, args.ticks) for args in found if args.who == "rl"]
        self.assertEqual(covers, [(6, 200), (12, 200), (18, 200), (18, 50)])
        old, new = (dict(re.findall(r"## \d+\. (.+)\n([^#]+)", one)) for one in (before, text))
        changed = [title for title, body in old.items() if new[title] != body]
        seeds_named = ["What was measured", "How the RL planner was trained"]
        self.assertEqual(changed, [*seeds_named, "Limits", "How to reproduce"])

    def test_runs_that_cannot_be_compared_are_left_out_by_name(self):
        self.store(result("small", REVIEW, 0, 11_111.0) | {"complete": False})
        self.store(result("small", "planner-earliest_due", 0, 22_222.0, ticks=12))
        self.store(result("small", REVIEW, 1, 33_333.0) | {"paid": False})
        self.store(result("small", "planner-first_come", 7, 44_444.0))
        self.store(result("small", f"shadow-{OPUS}-vs-family_batch", 0, 55_555.0))
        self.store(result("small", REVIEW, 9, 66_666.0))
        self.store(result("other", RL, 0, 77_777.0))
        self.store(result("small_cover12", RL, 0, 88_888.0))
        self.store(result("small_cover18", REVIEW, 0, 99_999.0))
        self.store_planners([800_008.0], [800_008.0], [800_008.0], config="small_cover9")
        text = self.report()
        self.assert_all_in(
            text,
            f"- Incomplete: `small__{REVIEW}__seed0`.",
            "- Shorter than 50 ticks: `small__planner-earliest_due__seed0__12ticks`.",
            f"- By a stand-in for Claude: `small__{REVIEW}__seed1`.",
            "- On seeds that the planners compared here didn't all run: `small__planner-first_come"
            "__seed7` and `small_cover12__planner-rl__seed0`.",
            f"- In shadow mode, where the planner alone runs the plant: `small__shadow-{OPUS}",
            f"- By Claude on a plant or seed that the planners didn't run: `small__{REVIEW}__s",
            "- On a plant that isn't in `configs/`: `other__planner-rl__seed0`.",
            f"- By Claude at a stock cover set for the whole plant: `small_cover18__{REVIEW}__s",
            "- At a stock cover, on seeds or a length that the covers aren't compared on: "
            "`small_cover9__planner-family_batch__seed0`, `small_cover9__planner-hand_set__seed0` "
            "and `small_cover9__planner-rl__seed0`.",
        )
        self.assertNotIn("How much stock to keep", text)
        self.assertNotIn("800,008", text)
        self.assertIsNone(re.search(r"\$(\d)\1,\1{3}", text))

    def test_every_command_in_it_can_be_given_as_printed(self):
        for seed in (0, 1):
            self.store(result("small", "planner-first_come", seed, 700.0))
            self.store(result("small", "planner-earliest_due", seed, 700.0))
        self.store_planners([9000.0], [8000.0], [7000.0], first=2000, ticks=200)
        self.store(result("small", REVIEW, 0, 1500.0))
        self.store(chat(HAIKU, [message(1, "How is it?")]))
        command = "python -m digital_factory.evaluation "
        lines = [line for line in self.report().splitlines() if line.startswith(command)]
        found = [_parser().parse_args(shlex.split(line)[3:]) for line in lines]
        self.assertEqual([args.command for args in found], ["run"] * 5 + ["chat", "report"])
        planners = ["planners", "family_batch", "hand_set", "rl", "agent"]
        self.assertEqual([args.who for args in found[:5]], planners)
        self.assertEqual((found[1].seeds, found[1].ticks), ([2000], 200))

    def test_the_command_writes_the_same_bytes_twice_and_needs_a_run(self):
        self.store(result("small", REVIEW, 0, 1500.0))
        self.store(chat(HAIKU, [message(1, "How is it?")]))
        written = []
        for _ in range(2):
            self.assertEqual(self.command(self.runs), 0)
            written.append(self.out.read_bytes())
        self.assertEqual(*written)
        self.assertIn("No stored run is left out.", self.out.read_text())
        with self.assertRaises(NoRuns):
            write_report(self.runs / "none", self.out)
        self.assertEqual(self.command(self.runs / "none"), 1)

    def command(self, runs):
        quiet = io.StringIO()
        with (
            contextlib.redirect_stdout(quiet),
            contextlib.redirect_stderr(quiet),
            self.assertRaises(SystemExit) as done,
        ):
            main(["report", "--runs", str(runs), "--out", str(self.out)])
        return done.exception.code

    def test_every_planner_and_kind_of_change_has_its_words(self):
        self.assertEqual(set(PLANNER_WORDS), set(PLANNER_NAMES))
        self.assertEqual(tuple(CHANGE_WORDS), CHANGE_KINDS)


if __name__ == "__main__":
    unittest.main()
