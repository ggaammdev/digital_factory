"""Tests for the planners that decide again every tick: the choices of a tick, what a locked job
uses, the moves a plan makes, and what each planner says of a job. Hand-made states on the small
plant (12 units a tick, a tick to change over; F001 and F002 in G1 on M01 and M02) or on the tiny
plant of `tests.test_plant` (5 units a tick)."""

import random
import unittest
from dataclasses import replace

import numpy as np

from digital_factory.decision_log import DecisionLog
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action
from digital_factory.policies.base import PlannerSettings, plan_and_apply
from digital_factory.policies.locks import Lock, add_lock
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.registry import DISPATCH_PLANNERS, make_planner
from digital_factory.policies.sequence import (
    CANDIDATES,
    EARLY_REPAIR_HEALTH,
    EARLY_REPAIR_WORK,
    FEATURES,
    OBSERVATION_SIZE,
    SHARED_FEATURES,
    HandSet,
    choices,
    decide,
)
from tests.test_planners import (
    SETTINGS,
    SMALL,
    job,
    machine,
    one_machine_for_two_families,
    queued,
    repaired,
    snapshot,
    two_families,
)
from tests.test_plant import ROOT, PlantTest

PLANTS = {name: load(ROOT / "configs" / f"{name}.toml") for name in ("small", "large")}
HAND_SET = HandSet()


def waiting(id, sku="F001-001", due=None, qty=6, machine="M01", state="queued"):
    """A job of `qty` units (6: half a tick) that waits on a machine, due at tick `due`."""
    return replace(job(id, machine, sku, state, finish=0, qty=qty), due_at=due)


def moved(plan):
    """The plan's moves: job -> (machine, position)."""
    moves = [action.args for action in plan.actions if action.kind == "move_job"]
    return {args["job"]: (args["machine"], args["position"]) for args in moves}


class SequenceTest(unittest.TestCase):
    def machines(self, **changes):
        """The small plant's machines, all of which made F001 or F003 last; `changes` are those
        of M01."""
        made = {"G1": "F001", "G2": "F003"}
        idle = [
            replace(machine(m.name, m.group), last_family=made[m.group]) for m in SMALL.machines
        ]
        return (replace(idle[0], **changes), *idle[1:])

    def decide(self, *jobs, locks=(), choose=lambda choice: 0, **state):
        """The plan for these jobs, and the choices made on the way."""
        state = snapshot(jobs=jobs, **{"machines": self.machines(), **state})
        plan, made = decide(choices(state, {}, replace(SETTINGS, locks=locks), SMALL), choose)
        return plan, [choice for choice, _ in made]


class TestChoices(SequenceTest):
    def test_a_free_machine_is_offered_the_waiting_jobs_of_its_group(self):
        jobs = [waiting("J1", due=30), waiting("J2", "F002-001"), waiting("J3", due=1, qty=12)]
        _, made = self.decide(*jobs, waiting("J9", "F003-001", machine="M03"))

        # J9 is the only job of its group: no choice. M01 takes J3 (a tick) and M02 one of the two
        # others, half a tick, and then the last.
        self.assertEqual([choice.machine for choice in made], ["M01", "M02"])
        first = made[0]
        self.assertEqual([slot.job.id for slot in first.jobs], ["J3", "J1", "J2"])
        self.assertEqual(first.mask.tolist(), [True] * 3 + [False] * (CANDIDATES - 3))
        self.assertEqual(first.observation.dtype, np.float32)
        self.assertEqual(first.observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(OBSERVATION_SIZE, 8 * 13 + 6)
        facts = {name: round(first.feature(0, name), 3) for name in FEATURES}
        self.assertEqual(
            (facts["late"], facts["urgent"], facts["work"], facts["own_queue"]), (0, 1, 1, 1)
        )
        self.assertEqual([first.feature(i, "changeover") for i in range(3)], [0, 0, 1])
        empty = first.observation[3 * len(FEATURES) : -len(SHARED_FEATURES)]
        self.assertFalse(empty.any())
        shared = dict(zip(SHARED_FEATURES, first.observation[-6:].tolist(), strict=True))
        self.assertEqual((shared["free_in"], round(shared["jobs_waiting"], 3)), (0, 0.15))
        self.assertAlmostEqual(shared["mean_stock"], 1 / 3, places=6)

    def test_at_most_eight_jobs_are_offered_and_no_other_index_is_taken(self):
        jobs = [waiting(f"J{n}", due=20 + n) for n in range(1, 11)]
        plan, made = self.decide(*jobs, choose=lambda choice: len(choice.jobs) - 1)
        self.assertEqual(made[0].mask.tolist(), [True] * CANDIDATES)
        self.assertEqual(moved(plan)[made[0].jobs[-1].job.id], ("M01", 0))
        for index in (CANDIDATES, -1):
            with self.assertRaisesRegex(ValueError, f"between 8 jobs: there is no {index}"):
                self.decide(*jobs, choose=lambda choice, index=index: index)

    def test_a_busy_machine_nearly_worn_out_is_repaired_early(self):
        def plan(health=EARLY_REPAIR_HEALTH - 1, work=EARLY_REPAIR_WORK, **state):
            running = job("J1", "M01", "F001-001", "running", finish=work - 1, qty=200)
            return repaired(self.decide(running, machines=self.machines(health=health), **state)[0])

        self.assertEqual(plan(), ["M01"])
        self.assertEqual(plan(health=EARLY_REPAIR_HEALTH), [])
        self.assertEqual(plan(work=EARLY_REPAIR_WORK - 1), [])
        self.assertEqual(plan(cash=299), [])


class TestWhatALockedJobUses(SequenceTest):
    def test_its_machine_time_leaves_the_machine_to_no_other_job(self):
        # J1 (4 ticks) is to be made first on M01, where J2 to J4 (a tick each) wait too.
        jobs = [waiting("J1", qty=48, due=40)]
        jobs += [waiting(f"J{n}", qty=12, due=20 + n) for n in (2, 3, 4)]
        plan, made = self.decide(*jobs, locks=(Lock("J1", "M01", 0),))
        self.assertEqual([choice.machine for choice in made], ["M02"])
        self.assertEqual(moved(plan), {"J2": ("M02", 0)})
        _, made = self.decide(*jobs)
        self.assertEqual([choice.machine for choice in made], ["M01", "M02"])

    def test_a_job_before_it_is_charged_the_changeover_on_both_sides(self):
        # M01 made F001 last, and J1 is of F001: a job of F002 before it costs two changeovers.
        jobs = [waiting("J1"), waiting("J2", due=9), waiting("J3", "F002-001", due=9)]

        def changeovers(ahead):
            _, made = self.decide(*jobs, locks=(Lock("J1", "M01", ahead),))
            return {
                slot.job.id: made[0].feature(at, "changeover")
                for at, slot in enumerate(made[0].jobs)
            }

        self.assertEqual(changeovers(ahead=1), {"J2": 0, "J3": 2})
        self.assertEqual(changeovers(ahead=2), {"J2": 0, "J3": 1})  # another may come between

        # Before a locked job of F002 neither adds one: J1 changes over after J2 as it would now.
        jobs[0] = waiting("J1", "F002-002")
        self.assertEqual(changeovers(ahead=1), {"J2": 0, "J3": 0})

    def test_the_job_after_it_starts_from_its_family(self):
        # M01 made nothing yet, so J1, of F002 and half a tick long, needs no changeover. M02 is
        # broken, and the cash doesn't cover its repair: the only choice is M01's, after J1.
        jobs = [waiting("J1", "F002-001"), waiting("J2", due=9), waiting("J3", "F002-002", due=9)]
        first, second, *others = self.machines(last_family=None)
        machines = (first, replace(second, broken=True), *others)
        _, (after,) = self.decide(
            *jobs, locks=(Lock("J1", "M01", 0),), machines=machines, cash=100.0
        )
        self.assertEqual((after.machine, after.observation[-6]), ("M01", 0.5))
        changeovers = {
            slot.job.id: after.feature(at, "changeover") for at, slot in enumerate(after.jobs)
        }
        self.assertEqual(changeovers, {"J2": 1, "J3": 0})

    def test_its_units_get_no_second_job(self):
        forecast = {1: {"F002": 10.0}}
        covered = [job(f"J{n}", "M01", f"F002-00{n}", "queued", 1, qty=60) for n in range(1, 6)]
        locks = tuple(Lock(j.id, "M01", at) for at, j in enumerate(covered))
        settings = replace(SETTINGS, locks=locks)
        for jobs, new in ((covered, set()), (covered[1:], {"F002-001"})):
            state = snapshot(cash=100_000.0, jobs=tuple(jobs))
            plan = HAND_SET.plan(state, forecast, settings, SMALL)
            self.assertEqual(set(queued(plan)), new)

    def test_the_cash_for_its_materials_is_set_aside(self):
        # M01 is busy and nearly worn out: its repair costs $300. J2 is locked.
        running = job("J1", "M01", "F001-001", "running", finish=9, qty=200)
        locked = waiting("J2", "F003-001", qty=40, machine="M03")
        aside = 40 * SMALL.family("F003").unit_cost
        settings = replace(SETTINGS, locks=(Lock("J2", "M03", 0),))

        def plan(cash, settings=settings):
            machines = self.machines(health=40)
            state = snapshot(cash=cash, jobs=(running, locked), machines=machines)
            return HAND_SET.plan(state, {1: {"F002": 10.0}}, settings, SMALL)

        self.assertEqual((repaired(plan(aside + 299)), queued(plan(aside + 299))), ([], {}))
        self.assertEqual((repaired(plan(aside + 300)), queued(plan(aside + 300))), (["M01"], {}))
        self.assertEqual(len(queued(plan(aside + 100_000))), 5)
        self.assertEqual(repaired(plan(300, SETTINGS)), ["M01"])

    def test_on_a_broken_machine_it_waits_and_the_others_go_elsewhere(self):
        jobs = [waiting("J1", due=1), waiting("J2", due=2), waiting("J3", due=3, state="held")]
        plan, _ = self.decide(
            *jobs, locks=(Lock("J1", "M01", 0),), machines=self.machines(broken=True), cash=100.0
        )
        self.assertEqual((moved(plan), len(plan.actions)), ({"J2": ("M02", 0)}, 1))


class TestQueues(PlantTest):
    """The plan carried out on a tiny plant."""

    def start(self, rows, adapt, *machines):
        """Queue a job of 10 units for each order of `rows`, on these machines."""
        tiny = self.plant([(0, sku, 10, due, 30) for sku, due in rows], 5000.0, adapt)
        for number, ((sku, _), name) in enumerate(zip(rows, machines, strict=True), 1):
            self.queue(tiny, name, sku, 10, [f"O0-{number}"])
        return tiny

    def carry_out(self, tiny, locks=()):
        """`hand_set` plans around the locks; its plan, and the queues of M01 and M02 after it."""
        settings = replace(PlannerSettings.default(tiny.config), locks=locks)
        planned = plan_and_apply(tiny, HAND_SET, settings)
        self.assertTrue(all(entry["ok"] for entry in planned.entries), planned.entries)
        again = HAND_SET.plan(tiny.snapshot(), tiny.forecast(), settings, tiny.config)
        self.assertEqual(again.actions, ())  # the plant is as the planner wants it
        return planned.plan, [view.queue for view in tiny.snapshot().machines if view.group == "G1"]

    def test_the_most_urgent_job_is_made_next_wherever_it_waits(self):
        rows = [("F001-001", 30), ("F001-002", 30), ("F001-001", 2)]
        tiny = self.start(rows, two_families, "M02", "M02", "M02")
        plan, queues = self.carry_out(tiny)
        self.assertEqual(queues, [("J3",), ("J1", "J2")])
        self.assertEqual(plan.note, "Moved 1 job.")  # the others keep their places

    def test_a_job_nobody_chose_goes_behind_the_locked_one_that_has_no_room_left(self):
        rows = [("F001-001", 30), ("F003-001", 30), ("F001-002", 2)]
        tiny = self.start(rows, one_machine_for_two_families, "M01", "M01", "M01")
        locks = add_lock((), tiny.snapshot(), "J2")
        self.assertEqual(locks, (Lock("J2", "M01", 1),))
        plan, queues = self.carry_out(tiny, locks)
        self.assertEqual(queues, [("J3", "J2", "J1")])
        self.assertNotIn("J2", moved(plan))

        tiny = self.start(rows, one_machine_for_two_families, "M01", "M01", "M01")
        self.assertEqual(self.carry_out(tiny)[1], [("J3", "J1", "J2")])  # without the lock

    def test_a_new_job_is_queued_where_it_belongs(self):
        tiny = self.plant([(0, "F001-001", 10, 30, 30), (0, "F001-002", 5, 1, 45)], 5000.0)
        self.queue(tiny, "M01", "F001-001", 10, ["O0-1"])
        self.act(tiny, "hold_job", job="J1")
        plan, queues = self.carry_out(tiny)
        self.assertEqual(plan.note, "Queued 1 job for 1 order (5 units).")
        self.assertEqual(queues, [("J2", "J1"), ()])


class TestRunning(PlantTest):
    def test_both_plants_run_50_ticks_and_the_same_state_gives_the_same_plan(self):
        for name, config in PLANTS.items():
            with self.subTest(plant=name):
                plant, settings = EmulatedPlant(config, seed=0), PlannerSettings.default(config)
                moves = again = 0
                for tick in range(50):
                    if tick % 10 == 9:
                        state, forecast = plant.snapshot(), plant.forecast()
                        plans = [HandSet().plan(state, forecast, settings, config) for _ in "ab"]
                        self.assertEqual(*plans)
                    planned = plan_and_apply(plant, HAND_SET, settings)
                    self.assertTrue(all(entry["ok"] for entry in planned.entries))
                    moves += len(moved(planned.plan))
                    plan = HAND_SET.plan(plant.snapshot(), plant.forecast(), settings, config)
                    again += len(plan.actions)
                    plant.tick()
                self.assertGreater(moves, 10)
                self.assertLess(again, moves / 10)

    def test_a_person_who_changes_things_at_random_is_never_overruled(self):
        for name, seed, ticks in (("small", 0, 40), ("small", 1, 40), ("large", 0, 10)):
            with self.subTest(plant=name, seed=seed):
                decisions = DecisionLog(str(self.folder / f"{name}-{seed}.db"))
                plant = EmulatedPlant(PLANTS[name], seed)
                settings = PlannerSettings.default(plant.config)
                loop = ControlLoop(plant, Watched(self), settings, decisions)
                for _ in range(ticks):
                    person = random.Random(f"{seed}:locks:{plant.clock}")
                    for _ in range(person.randrange(3)):
                        self.change_something(loop, person)
                        self.check_locks(loop)
                    loop.step()
                    self.check_locks(loop)
                actions = [action for row in decisions.read() for action in row["actions"]]
                self.assertEqual([action for action in actions if not action["ok"]], [])
                self.assertIn("move_job", {action["kind"] for action in actions})

    def change_something(self, loop, person):
        """Move, hold or release a random waiting job, or drop a random lock."""
        locks, config = loop.settings.locks, loop.plant.config
        jobs = [j for j in loop.plant.snapshot().jobs if j.state != "running"]
        if locks and person.random() < 0.2:
            loop.drop_lock(person.choice(locks).job)
        elif jobs:
            chosen = person.choice(jobs)
            args = {"job": chosen.id}
            if person.random() < 0.4:
                kind = "release_job" if chosen.state == "held" else "hold_job"
            else:
                kind = "move_job"
                group = config.machines_of(config.family(chosen.family).group)
                args |= {"machine": person.choice(group).name, "position": person.randrange(4)}
            self.assertTrue(loop.change(Action(kind, args)).ok)

    def check_locks(self, loop):
        """No job that isn't held stands before a locked one that has no room for it. A held
        job's lock can be behind other locked jobs, which nobody may move."""
        ahead = {lock.job: lock.ahead for lock in loop.settings.locks}
        queues = {}
        for view in loop.plant.snapshot().jobs:
            made = queues.setdefault(view.machine, [])
            if view.state == "running":
                continue
            if view.id in ahead and (view.state == "queued" or set(made) - set(ahead)):
                self.assertLessEqual(len(made), ahead[view.id], view)
            if view.state == "queued":
                made.append(view.id)


class Watched(HandSet):
    """`hand_set`, checked at every plan: it leaves locked and held jobs alone."""

    def __init__(self, test):
        self.test = test

    def plan(self, snapshot, forecast, settings, config):
        plan = super().plan(snapshot, forecast, settings, config)
        fixed = {lock.job for lock in settings.locks}
        fixed |= {view.id for view in snapshot.jobs if view.state != "queued"}
        self.test.assertFalse(fixed & {action.args.get("job") for action in plan.actions})
        return plan


class TestExplain(PlantTest):
    def setUp(self):
        """J1 and J3 (F001) and J2 (F003) wait on M01, a tick each."""
        super().setUp()
        rows = [("F001-001", 20), ("F003-001", 12), ("F001-002", 25)]
        rows = [(0, sku, 5, due, 30) for sku, due in rows]
        self.tiny = self.plant(rows, 5000.0, one_machine_for_two_families)
        for number, row in enumerate(rows, 1):
            self.queue(self.tiny, "M01", row[1], 5, [f"O0-{number}"])

    def explain(self, planner, job, locks=()):
        settings = replace(PlannerSettings.default(self.tiny.config), locks=locks)
        planner = make_planner(planner, self.tiny.config)
        state, forecast = self.tiny.snapshot(), self.tiny.forecast()
        return planner.explain(state, forecast, settings, self.tiny.config, job)

    def test_every_planner_says_what_a_person_did_and_what_is_not_there(self):
        self.act(self.tiny, "hold_job", job="J3")
        for name in (*DISPATCH_PLANNERS, "hand_set"):
            locked = self.explain(name, "J1", (Lock("J1", "M01", 0),))
            self.assertTrue(locked.startswith("A person locked J1 on M01"), locked)
            self.assertIn("A person holds J3: M01 skips it", self.explain(name, "J3"))
            self.assertIn("No job 'J9'", self.explain(name, "J9"))

    def test_a_dispatch_planner_names_its_rule_and_the_job_s_facts(self):
        facts = (
            "J2 is due at tick 12, stands behind 1 waiting job on M01, right after J1, and needs "
            "1 tick of"
        )
        for name in DISPATCH_PLANNERS:
            text = self.explain(name, "J2")
            self.assertTrue(text.startswith(f"{name} puts a new job"), text)
            self.assertIn(f"never moves it again. {facts} changeover there.", text)

    def test_hand_set_names_the_job_put_ahead_and_what_differs(self):
        plan_and_apply(self.tiny, HAND_SET, PlannerSettings.default(self.tiny.config))
        chosen, passed_over = self.explain("hand_set", "J2"), self.explain("hand_set", "J1")
        self.assertIn(
            "hand_set chose J2 for M01, out of 3 jobs. J2 is due at tick 12, stands next in line "
            "on M01 and needs no changeover there. The planner chooses again every tick",
            chosen,
        )
        self.assertIn(
            "hand_set put J2 ahead of J1 on M01. J2 is due at tick 12; J1 is due at tick 20.",
            passed_over,
        )

    def test_an_explanation_never_contradicts_the_queue_it_explains(self):
        # Not planned yet: the choice would go to J2, but the queue still shows J1 before it.
        self.assertTrue(self.explain("hand_set", "J1").startswith("J1 is due at tick 20, stands"))
        for other in ("J1", "J3"):
            self.act(self.tiny, "hold_job", job=other)
        alone = self.explain("hand_set", "J2")
        self.assertIn("No machine had to choose between J2 and another job in this tick.", alone)


if __name__ == "__main__":
    unittest.main()
