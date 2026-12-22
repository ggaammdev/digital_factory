# Evaluation report

This report measures Digital Factory's control logic on an emulated plant: a factory that exists only in software and works through its customers' orders. Time moves in ticks of about an hour. Each tick a planner, which is ordinary code, schedules the orders on the machines; then Claude, an AI model (`claude-opus-5-5`), can review that schedule and change it. The report compares the planners working alone with Claude's review of a planner's schedule. The default planner is `family_batch`.

A run has a seed, a number that fixes its luck: which orders arrive when, and the chance events that break down worn machines. Runs on the same seed face the same orders.

`python -m digital_factory.evaluation report` writes this report from the stored results of 142 runs, and from nothing else. The same runs give the same report.

In short:

- **Claude's review on the small plant:** `family_batch` with Claude's review made $21,809 on seed 0, against $20,338 for `family_batch` alone on the same orders ($1,471 more). That is one run: an example, not proof of a gain.
- **Claude's review on the large plant:** `family_batch` with Claude's review made $178,418 on seed 0, against $87,245 for `family_batch` alone on the same orders ($91,173 more). That is one run: an example, not proof of a gain.
- **The planners alone on the small plant:** `family_batch` had the highest mean profit ($17,406 a run), ahead of `first_come` ($14,402) and `earliest_due` ($13,750).
- **The planners alone on the large plant:** `family_batch` had the highest mean profit ($102,041 a run), ahead of `earliest_due` (-$115,214) and `first_come` (-$129,109).
- **The large plant with no stock kept for the products sold from stock:** `family_batch` alone made $322,077 a run over 50 ticks, more than any other row of the plant's table (the next best is `family_batch` with Claude's review, $178,418). It turned away every stock customer: its fill rate was 0.0%. This report has no run of Claude's review with this setting.
- **Cost:** Claude's review cost $0.024 a tick on the small plant and $0.099 a tick on the large plant. The planners cost nothing.

## 1. What was measured

| Plant config | Planners alone | Claude's review | Length of a run |
|---|---|---|---|
| `configs/small.toml` | `earliest_due`, `family_batch` and `first_come`, seeds 0-19 | `family_batch`, seed 0 | 50 ticks |
| `configs/large.toml` | `earliest_due`, `family_batch` and `first_come`, seeds 0-19 | `family_batch`, seed 0 | 50 ticks |
| `configs/large_no_stock.toml` | `family_batch`, seeds 0-19 | none | 50 ticks |

| Kind of run | Runs | Commit measured | Finished (UTC) |
|---|---|---|---|
| Planners alone | 140 | `f2c3e8787d0fe0e037c2b93ffac23581f974cce6` | 2026-12-22 17:42 to 2026-12-22 17:43 |
| Claude's review | 2 | `4092705d717971d80d5d3764e32df9a50a5de1fe` | 2026-12-22 12:29 to 2026-12-22 12:50 |

A commit names an exact version of the code. This command shows what changed in the plant and the planners between the two, or nothing if they are the same: `git diff 4092705 f2c3e87 -- digital_factory/plant digital_factory/policies`

Only complete runs of 50 ticks are reported, and of Claude's review only those on `claude-opus-5-5` and `family_batch`. No stored run is left out.

**Who decides.** Every planner turns new orders into jobs, gives each job to a machine that can make it, makes stock ahead for the products sold from stock, and repairs machines that are broken, or worn and idle. They differ in which machine gets a new job and where in its queue it goes:

- `first_come` takes the machine with the least queued work and puts the job at the end of its queue: first come, first served.
- `earliest_due` takes the same machine, but puts the job ahead of the queued jobs that are due later, whatever resetting the machine costs.
- `family_batch` prefers a machine that has a job of the same product family due at about the same time and puts the job right after it, which saves resetting the machine. If there is none, it does as `earliest_due`.

**Claude's review** comes after the planner, every tick, and its changes are applied: this is closed-loop control. Claude reads a short overview of the plant and looks up what it wants to know. If its turn fails, the planner's schedule stands for that tick, with any change Claude made before the failure.

**The measures.** Some products are made to order and have a due time. The others are sold from stock, to customers who want them at once.

- **Profit**: the price of all that was shipped, less penalties for late orders and the costs of materials, running the plant, holding stock and repairs. Stock and unfinished jobs left at the end count for nothing.
- **On-time delivery**: of the made-to-order orders that fell due during the run, the share shipped by their due time. One still open past its due time, or cancelled for being too late, counts as not on time.
- **Mean lateness**: how many ticks late the orders that shipped late were, on average. Late orders that never shipped are not in it, and a run that shipped none late is left out of its row's mean.
- **Fill rate**: of the units that customers ordered from stock, the share delivered. Those customers don't wait, so the rest are lost sales.
- **Utilization**: units made, as a share of what the machines could have made running without a break.
- **Changeovers**: time lost resetting machines from one product family (a group of similar products) to another, in machine-ticks: one machine for one tick.
- **Downtime**: time machines stood broken, in machine-ticks.
- **Repairs**: how many repairs were made, of broken machines and of worn ones. Each costs money; one made in time can prevent a breakdown.

Changeovers, downtime and repairs are added up over the plant's machines, and less of any of them counts as better below. The rows of a table are in order of profit, and each figure is the mean of the row's runs.

## 2. The small plant

Claude's row is one run: an example, not proof of a gain.

The plant has 4 machines in 2 machine groups, each group making its own product families. About 151 orders arrive in a run. Its SKUs (the separate products in its catalog), prices and costs are in `configs/small.toml`.

**On seed 0**, where every row faced the same orders:

| Who decides | Seeds | Profit | On-time delivery | Mean lateness | Fill rate | Utilization | Changeovers | Downtime | Repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `family_batch` with Claude's review | 0 | $21,809 | 96.4% | 1.5 | 86.3% | 80.2% | 23 | 2 | 6 |
| `family_batch` alone | 0 | $20,338 | 90.9% | 1.2 | 78.6% | 80.6% | 13 | 1 | 6 |
| `earliest_due` alone | 0 | $13,882 | 78.2% | 1.9 | 83.8% | 76.0% | 38 | 3 | 4 |
| `first_come` alone | 0 | $13,321 | 87.3% | 4.4 | 67.7% | 75.6% | 43 | 3 | 4 |

How `family_batch` with Claude's review did against each planner alone, on the same orders:

- Against `family_batch` alone: $1,471 more profit ($21,809 against $20,338); better on on-time delivery (96.4% against 90.9%) and fill rate (86.3% against 78.6%); worse on mean lateness (1.5 against 1.2), utilization (80.2% against 80.6%), changeovers (23 against 13) and downtime (2 against 1).
- Against `earliest_due` alone: $7,927 more profit ($21,809 against $13,882); better on on-time delivery (96.4% against 78.2%), mean lateness (1.5 against 1.9), fill rate (86.3% against 83.8%), utilization (80.2% against 76.0%), changeovers (23 against 38) and downtime (2 against 3); worse on repairs (6 against 4).
- Against `first_come` alone: $8,488 more profit ($21,809 against $13,321); better on on-time delivery (96.4% against 87.3%), mean lateness (1.5 against 4.4), fill rate (86.3% against 67.7%), utilization (80.2% against 75.6%), changeovers (23 against 43) and downtime (2 against 3); worse on repairs (6 against 4).

**Over all the seeds run:**

| Who decides | Seeds | Runs | Mean profit | Lowest | Highest | On-time delivery | Mean lateness | Fill rate | Utilization | Changeovers | Downtime | Repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `family_batch` with Claude's review | 0 | 1 | $21,809 | $21,809 | $21,809 | 96.4% | 1.5 | 86.3% | 80.2% | 23 | 2 | 6 |
| `family_batch` alone | 0-19 | 20 | $17,406 | $8,232 | $32,077 | 89.5% | 3.6 | 83.2% | 77.6% | 14.6 | 1.7 | 4.4 |
| `first_come` alone | 0-19 | 20 | $14,402 | $2,801 | $23,786 | 89.4% | 3.8 | 72.1% | 75.2% | 38.8 | 1.6 | 4 |
| `earliest_due` alone | 0-19 | 20 | $13,750 | $6,700 | $24,883 | 89.2% | 2.3 | 82.3% | 74.4% | 40.9 | 1.4 | 3.7 |

Over its 20 runs, `family_batch` alone made from $8,232 to $32,077. Of those runs, 4 made more than the $21,809 of `family_batch` with Claude's review.

Of the planners alone, `family_batch` had the highest mean profit ($17,406 a run), ahead of `first_come` ($14,402) and `earliest_due` ($13,750).

## 3. The large plant

Claude's row is one run: an example, not proof of a gain.

The plant has 20 machines in 5 machine groups, each group making its own product families. About 1,002 orders arrive in a run. Its SKUs (the separate products in its catalog), prices and costs are in `configs/large.toml`.

**On seed 0**, where every row faced the same orders:

| Who decides | Seeds | Profit | On-time delivery | Mean lateness | Fill rate | Utilization | Changeovers | Downtime | Repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `family_batch` alone, no stock kept | 0 | $336,288 | 97.7% | 4.5 | 0.0% | 64.8% | 325.6 | 18 | 29 |
| `family_batch` with Claude's review | 0 | $178,418 | 91.1% | 1.9 | 63.5% | 73.7% | 256.1 | 7 | 42 |
| `family_batch` alone | 0 | $87,245 | 76.1% | 3.8 | 64.4% | 71.3% | 266.2 | 21 | 31 |
| `first_come` alone | 0 | -$138,973 | 39.7% | 5.2 | 57.4% | 54.5% | 440.4 | 15 | 21 |
| `earliest_due` alone | 0 | -$156,280 | 27.9% | 5.1 | 62.1% | 53.0% | 454.8 | 15 | 22 |

How `family_batch` with Claude's review did against each planner alone, on the same orders:

- Against `family_batch` alone, no stock kept: $157,870 less profit ($178,418 against $336,288); better on mean lateness (1.9 against 4.5), fill rate (63.5% against 0.0%), utilization (73.7% against 64.8%), changeovers (256.1 against 325.6) and downtime (7 against 18); worse on on-time delivery (91.1% against 97.7%) and repairs (42 against 29).
- Against `family_batch` alone: $91,173 more profit ($178,418 against $87,245); better on on-time delivery (91.1% against 76.1%), mean lateness (1.9 against 3.8), utilization (73.7% against 71.3%), changeovers (256.1 against 266.2) and downtime (7 against 21); worse on fill rate (63.5% against 64.4%) and repairs (42 against 31).
- Against `first_come` alone: $317,391 more profit ($178,418 against -$138,973); better on on-time delivery (91.1% against 39.7%), mean lateness (1.9 against 5.2), fill rate (63.5% against 57.4%), utilization (73.7% against 54.5%), changeovers (256.1 against 440.4) and downtime (7 against 15); worse on repairs (42 against 21).
- Against `earliest_due` alone: $334,697 more profit ($178,418 against -$156,280); better on on-time delivery (91.1% against 27.9%), mean lateness (1.9 against 5.1), fill rate (63.5% against 62.1%), utilization (73.7% against 53.0%), changeovers (256.1 against 454.8) and downtime (7 against 15); worse on repairs (42 against 22).

**Over all the seeds run:**

| Who decides | Seeds | Runs | Mean profit | Lowest | Highest | On-time delivery | Mean lateness | Fill rate | Utilization | Changeovers | Downtime | Repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `family_batch` alone, no stock kept | 0-19 | 20 | $322,077 | $300,017 | $349,477 | 95.4% | 3.1 | 0.0% | 64.7% | 304.4 | 15.2 | 26.4 |
| `family_batch` with Claude's review | 0 | 1 | $178,418 | $178,418 | $178,418 | 91.1% | 1.9 | 63.5% | 73.7% | 256.1 | 7 | 42 |
| `family_batch` alone | 0-19 | 20 | $102,041 | $76,697 | $120,673 | 76.9% | 4.1 | 65.9% | 71.8% | 264.4 | 17.9 | 30.2 |
| `earliest_due` alone | 0-19 | 20 | -$115,214 | -$158,491 | -$53,594 | 34.0% | 4.4 | 63.2% | 53.6% | 450 | 13.8 | 21.1 |
| `first_come` alone | 0-19 | 20 | -$129,109 | -$187,424 | -$76,674 | 45.2% | 5.3 | 58.8% | 54.4% | 443.2 | 13.3 | 21.4 |

Over its 20 runs, `family_batch` alone made from $76,697 to $120,673. Of those runs, none made more than the $178,418 of `family_batch` with Claude's review.

Of the planners alone, `family_batch` had the highest mean profit ($102,041 a run), ahead of `earliest_due` (-$115,214) and `first_come` (-$129,109).

**No stock kept.** One row has one setting changed: no stock is kept for the stock families, which are the products sold from stock (`configs/large_no_stock.toml`, otherwise the same plant). With it, `family_batch` alone made $322,077 a run over 50 ticks, more than any other row of the plant's table (the next best is `family_batch` with Claude's review, $178,418). It turned away every stock customer: its fill rate was 0.0%. This report has no run of Claude's review with this setting. On seed 0 it made $336,288, more than any other row of the plant's table (the next best is `family_batch` with Claude's review, $178,418).

The likely main reason is that no machine time goes to making stock, so more made-to-order orders ship on time: 95.4%, against 76.9% for `family_batch` alone. Two of the emulated plant's rules help too: stock left at the end of a run counts for nothing, and a customer turned away costs only that sale, never a later one. This is an explanation that fits the figures, not something the runs prove.

## 4. What Claude changed

Claude may change the planner's schedule only by moving a job, holding a job, releasing a held job, repairing a machine and changing how much stock is kept. It never creates or cancels a job. These are the changes it made in each run:

| Plant | Seed | Moves | Holds | Releases | Repairs | Stock settings | Refused | Ticks with no change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 0 | 35 | 0 | 0 | 1 | 0 | 0 | 62.0% (31 of 50) |
| large | 0 | 242 | 0 | 0 | 25 | 0 | 0 | 2.0% (1 of 50) |

Moves include the ones Claude tried and undid: the try and the move back both count. Repairs are Claude's own, on top of the planner's. Refused changes are those the plant did not accept. The last two columns count the turns Claude completed, not failed ones.

Never used in these runs: holding a job, releasing a held job and changing how much stock is kept.

## 5. Shadow mode

In shadow mode a planner runs the plant alone while Claude reviews every tick on a copy of it, so what Claude would change is recorded and never applied. To run it, use `python -m digital_factory.evaluation shadow --config configs/small.toml --paid`, which calls Claude and is billed.

## 6. Cost

The planners are code: they call no AI model and cost nothing. Claude's review is billed by the tokens (pieces of words) it reads and writes:

| Plant | Model | Seed | Cost of the run | Cost a tick | Requests | Largest prompt (tokens) | Failed turns |
|---|---|---:|---:|---:|---:|---:|---:|
| small | `claude-opus-5-5` | 0 | $1.22 | $0.024 | 155 | 10,255 | 0 |
| large | `claude-opus-5-5` | 0 | $4.94 | $0.099 | 425 | 18,518 | 0 |

Together: $6.15. The costs are worked out from the tokens the Claude API reported and its list prices. Claude makes one or more requests a tick, as it looks things up and makes changes; the largest prompt is the most it was sent in one request. What it is sent depends on the orders and machines that need attention, not on how many SKUs the plant has. A failed turn is a tick whose review failed: the planner's schedule stood, with any change Claude made before the failure.

## 7. Limits

- **Few runs on Claude.** Claude's review has 1 run on the small plant and 1 run on the large plant. That is too few to show a gain that would hold on other seeds.
- **Claude's answers vary.** The same run done again can bring other changes, another profit and another cost. A planner's run repeats exactly.
- **Claude's instructions had met these orders before.** Before the runs on Claude, the advice in its instructions was tried out with a stand-in: a reviewer that follows fixed rules, written in code. The seeds used for that include seed 0. So Claude's results here may look better than they would on seeds the advice was never tried on.
- **Short runs.** A run stops after 50 ticks. What its schedule would earn later isn't counted, for better or worse.
- **An emulated plant with invented rules.** Its orders, prices, costs and breakdowns are made up. No company's data is in it.
- **Nothing here has been validated against a real plant.** The tests check that the software follows its own rules.
- **One step per order.** An order is made on one machine, in one step. The plant has no products that pass through several machines.

## 8. How to reproduce

Run these from the repository root, after the README's setup. A run already stored in `runs/` is skipped.

Free, the planners alone:

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who planners --seeds 0-19 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --who planners --seeds 0-19 --ticks 50
python -m digital_factory.evaluation run --config configs/large_no_stock.toml --who family_batch --seeds 0-19 --ticks 50
```

**Paid**, Claude's review. These call the Claude API, which is billed, and need credentials for it. Without `--paid` they do nothing.

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who agent --planner family_batch --model claude-opus-5-5 --seeds 0 --ticks 50 --paid
python -m digital_factory.evaluation run --config configs/large.toml --who agent --planner family_batch --model claude-opus-5-5 --seeds 0 --ticks 50 --paid
```

Claude's numbers will differ from run to run. On another commit than `4092705d717971d80d5d3764e32df9a50a5de1fe` they may differ more, because Claude's instructions or tools may have changed.

Then write this report:

```bash
python -m digital_factory.evaluation report
```
