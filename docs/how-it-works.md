# How it works

What happens in a tick, how the planners decide, what Claude can do, the rules the emulated plant follows, and what is stored. For what the project is and how to start it, see the [README](../README.md); for the commands and the plant configs, see [Usage](usage.md).

## The control loop

A planner, written in code, runs the plant. It schedules every tick, about an hour of plant time, on its own. Claude is the operator you talk to: it answers questions and carries out what you ask, and takes no part in a tick.

Between two ticks the next one is always planned already. So the schedule you see is the one about to be made. A tick then goes like this:

1. **The plant works the planned tick.** Machines work through their queues, finished orders ship, costs are paid, and new orders arrive.
2. **The planner plans the next tick.** It repairs machines, makes jobs for new orders and for stock, and puts them in the machines' queues.
3. **The decision is recorded** in the decision log: the state the planner saw, what it did, and the settings it planned with.

Only two things move the clock:

- **Step** works one tick.
- **The autopilot** works 1 to 500 ticks, one after another, without a person and without Claude: closed-loop control. It ends when its ticks are over, when you pause it, where a replayed order history ends, or when the plant has nothing to sell and no cash to go on.

A message to Claude doesn't move the clock. When you have something changed (supervised mode), the planner plans the same tick again around your change. In the chat page you can also write while the autopilot runs: the plant waits while Claude answers, and then goes on.

If the planner or the plant itself fails, the session ends there. Nothing goes on from a tick that is half done.

### The planners

All planners do the same work each tick:

1. **Repairs.** They repair broken machines, and worn ones that aren't running a job, as far as the cash goes.
2. **Jobs for orders.** They make one job for each SKU with new orders.
3. **Jobs for stock.** For each SKU made to stock, they compare the units in stock and in jobs with the family's [stock cover](#the-stock-cover), a number of ticks of expected demand. If they fall short, they queue a job for the shortfall, or for the family's largest order if that is more. A SKU that sells very rarely gets none.

They differ in how the jobs are put in order:

| Planner | How it orders the jobs |
|---|---|
| `first_come` | A new job goes to the machine of its group with the least queued work, at the end of the queue |
| `earliest_due` | A new job goes to the same machine, ahead of the first waiting job that is due later |
| `family_batch` | A new job goes where it saves a changeover: right after a job of its family due within 12 ticks of it, or on an idle machine that made its family last. That machine may have up to 10 ticks more queued work than the least busy one of its group. If there is none, as `earliest_due` |
| `hand_set` | Every tick it chooses again what each free machine makes next, by a score with weights set by hand: for due tick, changeover, work, margin and the like |
| `rl` | As `hand_set`, but a trained network makes each choice |

The first three follow a **dispatch rule**: they place a job once and never move it again. `hand_set` and `rl` may move a job at every tick until it starts. As far as the cash goes, they also repair a busy machine whose health is under 45 and that has 8 or more ticks of queued work.

`first_come`, `earliest_due`, `family_batch` and `hand_set` are **benchmark planners** too: the RL planner is measured against them on the same orders.

### The stock cover

The stock cover says how much a planner keeps in stock: so many ticks of each product's expected demand. It is a setting of each product family, and you can have Claude change it while the plant runs. More cover means fewer lost sales, and more money spent on materials beforehand.

- **The app's plants keep 18 ticks:** the small one, on which it starts (`configs/small_cover18.toml`), and the large one (`configs/large_cover18.toml`).
- **How 18 was chosen:** the RL planner ran each plant at 6, 9, 12, 15, 18 and 24 ticks, for 200 ticks a run. Of the covers within 1% of the highest mean profit, the one with the highest fill rate was taken. By that rule 18 is the best of those tried on both plants, though on the large one 15 earned slightly more. The seeds of these runs are not those of the results in the evaluation report.
- **6 ticks** is the cover in `configs/small.toml` and `configs/large.toml`. The first tables of the evaluation report are at 6, and the RL planner was trained at 6.
- **In a short run more stock earns less.** Its materials are paid for at once, and what is left at the end counts for nothing. Over 50 ticks the RL planner earned 13.5% less at 18 ticks than at 6 on the small plant, and 14.7% less on the large one. Over 200 ticks it earned 5.1% and 2.0% more, at a fill rate 22.0 and 18.6 points higher.

### The RL planner

`rl` is a reinforcement-learning planner, trained with PPO (Stable-Baselines3) in the emulated plant. It runs the plant unless you name another planner.

- **It decides one thing:** which waiting job a free machine makes next. It picks from at most 8 jobs, the best by `hand_set`'s score. For each job, its network sees such things as how early or late it would finish, the changeover it needs, its work, its margin, and whether it is for stock.
- **It doesn't decide the rest.** New jobs are made, and first placed, as `family_batch` does it. Repairs follow the fixed rule above. The stock covers are settings, which only a person changes.
- **Its policy is fixed when it runs.** The policy is the trained network. The same state gives the same plan.
- **A policy fits one plant.** The small and the large plant have one each. A plant without one runs on `family_batch`, and the app says so and names the command that trains one.
- **Its reasons can't be read out of the network.** Ask Claude why a job is behind another, and it looks up the choice: the share of its preference the network gave each of the two jobs, and the facts it saw that differ.

In the [evaluation report](evaluation.md) it earned clearly more than `family_batch` on both plants, but sold less from stock: its fill rate was 0.7 to 3.4 points lower at a stock cover of 18 ticks, and 10.8 to 15.8 points lower at 6. The training shows a clear gain over `hand_set` only on the large plant at 6 ticks, and none at 18.

### How it is trained

Training is a command of its own, run beforehand. It is free, runs offline, and never happens while the planner runs a plant.

- **Practice:** the network runs the emulated plant for 100 ticks at a time, one machine group by itself, and learns by trial and error which choices pay.
- **Reward:** what the group gained in money, with stock and running jobs counted at the cost of their materials, less what `family_batch` gained on the same orders. That takes out the luck of the orders. A lost stock sale counts only as the sale that is lost.
- **Locks:** in half of the practice runs a scripted person moves and locks random jobs, so that the network learns to work around them.
- **Choice of the best:** the network is tried on the whole plant every 50,000 choices, and the best one of two trainings is kept. An untrained one is never kept.
- **Separate seeds:** the orders it practises on, those the best is chosen on, and those of the evaluation report are all different.

[Usage](usage.md#training-a-policy-for-your-own-plant) has the command, and the [developer notes](dev.md#training-and-policy-files) the details.

### Locks and held jobs

A job that you have Claude move is **locked** where it was put. Every planner leaves it there and plans the other jobs around it.

- **It ends** when the job is made, or when you drop the lock: then the planner decides about the job again.
- **Its place** is the most waiting jobs that may be made before it. As they start, it moves up.
- **The newest lock wins.** It gets the place you asked for. An older locked job behind it moves back if it has to. Moving a locked job again replaces its lock.
- **It stays on its machine,** even when that one is broken or another is free.

A **held** job is skipped by its machine until you release it. The planner never releases it, and makes no second job for its orders. A locked job can be held too, and is still locked once it is released.

A locked job uses up what it needs, and the planner plans with what is left:

| What | How it counts |
|---|---|
| Machine time | Its work and its changeover push back what its machine can make after it |
| Changeovers | They are counted on both sides of it: from the job before, and to the job after |
| Units | They count towards its orders and its SKU's stock, so no second job is made for them |
| Cash | The cost of its materials is set aside until it starts. Jobs for stock, and repairs of machines that still work, are planned with the rest. A broken machine is repaired first |

**There is no estimate of what a lock costs.** The planner reschedules everything else around it, so nobody can tell. The answer to a change says where the job is now and when it is expected to finish.

## Claude, the operator

Claude reaches the plant only through 15 tools:

| What for | Tools |
|---|---|
| Looking things up | `get_overview`, `find_orders`, `get_machine`, `get_family`, `get_recent_ticks` (up to 25), `explain_job` (why a job is where it is) |
| Running the plant | `start_autopilot`, `pause_autopilot` |
| Changing the schedule | `move_job`, `drop_lock`, `hold_job`, `release_job`, `repair_machine`, `set_stock_cover` (0 to 48 ticks) |
| Noting what it can't do | `log_issue`, which writes the request to the app's log |

- **It changes something only when you ask.** That is what its instruction says. Asked what it would do, it says so and changes nothing.
- **It can't** create, split or cancel a job, change or cancel an order, or change a price. Nor can it work a tick: ticks you ask for run once its reply is over.
- **Write-back limits** in a plant's config can cap what it changes in a tick, whoever asks for it. [Usage](usage.md#write-back-limits) describes them.
- **When Claude fails,** the plant doesn't notice. The chat shows the error. Changes made before the failure stand, and you can see and drop the locks. Your next message goes on with the conversation.
- **Credentials** are needed only for messages: `ANTHROPIC_API_KEY`, or a login with `ant auth login`. Without them everything else works.

## Claude's review of every tick, an option

With this option Claude takes part in every tick: a planner schedules it, Claude reads the schedule and may change it, and then the plant works. It is off by default, and every tick is billed. The command line offers it with `--review`, and the evaluation with `run --who agent`.

- **It works with a dispatch rule,** by default `family_batch`. A planner that decides again every tick would undo Claude's moves, which aren't locks here.
- **Claude has 10 tools:** four lookups (`get_overview`, `find_orders`, `get_machine`, `get_family`), the five changes `move_job`, `hold_job`, `release_job`, `repair_machine` and `set_stock_cover`, and `log_issue`. It judges for itself what is worth changing.
- **With a person,** each message is one tick. If a turn fails, the clock doesn't move.
- **On autopilot,** each tick is a new conversation that carries only Claude's notes on the last five ticks. If a turn fails, the planner's schedule stands as the fallback, with any change already made, and the plant moves on. Three failed turns in a row end the run.

In **shadow mode** the planner runs the plant alone while Claude reviews every tick on a copy of it. What Claude would change is recorded and never applied.

## The emulated plant's rules

The rules are invented. The numbers below come from the plant's config, and are the same in both included plants. They drive the simulation, and Claude is told them.

- **Products**: SKUs belong to product families. A family's SKUs share their cost, price and machine group. A family is made to order or made to stock. The first 20% of its SKUs take 80% of its orders.
- **Orders**: Each order is for one SKU. Orders arrive at random, at a rate that rises and falls over 24 ticks. A seed fixes them, so everyone who runs a seed faces the same orders.
  - An order for a product made to stock wants its units at once. What the stock can't fill is a lost sale.
  - An order for a product made to order is due 12 to 30 ticks later. One in ten is a rush order: due in 3 to 6 ticks, at 1.25 times the price. It ships at once if the stock covers all of it, and otherwise waits for a job.
- **Jobs**: A job makes one SKU on one machine, in one step, for open orders or for stock. Any machine of the family's group can make it. Each machine has a queue and works on one job at a time. The materials are paid when the job starts; if the cash is short, the machine waits.
- **Changeovers**: A job of another family than the machine's last one first takes one tick of the machine's time.
- **Late and at risk**: An open order is late once its due tick has passed. It is at risk when it is expected to finish after its due tick. A late order loses 5% of its price for every tick it is late, and is cancelled, unpaid, once it is 12 ticks late.
- **Costs**: Running the plant costs the same every tick, busy or idle. Each unit in stock costs $0.20 a tick. Cash can go below zero.
- **Wear and breakdowns**: Each unit made takes 0.2 health points off its machine. Below 60 health a machine may break down, with a chance that rises to 15% a tick at 0. A broken machine makes nothing until it is repaired. A repair costs $300, takes effect at once and restores 100 health.
- **Forecast**: Each family's expected demand for each of the next 10 ticks, off by up to 15%.

## What is stored and measured

- **Decision log**: Every tick leaves a row from the planner: the state it saw, each action with the plant's answer, the settings with the locks, and a note. A tick at which you wrote to Claude leaves one from Claude too: your messages, its lookups, changes and replies.
- **Tick records**: A run stored by the evaluation can be exported as one JSON line per tick.
- **Operational metrics**: Profit, on-time delivery, lateness, fill rate, utilization, changeovers, downtime, repairs and average stock, for the whole plant, each machine group and each machine.
- **The file**: The plant's history and the decision log go to a SQLite file, `factory.db`. Conversations stay in memory and are gone when the session ends.
- **Long conversations**: The repeated part of each request is read from Anthropic's prompt cache at a fraction of the price. Once a request passes 150,000 input tokens, Claude summarizes the earlier conversation and goes on from the summary.

## Scale

The large plant has 250 times the small one's SKUs. What Claude is sent doesn't grow with them, and a tick stays quick to compute:

- **Instructions**: On the large plant, the system instruction and the descriptions of the tools stay under 16,000 characters together, in the chat and in the review. Tests check this.
- **Tool answers**: The answers to Claude's lookups and changes are kept under 6,000 characters each. A longer list is cut, and says how many more there are and how to narrow the search.
- **Choices**: The RL planner chooses from at most 8 jobs at a time, on any plant.
- **Time**: A test checks that three ticks of the large plant, planned and stored, take under 15 seconds. In practice they take far less: 50 ticks with the RL planner took under 5 seconds on an Apple M1, start of the program included.
- **Storage**: The decision log stores a summary of the plant's state, with a line per machine group and product family and none per SKU. A test keeps it under 20,000 characters on the large plant. A config holds a count of SKUs per family, never a line per SKU.

In the [evaluation report](evaluation.md), a message in the chat cost $0.013 to $0.015 on `claude-opus-5-5`, on either plant. The review cost $0.024 a tick on the small plant and $0.046 on the large one. The largest request was 10,780 tokens on the small plant and 12,774 on the large one. What Claude is sent depends on the orders and machines that need attention.
