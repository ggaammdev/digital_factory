# How it works

What happens in a tick, the rules the emulated plant follows, and what is stored. For what the project is and how to start it, see the [README](../README.md); for the commands and the plant configs, see [Usage](usage.md).

## The control loop

One tick has four steps:

1. **The planner schedules.** It repairs machines, turns new orders into jobs, puts each job in a machine's queue, and queues jobs for stock.
2. **Claude reviews.** It reads an overview, looks up what it wants to know, and makes its changes. It ends its turn with a reply.
3. **The decisions are recorded** in the decision log: the planner's and Claude's.
4. **The plant works the tick.** Machines work through their queues, finished orders ship, costs are paid, and the next tick's orders arrive.

In supervised mode a person's message starts each tick, so every message is about an hour of plant time. All messages of a session are one conversation. If a turn fails, the clock doesn't move, and the next message goes on with the same tick.

On autopilot a standing message starts each tick, in a new conversation that carries only Claude's notes on the last five ticks. If a turn fails or Claude refuses it, the planner's schedule stands, with any change Claude had already made, and the plant moves on. The run ends when its ticks are over, when you stop it (the current tick is finished first), after three failed turns in a row, or when the plant has nothing to sell and no cash to go on.

### The planner

Each tick a planner takes three steps:

1. It repairs broken machines, and worn ones that aren't running a job, as far as the cash goes.
2. It makes one job for each SKU with new orders.
3. For each SKU made to stock, it compares the units in stock and in jobs with the family's cover, a number of ticks of expected demand (6 on the small and the large plant). If they fall short, it queues a job for the shortfall, or for the family's largest order if that is more. A SKU that sells very rarely gets none.

The planners differ in their dispatch rule, which says where a new job goes:

| Planner | Where a new job goes |
|---|---|
| `first_come` | To the machine of its group with the least queued work, at the end of the queue |
| `earliest_due` | To the same machine, ahead of the first waiting job that is due later |
| `family_batch` (default) | Where it saves a changeover: right after a job of its family due within 12 ticks of it, or on an idle machine that made its family last. That machine may have up to 10 ticks more queued work than the least busy one of its group. If there is none, as `earliest_due` |

These planners never move a job once it is queued. That is left to the review. Another planner could take their place behind the same interface.

A fourth planner, `hand_set`, is only a benchmark and runs without the review. It repairs and queues as `family_batch` does, and also repairs a busy machine that is nearly worn out. Then it decides again, every tick, which waiting job each machine makes next, by a score with weights set by hand.

A fifth, `rl`, does the same but leaves each choice to a policy: a small network trained with PPO (Stable-Baselines3) in the emulated plant, one for each plant. The policy is fixed when the planner runs. [Developer notes](dev.md#training-and-policy-files) describe the training.

### Claude's review

Claude reaches the plant only through 10 tools. Four are its state feed: an overview of what needs attention, a search of the open orders, one machine with its queue, and one product family. Five are its write-back path, the only changes it can make:

- move a waiting job, to any place in the queue of any machine of its group,
- hold a job, so that its machine skips it,
- release a held job,
- repair a machine, also a busy one that is nearly worn out, which the planner leaves alone,
- change a family's stock cover, from 0 to 48 ticks.

Claude never creates or cancels a job. The last tool records a request it can't carry out.

### Benchmark planners and shadow mode

- **Benchmark planners**: the planners running the plant alone. Claude's review is measured against the first three on the same orders.
- **Shadow mode**: a planner runs the plant alone while Claude reviews every tick on a copy of it. What Claude would change is recorded and never applied.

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

- **Decision log and tick records**: Every tick leaves a row from the planner and one from Claude: the state seen, each action with the plant's answer, and a note. A stored run can be exported as one JSON line per tick.
- **Operational metrics**: Profit, on-time delivery, lateness, fill rate, utilization, changeovers, downtime, repairs and average stock, for the whole plant, each machine group and each machine.
- **Memory**: The plant's history and the decision log go to a SQLite file, `factory.db`. Conversations stay in memory, for the life of the process.
- **Long sessions**: The repeated part of each request is read from Anthropic's prompt cache at a fraction of the price. Once a request passes 150,000 input tokens, Claude summarizes the earlier conversation and goes on from the summary.

## Scale

The large plant has 250 times the small one's SKUs. What Claude is sent doesn't grow with them, and a tick still takes seconds to compute:

- **Instructions**: On the large plant, the system instruction and the descriptions of the 10 tools stay under 16,000 characters together. A test checks this.
- **Tool answers**: The answers to Claude's reads and changes are kept under 6,000 characters each. A longer list is cut, and says how many more there are and how to narrow the search.
- **Conversation**: On autopilot each tick is a new one, so it doesn't grow with the ticks either.
- **Time**: A test checks that three ticks of the large plant, planned and stored, take under 15 seconds without Claude.

The decision log stores a summary of the plant's state, with a line per machine group and product family and none per SKU. A test keeps it under 20,000 characters on the large plant. A config holds a count of SKUs per family, never a line per SKU.

In the [evaluation report](evaluation.md), Claude's review cost $0.024 a tick on the small plant and $0.046 on the large one. The largest prompts were 10,255 and 12,130 tokens. What Claude is sent depends on the orders and machines that need attention.
