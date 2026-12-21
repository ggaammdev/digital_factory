# Evaluation report

This report measures Digital Factory's control logic, Claude (`claude-opus-5-5`) deciding every tick, on the emulated plant, against benchmark rules that stand in for a plant's existing control logic.

It is written by `python -m digital_factory.evaluation report` from the `result.json` files of the 129 runs the evaluation harness stored, and from nothing else: every number in it comes from those files. Run on the same runs, the command writes the same file.

In short:

- **The simple plant**: the agent's mean profit on seeds 0-2 was $2,096.35, against $923.84 for the best rule on them, `match_forecast`. The agent made more profit than every rule on each of its 3 seeds.
- **The complex plant**: the agent's mean profit on seeds 0-2 was $7,605.33, against $4,686.28 for the best rule on them, `match_forecast`. The agent made more profit than every rule on each of its 3 seeds.
- **Shadow mode** on the complex plant, beside `match_forecast`: the agent and the rule started the same units on 0.0% to 2.8% of the ticks (see section 4).
- **Cost**: $23.66 for the 9 runs on Claude, $0.0195 to $0.0559 per decision.

## 1. What was measured

The runs finished on 2026-12-21, between 06:06 and 07:10 UTC. Every run records the commit it measured, `a645f08a896a9fca2422f9816fca75fd73b08691`, with no uncommitted changes in tracked files.

Plant configs: simple (`configs/simple.toml`) and complex (`configs/complex.toml`).

| Plant config | Decider | Mode | Seeds | Ticks | Runs | Complete |
|---|---|---|---:|---:|---:|---:|
| simple | Agent (claude-opus-5-5) | closed-loop control, fallback `match_forecast` | 0-2 | 72 | 3 | 3 |
| simple | `idle` | benchmark rule | 0-19 | 72 | 20 | 20 |
| simple | `match_forecast` | benchmark rule | 0-19 | 72 | 20 | 20 |
| simple | `max_production` | benchmark rule | 0-19 | 72 | 20 | 20 |
| complex | Agent (claude-opus-5-5) | closed-loop control, fallback `match_forecast` | 0-2 | 72 | 3 | 3 |
| complex | `idle` | benchmark rule | 0-19 | 72 | 20 | 20 |
| complex | `match_forecast` | benchmark rule | 0-19 | 72 | 20 | 20 |
| complex | `max_production` | benchmark rule | 0-19 | 72 | 20 | 20 |
| complex | Agent (claude-opus-5-5) | shadow mode beside `match_forecast` | 0-2 | 72 | 3 | 3 |

The deciders:

- **The agent** is Claude deciding every tick in closed-loop control: it reads the plant's state and forecast through its tools and acts through the write-back path, starting and cancelling jobs, repairing machines and changing shifts. If a turn fails or is refused, the fallback rule runs that tick.
- **`idle`** never acts; the plant still pays its running cost every tick. It is the floor any controller should beat.
- **`match_forecast`** starts what the forecast says will sell once the units are ready, and keeps the cost of a repair in reserve.
- **`max_production`** keeps every machine as full as the cash allows and ignores demand.
- **Shadow mode**: a rule, the driver, runs the plant while the agent decides every tick on a copy of it; the agent's decisions are recorded and compared, never applied.

A seed fixes the plant's random draws: its demand and prices, the forecast's noise and the draws for breakdowns (whose chance depends on a machine's health). So on a seed the agent and every rule face the same market.

The measures, over the run:

- **Profit**: cash at the end less cash at the start. Unsold stock and units still in production are not valued in it.
- **Met demand**: units sold as a share of units demanded.
- **Line utilization**: units on the machines each tick as a share of their capacity, averaged over the ticks.
- **Average stock**: finished units waiting to be sold at the end of a tick, averaged over the ticks.
- **Repairs**: machine repairs made.
- **Downtime ticks**: ticks a machine spent broken down, its jobs paused, added up over the machines.
- **Changeovers**: jobs started on a machine that last made another product, added up over the machines.

## 2. The simple plant

Plant config `configs/simple.toml`: machine `line`; product `unit`. Each row gives the means over its runs, except Min and Max: the lowest and highest profit of a run.

| Decider | Seeds | Runs | Profit, mean | Min | Max | Met demand | Line utilization | Average stock | Repairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agent (claude-opus-5-5) | 0-2 | 3 | $2,096.35 | $1,239.58 | $2,621.19 | 83.7% | 58.5% | 1.0 | 3.0 |
| `match_forecast` | 0-19 | 20 | $945.59 | $189.11 | $1,791.64 | 79.2% | 54.9% | 0.6 | 2.0 |
| `match_forecast` | 0-2 | 3 | $923.84 | $189.11 | $1,791.64 | 78.7% | 55.0% | 0.5 | 2.0 |
| `max_production` | 0-19 | 20 | -$5,751.40 | -$6,287.22 | -$5,203.25 | 92.3% | 79.0% | 52.3 | 3.0 |
| `max_production` | 0-2 | 3 | -$5,515.97 | -$5,749.38 | -$5,302.85 | 92.5% | 79.5% | 52.1 | 3.0 |
| `idle` | 0-19 | 20 | -$21,600.00 | -$21,600.00 | -$21,600.00 | 0.0% | 0.0% | 0.0 | 0.0 |
| `idle` | 0-2 | 3 | -$21,600.00 | -$21,600.00 | -$21,600.00 | 0.0% | 0.0% | 0.0 | 0.0 |

Profit seed by seed, agent (claude-opus-5-5) against each rule:

| Seed | Agent (claude-opus-5-5) | `match_forecast` | `max_production` | `idle` |
|---:|---:|---:|---:|---:|
| 0 | $2,621.19 | $1,791.64 | -$5,302.85 | -$21,600.00 |
| 1 | $2,428.27 | $790.78 | -$5,495.67 | -$21,600.00 |
| 2 | $1,239.58 | $189.11 | -$5,749.38 | -$21,600.00 |

- Against `match_forecast`: the agent made more profit on each of the 3 seeds, by $829.55 to $1,637.49.
- Against `max_production`: the agent made more profit on each of the 3 seeds, by $6,988.96 to $7,924.04.
- Against `idle`: the agent made more profit on each of the 3 seeds, by $22,839.58 to $24,221.19.

Where a rule's mean on the agent's seeds (0-2) was higher than the agent's:

- Profit: no rule.
- Met demand: `max_production`, 92.5% against 83.7%.
- Line utilization: `max_production`, 79.5% against 58.5%.

The plant refused none of the actions in these runs.

## 3. The complex plant

Plant config `configs/complex.toml`: machines `M1`, `M2` and `M3`; products `A` and `B`. Each row gives the means over its runs, except Min and Max: the lowest and highest profit of a run. Downtime ticks and changeovers are added up over the machines in each run.

| Decider | Seeds | Runs | Profit, mean | Min | Max | Met demand | Line utilization | Average stock | Repairs | Downtime ticks | Changeovers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Agent (claude-opus-5-5) | 0-2 | 3 | $7,605.33 | $7,230.32 | $8,354.73 | 90.3% | 85.7% | 15.3 | 11.3 | 0.0 | 6.0 |
| `match_forecast` | 0-19 | 20 | $4,251.19 | $1,331.22 | $5,598.43 | 75.8% | 68.3% | 1.1 | 5.5 | 5.4 | 9.0 |
| `match_forecast` | 0-2 | 3 | $4,686.28 | $4,280.94 | $5,232.89 | 77.4% | 68.2% | 1.1 | 5.3 | 5.0 | 10.0 |
| `max_production` | 0-19 | 20 | -$7,189.26 | -$8,344.34 | -$4,652.24 | 89.0% | 99.4% | 69.7 | 7.8 | 7.5 | 0.0 |
| `max_production` | 0-2 | 3 | -$7,612.30 | -$8,241.32 | -$6,677.31 | 89.6% | 98.6% | 70.5 | 8.0 | 7.3 | 0.0 |
| `idle` | 0-19 | 20 | -$36,000.00 | -$36,000.00 | -$36,000.00 | 0.0% | 0.0% | 0.0 | 0.0 | 0.0 | 0.0 |
| `idle` | 0-2 | 3 | -$36,000.00 | -$36,000.00 | -$36,000.00 | 0.0% | 0.0% | 0.0 | 0.0 | 0.0 | 0.0 |

Profit seed by seed, agent (claude-opus-5-5) against each rule:

| Seed | Agent (claude-opus-5-5) | `match_forecast` | `max_production` | `idle` |
|---:|---:|---:|---:|---:|
| 0 | $7,230.95 | $4,545.02 | -$7,918.27 | -$36,000.00 |
| 1 | $8,354.73 | $5,232.89 | -$6,677.31 | -$36,000.00 |
| 2 | $7,230.32 | $4,280.94 | -$8,241.32 | -$36,000.00 |

- Against `match_forecast`: the agent made more profit on each of the 3 seeds, by $2,685.93 to $3,121.84.
- Against `max_production`: the agent made more profit on each of the 3 seeds, by $15,032.04 to $15,471.64.
- Against `idle`: the agent made more profit on each of the 3 seeds, by $43,230.32 to $44,354.73.

Where a rule's mean on the agent's seeds (0-2) was higher than the agent's:

- Profit: no rule.
- Met demand: no rule.
- Line utilization: `max_production`, 98.6% against 85.7%.

The plant refused none of the actions in these runs.

## 4. Shadow mode

In shadow mode a benchmark rule, the driver, runs the plant every tick, standing in for a plant's existing control logic. The agent decides every tick too, on a copy of the plant made at the start of its turn: its actions go to the copy and are recorded, never applied to the plant. Its decisions are then compared with the driver's.

Shadow decisions are not applied, so their outcomes are not measured here: the agent's outcomes are compared with the rules' in sections 2 and 3, where it runs the plant in closed-loop control.

The agent (claude-opus-5-5) beside `match_forecast` on the complex plant:

| Seed | Ticks compared | Same | Mean difference (units) | Agent actions | Refused | Plant profit (`match_forecast`) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 72 | 0.0% | 4.16 | 276 | 0 | $4,545.02 |
| 1 | 72 | 1.4% | 4.54 | 235 | 0 | $5,232.89 |
| 2 | 72 | 2.8% | 4.41 | 258 | 0 | $4,280.94 |

The plant's profit in a shadow run is the driver's: `match_forecast` ran the plant. It equals that of `match_forecast`'s own runs on seeds 0, 1 and 2.

Ticks compared are the ticks both decided. Same is the share of them on which the agent and the driver started equal units of every product. Mean difference is the absolute difference in units started, averaged over the compared ticks and the products. Agent actions counts every action of the agent; Refused, those its copy of the plant refused.

Reading the Same column: a tick counts as the same only if both started equal units of every product, so one unit of difference makes it differ. And in shadow mode the agent's jobs are not applied, so they never fill its copy of the plant: each of its turns starts from the plant as the driver runs it, with only the driver's jobs in production, and capacity the agent filled on one turn is free again on the next. So the agent tends to start more units than the driver: over the 216 compared ticks, the agent started more units in total than the driver on 209, fewer on 3 and as many on 4.

The largest disagreements on the complex plant: on each seed, the 3 ticks with the largest difference in units started (or fewer, if fewer ticks differ), with the agent's note on its decision.

| Seed | Tick | Agent started | `match_forecast` started | Difference | Agent's note |
|---:|---:|---|---|---:|---|
| 0 | 0 | A 26, B 8 | A 7, B 0 | 27 | I recorded three jobs in shadow mode, so none of them were applied: 12 A on M2, 14 A on M1 and 8 B on M3. The A units cover demand of 7 to 9 a tick at the price peak from tick 4, and the B units stock up ahead of B's demand peak around tick 18. |
| 0 | 1 | A 19, B 8 | A 8, B 0 | 19 | In shadow mode, so not applied: I recorded 14 A on M1, 5 A on M2 to fill it to capacity, and 8 B on M3, because the other controller only has 7 A in production and A demand of 6 to 9 a tick is forecast from tick 5. |
| 0 | 69 | A 14, B 4 | A 1, B 1 | 16 | M2 has broken down with 12 A paused, so in shadow mode (not applied) I recorded repairs of all three machines, 14 A on M1 (no changeover now) for A demand of 8 to 9 a tick at ticks 75 to 79, and 4 B to fill M3. |
| 1 | 0 | A 28, B 8 | A 9, B 1 | 26 | I started 28 units of A (12 on M2, 16 on M1) and 8 units of B on M3. Shadow mode was on, so the jobs were recorded but not applied. The A units would be ready to sell into forecast demand of about 8 per tick at prices up to about $128, and the B units into steady demand of 1 to 2 per tick. |
| 1 | 1 | A 19, B 8 | A 8, B 2 | 17 | I queued 16 A on idle M1, topped up M2 with 3 more A and added 8 B on M3 (shadow mode, not applied). That covers A demand of about 7 per tick from tick 5 and the B demand rising toward tick 18. |
| 1 | 44 | A 19, B 4 | A 4, B 2 | 17 | I started 14 A on M1 (6 ticks with changeover), 5 A on M2 and 4 B on M3 (shadow mode, not applied) for A demand of 7 to 9 per tick at $117 to $128 over ticks 49 to 54. |
| 2 | 0 | A 28, B 6 | A 7, B 0 | 27 | Tick 0 (shadow mode, so these were recorded but not applied): I started 12 A on M2 and 16 A on M1, ready at tick 4 when A demand is forecast at 7–9 per tick, plus 6 B on M3 for the slower B demand that rises toward tick 18; materials total $1,840 against $8,000 cash. |
| 2 | 43 | A 23, B 0 | A 4, B 1 | 20 | Tick 43 (shadow mode, recorded but not applied): I'd repair M3 (17.5 health) and M2 (57) for $500, then fill M2 with 7 A and put 16 A on the idle M1 (6 ticks with changeover). Only 5 A are in progress against A demand rising to 6–9 per tick from tick 48. |
| 2 | 1 | A 21, B 6 | A 7, B 1 | 19 | Tick 1 (shadow mode, so these were recorded but not applied): I'd fill M1 with 16 A, put 5 more A on M2 and start 6 B on M3, because the other controller is running only 7 A while A demand is forecast at 6–9 per tick. |

## 5. Cost

Only the agent's runs call Claude; the benchmark rules call no model and cost nothing. A decision is one completed turn of the agent, one tick, so the cost per decision is a run's cost divided by its completed turns. Requests count every call to Claude, several per turn when it calls tools; the largest prompt is the longest single request, in tokens.

| Run | Seed | Cost | Requests | Largest prompt | Agent turns | Cost per decision | Fallback ticks | Compaction |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| simple, closed-loop control | 0 | $1.6238 | 213 | 47,055 | 72/72 | $0.0226 | 0 | no |
| simple, closed-loop control | 1 | $1.6681 | 212 | 48,609 | 72/72 | $0.0232 | 0 | no |
| simple, closed-loop control | 2 | $1.7670 | 214 | 50,237 | 72/72 | $0.0245 | 0 | no |
| complex, closed-loop control | 0 | $1.7406 | 184 | 54,123 | 72/72 | $0.0242 | 0 | no |
| complex, closed-loop control | 1 | $1.4010 | 160 | 44,869 | 72/72 | $0.0195 | 0 | no |
| complex, closed-loop control | 2 | $3.5818 | 216 | 103,553 | 72/72 | $0.0497 | 0 | no |
| complex, shadow mode | 0 | $4.0248 | 216 | 119,676 | 72/72 | $0.0559 | - | no |
| complex, shadow mode | 1 | $3.8433 | 216 | 113,730 | 72/72 | $0.0534 | - | no |
| complex, shadow mode | 2 | $4.0106 | 216 | 118,328 | 72/72 | $0.0557 | - | no |

Total cost of the 9 runs on Claude in this report: $23.66.

By kind of run:

| Runs | Count | Mean cost | Range | Cost per decision | Largest prompt |
|---|---:|---:|---:|---:|---:|
| simple, closed-loop control | 3 | $1.69 | $1.62 to $1.77 | $0.0234 | 47,055 to 50,237 |
| complex, closed-loop control | 3 | $2.24 | $1.40 to $3.58 | $0.0311 | 44,869 to 103,553 |
| complex, shadow mode | 3 | $3.96 | $3.84 to $4.02 | $0.0550 | 113,730 to 119,676 |

On the complex plant a run in shadow mode cost 1.8 times a closed-loop run, on average ($3.96 against $2.24).

- Fallback: the fallback rule ran no tick in these runs.
- In shadow mode the driver runs every tick, so there is no fallback.
- Compaction (the conversation summarized when it grew long) happened in no run, so every request is counted in full.

## 6. Limits

- **Few seeds.** The agent ran on 3 seeds (0-2), once on each, the rules on 20 seeds. That gives a rough comparison, not a statistically strong one.
- **An emulated plant with invented rules.** Its demand, prices, costs and breakdowns are made up, and no company's data is in it.
- **Nothing here has been validated against a real plant.** The tests verify that the system follows its own rules.
- **The model's answers vary between runs.** The same seed run again can give other decisions, another profit and another cost. A rule's run on a seed repeats exactly.
- **Profit counts cash only.** Stock and units still in production at the last tick are not valued in it, whoever holds more of them.

## 7. How to reproduce

From the repository root, after the README's setup. A run whose folder already holds a `result.json` is skipped, so start with no `runs/` folder to measure afresh. Each `result.json` names its plant config; the commands use its file: `configs/simple.toml` and `configs/complex.toml`.

Free, the benchmark rules:

```bash
python -m digital_factory.evaluation run --config configs/simple.toml --who rules --seeds 0-19 --ticks 72
python -m digital_factory.evaluation run --config configs/complex.toml --who rules --seeds 0-19 --ticks 72
```

**Paid**: these call Claude and are billed. They need Claude credentials and `--paid`, and the harness's budget guard checks each run before it starts.

```bash
python -m digital_factory.evaluation run --config configs/simple.toml --who agent --seeds 0-2 --ticks 72 --model claude-opus-5-5 --paid
python -m digital_factory.evaluation run --config configs/complex.toml --who agent --seeds 0-2 --ticks 72 --model claude-opus-5-5 --paid
python -m digital_factory.evaluation shadow --config configs/complex.toml --driver match_forecast --seeds 0-2 --ticks 72 --model claude-opus-5-5 --paid
```

Then this report:

```bash
python -m digital_factory.evaluation report
```
