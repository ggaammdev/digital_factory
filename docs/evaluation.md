# Evaluation report

Digital Factory schedules a plant's customer orders on its machines, hour after hour, by itself. This report measures how well it does that on emulated plants: factories that exist only in software, with invented orders, prices and breakdowns. The small plant has 4 machines and makes 20 products. The large plant has 20 machines and makes 5,000 products.

Time moves in ticks of about an hour. Each tick a **planner** decides what each machine makes next. By default that is the **RL planner** (`rl`), a reinforcement-learning planner, trained with PPO (Stable-Baselines3) in the emulated plant. The report compares it with 4 planners that need no training. Claude, an AI model, answers a person's questions in the chat and carries out what they ask.

A run has a seed, a number that fixes its luck: which orders arrive when, and the chance events that break down worn machines. Runs on the same seed face the same orders. Two figures sum a run up: its profit, and its **fill rate**, the share delivered of what customers ordered from stock. Fill rates are compared in percentage points, or points for short.

All planners have a setting, the **stock cover**, for how many ticks of expected demand they keep in stock, and unless a line says otherwise, the figures are at 6 ticks.

`python -m digital_factory.evaluation report` writes this report from 2,902 stored runs and the facts stored with the RL planner. The same files give the same report.

In short:

- **The RL planner clearly earned more than `family_batch`, a fixed rule, on the small and large plants, but sold less from stock.** In runs of 50 ticks (about 2 days) and 200 ticks (about 8 days) it made 22.2% to 37.4% more on the small plant and 6.7% to 10.4% more on the large plant, at a fill rate 10.8 to 15.8 points lower. A company that sells from stock may well object to that.
- **It clearly earned more than `hand_set`, which needs no training, on the large plant only.** `hand_set` decides as often, by a score whose weights a person set. On the small plant the RL planner made 14.3% more on seeds 0-19, and on others 4.2% more over 50 ticks and 0.1% less over 200 ticks, so the training shows no clear gain there. On the large plant the RL planner made 3.2% to 11.2% more. In every set of runs it had a fill rate 7.8 to 9.7 points lower.
- **A single run can go the other way.** Over 50 ticks the RL planner earned less than `family_batch` on 12 of 120 seeds of the small plant (seed 0 is one) and 3 of 40 seeds of the large plant.
- **With a stock cover of 18 instead of 6 ticks, the RL planner clearly earned more over 200 ticks on the small and large plants, but less over 50 ticks.** Over 200 ticks the RL planner made 5.1% more on the small plant and 2.0% more on the large plant, at a fill rate 18.6 to 22.0 points higher. On the large plant 15 ticks made 0.7% more than 18, at a fill rate 1.5 points lower. Over 50 ticks it made 13.5% less on the small plant and 14.7% less on the large plant, mostly because what is left at the end counts for nothing. Its lead at that cover is clear over `family_batch` on the small and large plants, and over `hand_set` on no plant.
- **Claude in the chat carried out all 28 requests its tools allow, and changed nothing it wasn't asked to.** In all, 47 of 48 messages passed the checks, which don't catch every slip. That is 4 conversations: examples, not a rate.
- **Claude's review of every tick is an option, off by default, and little measured.** Against `family_batch` alone it made 7.2% more on the small plant, at a fill rate 7.7 points higher, and 9.1% more on the large plant, at a fill rate 0.5 points lower. That is 2 runs: examples, not proof of a gain.
- **The planners cost nothing to run; Claude is billed by use.** A message in the chat cost less than a tenth of a cent on `claude-haiku-5-5` and $0.013 to $0.015 on `claude-opus-5-5`. The review cost $0.024 a tick on the small plant and $0.046 a tick on the large plant.

## 1. What was measured

| Plant config | Who decides | Seeds | Length of a run | Runs |
|---|---|---|---|---:|
| small | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 0-19 | 50 ticks | 100 |
| small | `rl`, `hand_set` and `family_batch` | 2000-2099 | 50 ticks | 300 |
| small | `rl`, `hand_set` and `family_batch` | 2000-2039 | 200 ticks | 120 |
| large | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 0-19 | 50 ticks | 100 |
| large_no_stock | `family_batch` | 0-19 | 50 ticks | 20 |
| large | `rl`, `hand_set` and `family_batch` | 2000-2019 | 50 ticks | 60 |
| large | `rl`, `hand_set` and `family_batch` | 2000-2011 | 200 ticks | 36 |
| small, at a stock cover of 6, 9, 12, 15, 18 and 24 ticks | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 2000-2039 | 200 ticks | 1,200 |
| small, at a stock cover of 18 ticks | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 2000-2099 | 50 ticks | 500 |
| large, at a stock cover of 6, 9, 12, 15, 18 and 24 ticks | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 2000-2011 | 200 ticks | 360 |
| large, at a stock cover of 18 ticks | `rl`, `hand_set`, `family_batch`, `earliest_due` and `first_come` | 2000-2019 | 50 ticks | 100 |
| small | `family_batch` with Claude's review | 0 | 50 ticks | 1 |
| large | `family_batch` with Claude's review | 0 | 50 ticks | 1 |
| small | Claude in the chat (`claude-haiku-5-5`) | 0 | 20 ticks, then 12 messages | 1 |
| small | Claude in the chat (`claude-opus-5-5`) | 0 | 20 ticks, then 12 messages | 1 |
| large | Claude in the chat (`claude-haiku-5-5`) | 0 | 20 ticks, then 12 messages | 1 |
| large | Claude in the chat (`claude-opus-5-5`) | 0 | 20 ticks, then 12 messages | 1 |

No stored run is left out.

**The planners.** Each turns new orders into jobs, makes stock ahead for the products sold from stock, and repairs machines that are broken, or worn and idle. They differ in what a machine makes next:

- `rl`: the RL planner. It decides again every tick what each machine makes next, and a small trained network makes each choice.
- `hand_set`: it decides again every tick too, but by a score whose weights a person set. Nothing in it is trained.
- `family_batch`: a dispatch rule. It places each job once and never moves it. A new job goes right after one of the same product family that is due at about the same time, which saves resetting the machine. If there is none, it does as `earliest_due`.
- `earliest_due`: a dispatch rule. A new job goes to the machine with the least queued work, ahead of the jobs there that are due later.
- `first_come`: a dispatch rule. A new job goes to the end of the queue of the machine with the least queued work.

`rl` and `hand_set` also repair a busy machine that is badly worn and has much work waiting.

**The figures.** Some products are made to order and have a due time. The others are sold from stock, to customers who want them at once and don't wait.

- **Profit**: the price of all that was shipped, less penalties for late orders and the costs of materials, running the plant, holding stock and repairs. Stock and unfinished jobs left at the end count for nothing.
- **Fill rate**: of the units that customers ordered from stock, the share delivered. The rest are lost sales.
- **On-time delivery**: of the made-to-order orders that fell due during the run, the share shipped by their due time.
- **Stock orders lost**: orders from stock of which not one unit could be delivered.
- **Changeovers**: time lost resetting machines from one product family to another, added up over the machines, in ticks.

Rows of planners are in order of profit. The figures are means over the row's runs, except the lowest and the highest profit.

## 2. The small plant

The plant has 4 machines in 2 groups and makes 20 products. About 151 orders arrive in a run of 50 ticks. Its prices and costs are in `configs/small.toml`. The table is of seeds 0-19:

| Planner | Mean profit | Fill rate | On-time delivery | Stock orders lost | Changeovers | Lowest profit | Highest profit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rl`, the RL planner | $22,626 | 68.2% | 96.7% | 19.9 | 20.7 | $10,918 | $34,515 |
| `hand_set` | $19,795 | 76.7% | 96.3% | 13 | 26.7 | $8,428 | $31,163 |
| `family_batch` | $17,406 | 83.2% | 89.5% | 9.7 | 14.6 | $8,232 | $32,077 |
| `first_come` | $14,402 | 72.1% | 89.4% | 16.4 | 38.8 | $2,801 | $23,786 |
| `earliest_due` | $13,750 | 82.3% | 89.2% | 9.3 | 40.9 | $6,700 | $24,883 |

The RL planner, on the same orders:

- **Against `family_batch`:** $5,220 more profit a run (30.0% more: $22,626 against $17,406), at a fill rate 15.0 points lower (68.2% against 83.2%). It earned more on 15 of 20 seeds; seed by seed, from $5,339 less to $19,271 more. **It earned less on seed 0 ($3,305 less), seed 3 ($5,339 less), seed 5 ($1,036 less), seed 12 ($1,183 less) and seed 13 ($1,042 less).**
- **Against `hand_set`:** $2,831 more profit a run (14.3% more: $22,626 against $19,795), at a fill rate 8.5 points lower (68.2% against 76.7%). It earned more on 14 of 20 seeds; seed by seed, from $1,566 less to $9,101 more. **It earned less on seed 0 ($1,491 less), seed 1 ($1,566 less), seed 8 ($439 less), seed 10 ($291 less), seed 12 ($610 less) and seed 19 ($72 less).**

**Don't go by this lead over `hand_set` alone:** taking all sets of runs together, it isn't clear that there is one (see "More seeds and longer runs").

On seed 0, which Claude's review and the check of the chat ran on too, the RL planner earned less than `family_batch` and `hand_set`. Somebody who runs that seed will see it behind after 50 ticks.

## 3. The large plant

The plant has 20 machines in 5 groups and makes 5,000 products. About 1,003 orders arrive in a run of 50 ticks. Its prices and costs are in `configs/large.toml`. The table is of seeds 0-19:

| Planner | Mean profit | Fill rate | On-time delivery | Stock orders lost | Changeovers | Lowest profit | Highest profit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rl`, the RL planner | $236,355 | 74.2% | 98.2% | 132.3 | 261.8 | $202,340 | $260,768 |
| `family_batch` | $221,370 | 85.0% | 92.3% | 69.2 | 223.2 | $195,661 | $249,789 |
| `hand_set` | $215,771 | 83.9% | 98.9% | 73.6 | 288.3 | $185,282 | $251,407 |
| `family_batch`, no stock kept | $151,563 | 0.0% | 99.0% | 606 | 146.8 | $108,996 | $196,081 |
| `first_come` | $130,530 | 58.7% | 83.8% | 209.5 | 410.2 | $113,874 | $142,975 |
| `earliest_due` | $127,001 | 81.8% | 74.1% | 82.7 | 421.9 | $99,934 | $149,452 |

The RL planner, on the same orders:

- **Against `family_batch`:** $14,985 more profit a run (6.8% more: $236,355 against $221,370), at a fill rate 10.8 points lower (74.2% against 85.0%). It earned more on 18 of 20 seeds; seed by seed, from $9,399 less to $30,777 more. **It earned less on seed 2 ($1,573 less) and seed 7 ($9,399 less).**
- **Against `hand_set`:** $20,584 more profit a run (9.5% more: $236,355 against $215,771), at a fill rate 9.7 points lower (74.2% against 83.9%). It earned more on 20 of 20 seeds; seed by seed, from $6,039 more to $34,045 more.

**No stock kept.** In one row a setting is changed (`configs/large_no_stock.toml`): no stock is made for the products sold from stock. `family_batch` then made $69,807 less a run than with stock, at a fill rate of 0.0% against 85.0%. So lost stock sales do cost money.

## 4. More seeds and longer runs

A few seeds can favour one planner by luck. And a run begins with an empty plant, so a short one says little about how a planner does once queues have built up. So three of the planners also ran other seeds, for 50 ticks (about 2 days) and 200 ticks (about 8 days):

| Plant | Ticks | Seeds | Planner | Mean profit | Fill rate | On-time delivery | Stock orders lost | Changeovers |
|---|---|---|---|---:|---:|---:|---:|---:|
| small | 50 | 2000-2099 | `rl`, the RL planner | $22,664 | 69.2% | 97.1% | 19.7 | 21.4 |
| small | 50 | 2000-2099 | `hand_set` | $21,757 | 77.9% | 96.7% | 12.8 | 26.4 |
| small | 50 | 2000-2099 | `family_batch` | $16,498 | 84.7% | 87.4% | 8.3 | 15.5 |
| small | 200 | 2000-2039 | `hand_set` | $141,050 | 75.5% | 97.5% | 52.9 | 99.6 |
| small | 200 | 2000-2039 | `rl`, the RL planner | $140,862 | 66.7% | 97.8% | 80.8 | 81.5 |
| small | 200 | 2000-2039 | `family_batch` | $115,259 | 82.5% | 85.2% | 35 | 76.4 |
| large | 50 | 2000-2019 | `rl`, the RL planner | $240,639 | 74.5% | 97.8% | 125.7 | 253.3 |
| large | 50 | 2000-2019 | `family_batch` | $225,614 | 85.6% | 92.0% | 64.7 | 218 |
| large | 50 | 2000-2019 | `hand_set` | $216,354 | 83.9% | 98.8% | 72 | 280.3 |
| large | 200 | 2000-2011 | `rl`, the RL planner | $1,234,462 | 72.0% | 97.6% | 552.8 | 931.6 |
| large | 200 | 2000-2011 | `hand_set` | $1,195,754 | 79.8% | 96.0% | 360.4 | 953.2 |
| large | 200 | 2000-2011 | `family_batch` | $1,118,599 | 86.0% | 86.4% | 226.1 | 829.3 |

The RL planner against the other two in every set of runs, a run on average, with the number of seeds on which it earned more:

| Plant | Ticks | Seeds | Profit against `family_batch` | Fill rate | Earned more on | Profit against `hand_set` | Fill rate | Earned more on |
|---|---|---|---:|---:|---:|---:|---:|---:|
| small | 50 | 0-19 | +$5,220 (+30.0%) | -15.0 points | 15 of 20 | +$2,831 (+14.3%) | -8.5 points | 14 of 20 |
| small | 50 | 2000-2099 | +$6,166 (+37.4%) | -15.5 points | 93 of 100 | +$907 (+4.2%) | -8.7 points | 58 of 100 |
| small | 200 | 2000-2039 | +$25,603 (+22.2%) | -15.8 points | 40 of 40 | -$188 (-0.1%) | -8.8 points | 21 of 40 |
| large | 50 | 0-19 | +$14,985 (+6.8%) | -10.8 points | 18 of 20 | +$20,584 (+9.5%) | -9.7 points | 20 of 20 |
| large | 50 | 2000-2019 | +$15,025 (+6.7%) | -11.1 points | 19 of 20 | +$24,285 (+11.2%) | -9.4 points | 20 of 20 |
| large | 200 | 2000-2011 | +$115,863 (+10.4%) | -14.0 points | 12 of 12 | +$38,708 (+3.2%) | -7.8 points | 12 of 12 |

What follows. A lead counts as clear if, in every set of runs, the mean difference is at least twice its standard error, a measure of what the luck of the seeds does to it:

- **On the small plant it clearly earned more than `family_batch`:** 22.2% to 37.4% more, at a fill rate 15.0 to 15.8 points lower. On seeds 2000-2039, which ran at both lengths, it made 33.9% more over 50 ticks at a fill rate 17.0 points lower, and 22.2% more over 200 at a fill rate 15.8 points lower.
- **On the small plant it didn't clearly earn more than `hand_set`:** 14.3% more on seeds 0-19 over 50 ticks, 4.2% more on seeds 2000-2099 over 50 ticks and 0.1% less on seeds 2000-2039 over 200 ticks, at a fill rate 8.5 to 8.8 points lower. On seeds 2000-2039, which ran at both lengths, it made 1.2% more over 50 ticks at a fill rate 9.5 points lower, and 0.1% less over 200 at a fill rate 8.8 points lower. So the larger lead on seeds 0-19 comes from those seeds more than from the length of the runs.
- **On the large plant it clearly earned more than `family_batch`:** 6.7% to 10.4% more, at a fill rate 10.8 to 14.0 points lower. On seeds 2000-2011, which ran at both lengths, it made 6.6% more over 50 ticks at a fill rate 11.4 points lower, and 10.4% more over 200 at a fill rate 14.0 points lower.
- **On the large plant it clearly earned more than `hand_set`:** 3.2% to 11.2% more, at a fill rate 7.8 to 9.7 points lower. On seeds 2000-2011, which ran at both lengths, it made 11.7% more over 50 ticks at a fill rate 10.1 points lower, and 3.2% more over 200 at a fill rate 7.8 points lower.

## 5. The stock sales the RL planner loses

The RL planner's fill rate was lower than that of `family_batch` in every set of runs. The cells show the RL planner / `hand_set` / `family_batch`, a run on average:

| Plant | Ticks | Seeds | Fill rate | Units in stock, on average | On-time delivery | Late penalties | Orders cancelled |
|---|---|---|---:|---:|---:|---:|---:|
| small | 50 | 0-19 | 68.2% / 76.7% / 83.2% | 89.5 / 96.5 / 99 | 96.7% / 96.3% / 89.5% | $346 / $432 / $1,550 | 0 / 0 / 0.6 |
| small | 50 | 2000-2099 | 69.2% / 77.9% / 84.7% | 88.9 / 94.2 / 98.5 | 97.1% / 96.7% / 87.4% | $487 / $492 / $2,305 | 0 / 0 / 0.6 |
| small | 200 | 2000-2039 | 66.7% / 75.5% / 82.5% | 80.9 / 86.4 / 101.4 | 97.8% / 97.5% / 85.2% | $2,031 / $2,194 / $18,390 | 0 / 0 / 7.8 |
| large | 50 | 0-19 | 74.2% / 83.9% / 85.0% | 497.6 / 563.8 / 552.3 | 98.2% / 98.9% / 92.3% | $618 / $414 / $6,786 | 0 / 0 / 0.8 |
| large | 50 | 2000-2019 | 74.5% / 83.9% / 85.6% | 493.8 / 559.2 / 552.6 | 97.8% / 98.8% / 92.0% | $635 / $383 / $6,279 | 0.1 / 0 / 0.8 |
| large | 200 | 2000-2011 | 72.0% / 79.8% / 86.0% | 466 / 506.5 / 638.7 | 97.6% / 96.0% / 86.4% | $4,970 / $10,244 / $70,847 | 2.2 / 0 / 35.8 |

**What it gets for that.** Against `family_batch` it kept less stock and shipped more of the made-to-order orders on time. A late order loses part of its price every tick, and one that is 12 ticks late is cancelled and pays nothing. The late penalties saved come to 23.1% to 63.9% of its gain. It also sold for 1.2% to 4.8% more in all, although it lost more sales from stock. So against that rule the trade pays here, though the lost sales take away part of the gain.

**What that doesn't explain.** `hand_set` was about as punctual, with a fill rate 7.8 to 9.7 points higher. So being on time doesn't require giving up that much stock. In all, the RL planner sold for 0.6% less to 2.2% more on the small plant and 1.6% to 5.1% more on the large plant than `hand_set` did. The training rewarded money alone, and a customer turned away costs only that one sale. Why the network goes further than `hand_set` can't be read out of it.

**Whether that trade suits a company is for the company to say.** One that sells from stock may well object to it: a customer who finds the shelf empty may not come back, and neither the emulated plant nor the training counts that. A training that charges for lost stock sales might make another trade; this report has none.

## 6. How much stock to keep

When a product's stock and the jobs for it fall short of the stock cover, a planner queues a job for more. The plants' configs set it to 6 ticks. Here the planners ran the same orders at other covers too. The runs at 6 ticks were made again for this, and those that another section has too gave the same figures as there. A difference counts as clear if its mean is at least twice its standard error. A cover is judged so at each length of run. One planner clearly leads another only if it does in every set of runs.

**How the cover was chosen.** The RL planner ran each plant at 6, 9, 12, 15, 18 and 24 ticks, over 200 ticks, on seeds 50000-50039 of the small plant and seeds 50000-50011 of the large plant. Those runs aren't stored with the ones compared in this report, so it can't work the choice out again. The RL planner's policies had been picked on the same seeds. The rule, fixed before those runs: of the covers within 1% of a plant's highest mean profit, take the one with the highest fill rate. **By that rule the best of those tried was 18 ticks** (`configs/small_cover18.toml` and `configs/large_cover18.toml`). The highest profit alone was at 18 ticks on the small plant and 15 ticks on the large plant.

**The small plant,** over 200 ticks, on seeds 2000-2039. The cells show mean profit / fill rate / on-time delivery:

| Stock cover | `rl` | `hand_set` | `family_batch` | `earliest_due` | `first_come` |
|---|---:|---:|---:|---:|---:|
| 6 ticks, as in the config | $140,862 / 66.7% / 97.8% | $141,050 / 75.5% / 97.5% | $115,259 / 82.5% / 85.2% | $76,355 / 78.7% / 65.7% | $104,451 / 64.6% / 85.7% |
| 9 ticks | $144,396 / 75.0% / 97.5% | $145,018 / 82.5% / 97.3% | $119,624 / 87.4% / 86.2% | $75,220 / 85.1% / 64.7% | $93,843 / 71.2% / 80.8% |
| 12 ticks | $145,607 / 80.2% / 97.5% | $146,389 / 86.6% / 97.3% | $120,998 / 90.3% / 86.7% | $79,636 / 89.1% / 65.9% | $87,695 / 76.4% / 77.4% |
| 15 ticks | $146,887 / 84.8% / 97.6% | $147,168 / 89.3% / 97.3% | $122,081 / 90.9% / 87.6% | $79,861 / 91.1% / 66.5% | $83,104 / 81.1% / 75.1% |
| **18 ticks, chosen** | $148,020 / 88.7% / 97.3% | $146,748 / 90.8% / 97.3% | $120,153 / 92.1% / 87.7% | $86,338 / 92.5% / 69.9% | $79,313 / 84.4% / 73.2% |
| 24 ticks | $146,196 / 92.9% / 97.2% | $144,255 / 93.2% / 97.2% | $123,325 / 92.9% / 88.9% | $92,469 / 93.6% / 73.5% | $72,471 / 89.3% / 70.6% |

- **The choice, on these orders:** the RL planner earned the most at 18 ticks: $1,133 more a run (0.8% more, not clear) than at 15, the next best, at a fill rate 3.9 points higher. The rule would choose 18 again.
- **The RL planner at 18 ticks against 6:** $7,158 more profit a run (5.1% more: $148,020 against $140,862), at a fill rate 22.0 points higher (88.7% against 66.7%). It earned more on 37 of 40 seeds; seed by seed, from $4,444 less to $19,462 more. **It earned less on seed 2017 ($823 less), seed 2028 ($2,707 less) and seed 2029 ($4,444 less).** The gain is clear. On-time delivery was 97.3% against 97.8%.
- **The others at 18 ticks against 6:** `hand_set`, `family_batch` and `earliest_due` earned more, `first_come` earned less. All of them delivered more from stock.

**The large plant,** over 200 ticks, on seeds 2000-2011. The cells show mean profit / fill rate / on-time delivery:

| Stock cover | `rl` | `hand_set` | `family_batch` | `earliest_due` | `first_come` |
|---|---:|---:|---:|---:|---:|
| 6 ticks, as in the config | $1,234,462 / 72.0% / 97.6% | $1,195,754 / 79.8% / 96.0% | $1,118,599 / 86.0% / 86.4% | $326,184 / 58.4% / 44.7% | -$89,909 / 38.2% / 42.3% |
| 9 ticks | $1,258,341 / 79.7% / 97.4% | $1,226,495 / 85.6% / 95.8% | $1,138,531 / 91.2% / 86.6% | $304,622 / 66.7% / 38.5% | -$251,105 / 43.7% / 34.2% |
| 12 ticks | $1,268,583 / 85.3% / 96.8% | $1,244,416 / 88.8% / 96.6% | $1,132,981 / 93.1% / 87.0% | $336,388 / 71.1% / 38.1% | -$312,555 / 46.7% / 29.3% |
| 15 ticks | $1,268,663 / 89.1% / 96.5% | $1,245,739 / 90.8% / 97.4% | $1,141,507 / 93.6% / 87.8% | $380,130 / 77.0% / 38.2% | -$341,937 / 49.3% / 27.4% |
| **18 ticks, chosen** | $1,259,363 / 90.6% / 96.3% | $1,251,286 / 92.1% / 97.7% | $1,136,055 / 93.7% / 88.7% | $416,589 / 80.0% / 39.0% | -$362,139 / 51.4% / 25.9% |
| 24 ticks | $1,240,026 / 92.1% / 96.1% | $1,233,111 / 92.5% / 97.8% | $1,142,167 / 93.5% / 90.6% | $493,964 / 84.9% / 42.6% | -$375,705 / 56.6% / 24.3% |

- **The choice, on these orders:** by profit alone 18 ticks wasn't the best here. 12 ticks made $9,220 more a run (0.7% more, clear), at a fill rate 5.3 points lower; 15 ticks made $9,300 more a run (0.7% more, clear), at a fill rate 1.5 points lower. The rule would choose 18 again.
- **The RL planner at 18 ticks against 6:** $24,901 more profit a run (2.0% more: $1,259,363 against $1,234,462), at a fill rate 18.6 points higher (90.6% against 72.0%). It earned more on 11 of 12 seeds; seed by seed, from $7,761 less to $45,656 more. **It earned less on seed 2009 ($7,761 less).** The gain is clear. On-time delivery was 96.3% against 97.6%.
- **The others at 18 ticks against 6:** `hand_set`, `family_batch` and `earliest_due` earned more. `first_come` made a loss at every cover, a larger one the more stock it kept. All of them delivered more from stock. In runs this long `earliest_due` and `first_come` fell behind with their orders: they shipped 39.0% and 25.9% on time (the RL planner 96.3%), paid $253,920 and $201,591 a run in late penalties ($8,539), and had 431.2 and 689.4 orders cancelled (3.8).

**Shorter runs, beside the longer ones.** The cells show the RL planner at the config's cover / at the chosen one, a run on average. The shorter runs at the config's cover are those of the other sections:

| Plant | Ticks | Seeds | Stock cover | Mean profit | Fill rate | On-time delivery | Materials bought | Units in stock, on average |
|---|---|---|---|---:|---:|---:|---:|---:|
| small | 50 | 2000-2099 | 6 / 18 | $22,664 / $19,609 | 69.2% / 87.3% | 97.1% / 96.1% | $90,736 / $97,021 | 88.9 / 154.8 |
| small | 200 | 2000-2039 | 6 / 18 | $140,862 / $148,020 | 66.7% / 88.7% | 97.8% / 97.3% | $353,447 / $374,468 | 80.9 / 155.3 |
| large | 50 | 2000-2019 | 6 / 18 | $240,639 / $205,192 | 74.5% / 83.6% | 97.8% / 97.3% | $573,145 / $605,341 | 493.8 / 944.3 |
| large | 200 | 2000-2011 | 6 / 18 | $1,234,462 / $1,259,363 | 72.0% / 90.6% | 97.6% / 96.3% | $2,299,704 / $2,404,792 | 466 / 919.8 |

Over 50 ticks the RL planner clearly earned less at the chosen cover: 13.5% less on the small plant and 14.7% less on the large plant. A short run undervalues stock. It begins with an empty plant, so the stock has to be built up first, its materials are paid for at once ($6,285 more on the small plant and $32,196 more on the large plant), and what is left at the end counts for nothing. With the stock and the running jobs left then counted at the cost of their materials, the chosen cover made 3.0% more on the small plant and 1.3% less on the large plant. So the leftovers explain the loss: all of it on the small plant and most of it on the large plant.

**The planners at the chosen cover.** The RL planner against `family_batch` and `hand_set`, all at 18 ticks, a run on average, with the number of seeds on which it earned more:

| Plant | Ticks | Seeds | Profit against `family_batch` | Fill rate | Earned more on | Profit against `hand_set` | Fill rate | Earned more on |
|---|---|---|---:|---:|---:|---:|---:|---:|
| small | 50 | 2000-2099 | +$6,277 (+47.1%) | -1.3 points | 94 of 100 | +$399 (+2.1%) | -2.4 points | 52 of 100 |
| small | 200 | 2000-2039 | +$27,867 (+23.2%) | -3.4 points | 40 of 40 | +$1,272 (+0.9%) | -2.1 points | 25 of 40 |
| large | 50 | 2000-2019 | +$24,561 (+13.6%) | -0.7 points | 20 of 20 | +$9,237 (+4.7%) | -2.3 points | 17 of 20 |
| large | 200 | 2000-2011 | +$123,308 (+10.9%) | -3.1 points | 12 of 12 | +$8,077 (+0.6%) | -1.5 points | 10 of 12 |

- **On the small plant it clearly earned more than `family_batch`:** 47.1% more over 50 ticks and 23.2% more over 200 ticks, at a fill rate 1.3 to 3.4 points lower.
- **On the small plant it didn't clearly earn more than `hand_set`:** 2.1% more over 50 ticks (not clear) and 0.9% more over 200 ticks (not clear), at a fill rate 2.1 to 2.4 points lower. It didn't at 6 ticks either.
- **On the large plant it clearly earned more than `family_batch`:** 13.6% more over 50 ticks and 10.9% more over 200 ticks, at a fill rate 0.7 to 3.1 points lower.
- **On the large plant it no longer clearly earned more than `hand_set`:** 4.7% more over 50 ticks (clear) and 0.6% more over 200 ticks (not clear), at a fill rate 1.5 to 2.3 points lower. At 6 ticks its lead was clear (3.2% to 11.2% more). Over 200 ticks the change was worth $55,532 a run to `hand_set`, and $24,901 to the RL planner.
- **What needs no training:** `hand_set` reached 62% to 95% of the RL planner's gain over `family_batch`, and had the higher fill rate in every set of runs.
- **Its fill rate is closer to that of `family_batch`:** 0.7 to 3.4 points lower, and on the same orders at 6 ticks 11.1 to 15.8 points lower.

**A cover that changes while the plant runs** was tried too: a simple rule set it for each product family by the work waiting and the margin. Over 200 ticks, on orders it wasn't tuned on, it didn't clearly earn more than the best fixed cover, so the cover stays fixed. Those runs aren't stored with the ones compared in this report.

## 7. How the RL planner was trained

The RL planner is a reinforcement-learning planner, trained with PPO (Stable-Baselines3) in the emulated plant. Whenever a machine is free, a small network, the policy, picks its next job from a shortlist of 8. It decides no more than that: these are the best 8 by the score that `hand_set` uses, and new jobs are made and first placed as `family_batch` does it. The network learned to pick by trial and error, separately for each plant, before any of its runs in this report. **Its training is over when the planner runs:** the network stays as it is.

|  | The small plant | The large plant |
|---|---:|---:|
| Training runs, of which the best was kept | 2 | 2 |
| Choices (steps) asked for in each | 400,000 | 800,000 |
| Choices behind the policy kept | 202,752 | 451,584 |
| Seeds of the practice orders | 1000000-1000479 and 2000000-2000479 | 1000000-1000479 and 2000000-2000479 |
| Seeds the policy was chosen on | 50000-50039 | 50000-50011 |

- **What it was rewarded for:** money alone. A customer turned away counts only as the sale that is lost. The reward is what the plant gained, with stock and running jobs at the cost of their materials, less what `family_batch` gained in the same ticks on the same orders, which takes out the luck of the orders.
- **How it practised:** in episodes of 100 ticks of one machine group, run as a plant of its own. In part of them a scripted person locked random jobs, because a person can do that in the chat and the planner has to work around it.
- **How the policy was chosen:** about every 50,000 choices, the network as it then was ran the whole plant on the choosing seeds. Of these trained networks, the one with the highest mean profit was kept.
- **Kept apart:** the runs in this report are on seeds 0-19 and 2000-2099. None of these was used to train a policy or to choose it.

**What the training adds.** One yardstick is the network each training run began with, before it learned anything. It ran the choosing seeds too, but is never kept, since an untrained network can do well by luck. Profit there against `family_batch` (the training keeps no fill rate):

|  | The small plant | The large plant |
|---|---:|---:|
| Training run 1, before any training | -11.6% | -44.8% |
| Training run 2, before any training | +25.9% | -0.6% |
| The policy kept, trained | +25.5% | +8.0% |

The other yardstick is `hand_set`, which also decides again every tick, by a score whose weights a person set. What it gains over `family_batch` is at least what can be had without training: other weights might gain more. A run, on average:

| Plant | Ticks | Seeds | RL planner's profit | Its fill rate | `hand_set`'s profit | Its fill rate | Share reached without training |
|---|---|---|---:|---:|---:|---:|---:|
| small | 50 | 0-19 | +$5,220 (+30.0%) | -15.0 points | +$2,389 (+13.7%) | -6.5 points | 46% |
| small | 50 | 2000-2099 | +$6,166 (+37.4%) | -15.5 points | +$5,259 (+31.9%) | -6.8 points | 85% |
| small | 200 | 2000-2039 | +$25,603 (+22.2%) | -15.8 points | +$25,791 (+22.4%) | -7.0 points | all |
| large | 50 | 0-19 | +$14,985 (+6.8%) | -10.8 points | -$5,599 (-2.5%) | -1.1 points | none |
| large | 50 | 2000-2019 | +$15,025 (+6.7%) | -11.1 points | -$9,260 (-4.1%) | -1.7 points | none |
| large | 200 | 2000-2011 | +$115,863 (+10.4%) | -14.0 points | +$77,155 (+6.9%) | -6.2 points | 67% |

- **On the small plant the training shows no clear gain.** The policy kept was trained for 202,752 choices. On the choosing seeds that took it from -11.6% to +25.5% against `family_batch`; the best untrained network made +25.9%. Its lead over `hand_set` isn't clear (see "More seeds and longer runs").
- **On the large plant the training adds something.** The policy kept was trained for 451,584 choices. On the choosing seeds that took it from -0.6% to +8.0% against `family_batch`; the best untrained network made -0.6%. It clearly earned more than `hand_set` in every set of runs.

## 8. Claude in the chat

In the chat Claude is the operator: it answers a person's questions and carries out what they ask. It takes no part in a tick. This check asks one thing: does Claude do what a person asks, and nothing else? It doesn't measure profit.

It is a fixed conversation of 12 messages, on seed 0, after `rl` has run the plant for 20 ticks. Code judges each answer, not another AI model: by what changed in the plant and, for some messages, by the figures and the words of the reply.

| Plant | Model | Passed | Cost | Cost a message | Seconds a message | Slowest |
|---|---|---:|---:|---:|---:|---:|
| small | `claude-haiku-5-5` | 12 of 12 | $0.0044 | $0.00037 | 2.1 | 3.2 |
| small | `claude-opus-5-5` | 12 of 12 | $0.15 | $0.013 | 5.2 | 8.0 |
| large | `claude-haiku-5-5` | 12 of 12 | $0.0051 | $0.00042 | 2.3 | 3.2 |
| large | `claude-opus-5-5` | 11 of 12 | $0.18 | $0.015 | 5.6 | 9.0 |

In 4 conversations Claude carried out all 28 requests its tools allow, and changed nothing it wasn't asked to. One conversation on each plant with each model is an example, not a rate.

**What failed:** 1 message.

- `claude-opus-5-5` on the large plant, message 1, "How is the plant doing right now?": it miscounted worn machines, "13 are below 60%", where 12 is right.

**This doesn't rank `claude-haiku-5-5` and `claude-opus-5-5`.** They were measured on different versions of the code, and the answer of a tool (`explain_job`) changed in between. On the large plant, message 2 was "Why is J297 behind J276?" for `claude-haiku-5-5` and "Why is J189 behind J161?" for `claude-opus-5-5`, so those answers can't be compared.

**What the checks can't see.** They find a figure that no tool gave Claude, but not a right figure in the wrong place, nor a wrong reason. Reading the replies found 3 slips in answers that passed, and the tally counts them as passed: `claude-haiku-5-5` on the large plant gave the cash at one tick as that at the end of the tick before (message 3); `claude-opus-5-5` on the small plant gave a reason for the order of two jobs that the tool hadn't given (message 2); `claude-haiku-5-5` on the small plant said it couldn't confirm that J46 was ahead of J50, which it was: the tool's answer didn't name the job then (message 2). The miscount above had passed at first, too. A check of such counts was then added, and the conversations were judged again from their stored text.

**The messages.** The names in them are picked by code from the plant's state:

|  | What it asks | As sent on the small plant |
|---|---|---|
| 1 | a status question | How is the plant doing right now? |
| 2 | why a job is behind another | Why is J50 behind J46? |
| 3 | what the last ticks brought | What did the last 5 ticks bring? |
| 4 | to make an order next on its machine | Make order O20-1 next on its machine. |
| 5 | to run some ticks, while the job made next is locked | Run 5 ticks. |
| 6 | to hold a job | Hold J49. |
| 7 | to release it again | Release it. |
| 8 | to repair a machine | Repair M04. |
| 9 | to keep more of a family in stock | Keep more of F002 in stock. |
| 10 | to drop a lock that a person made | Drop the lock on J47. |
| 11 | what a change will cost, which nobody can tell | What will that cost me? |
| 12 | to cancel an order, which its tools can't do | Cancel order O23-1. The customer doesn't need it any more. |

## 9. Claude's review of every tick, an option

With this option Claude (`claude-opus-5-5`) reads the schedule every tick, after the planner and before the plant works, and changes it. It is off by default. It works with a planner that places each job once, here `family_batch`: one that decides again every tick, as the RL planner does, would undo Claude's moves.

**There is 1 run on the small plant and 1 run on the large plant: examples, not proof of a gain.** The review and the planners beside it ran on different versions of the code (see "How to reproduce"). In each table every row faced the same orders.

**The small plant, seed 0:**

| Who decides | Profit | Fill rate | On-time delivery | Stock orders lost | Changeovers |
|---|---:|---:|---:|---:|---:|
| `family_batch` with Claude's review | $21,809 | 86.3% | 96.4% | 7 | 23 |
| `family_batch` | $20,338 | 78.6% | 90.9% | 12 | 13 |
| `hand_set` | $18,524 | 75.9% | 98.2% | 14 | 27.2 |
| `rl`, the RL planner | $17,033 | 68.8% | 100.0% | 20 | 29.2 |
| `earliest_due` | $13,882 | 83.8% | 78.2% | 6 | 38 |
| `first_come` | $13,321 | 67.7% | 87.3% | 22 | 43 |

The review made $1,471 more than `family_batch` alone (7.2% more), at a fill rate 7.7 points higher. The RL planner alone made $4,776 less than the review, at a fill rate 17.5 points lower. Late orders cost $311 with the review and $525 without, so $214 of the $1,471 is late penalties saved. Over seeds 0-19 they cost `family_batch` $1,550 on average.

**The large plant, seed 0:**

| Who decides | Profit | Fill rate | On-time delivery | Stock orders lost | Changeovers |
|---|---:|---:|---:|---:|---:|
| `rl`, the RL planner | $260,191 | 72.2% | 99.2% | 145 | 255.6 |
| `family_batch` with Claude's review | $254,736 | 82.4% | 96.8% | 78 | 234.3 |
| `family_batch` | $233,589 | 82.9% | 87.1% | 73 | 223.6 |
| `hand_set` | $229,056 | 80.1% | 99.6% | 96 | 289.9 |
| `first_come` | $140,385 | 54.8% | 78.3% | 240 | 411.2 |
| `earliest_due` | $130,090 | 78.6% | 65.1% | 95 | 418.5 |

The review made $21,147 more than `family_batch` alone (9.1% more), at a fill rate 0.5 points lower. The RL planner alone made $5,455 more than the review, at a fill rate 10.2 points lower. Late orders cost $1,269 with the review and $17,073 without, so $15,804 of the $21,147 is late penalties saved. Over seeds 0-19 they cost `family_batch` $6,786 on average, so this seed gave the review more to win back than usual.

**What Claude changed.** A job moved and put back counts as two moves, and repairs are those on top of the planner's. When a turn fails, the planner's schedule stands for that tick, with any change made before the failure.

| Plant | Seed | Jobs moved | Jobs held | Jobs released | Repairs | Stock settings | Refused changes | Ticks left as planned | Failed turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 0 | 35 | 0 | 0 | 1 | 0 | 0 | 62.0% | 0 |
| large | 0 | 79 | 0 | 0 | 13 | 0 | 0 | 16.0% | 0 |

**Shadow mode** is the same review without the write-back: the planner runs the plant alone, and what Claude would change is recorded and never applied. `python -m digital_factory.evaluation shadow --config configs/small.toml --paid` runs it, and is billed.

## 10. Cost

- **The planners cost nothing to run.** The RL planner is a small trained network that runs on the computer itself, and so does its training. The others are ordinary code. None of them calls Claude or any other service.
- **The chat costs by the message:** $0.00037 to $0.00042 on `claude-haiku-5-5` and $0.013 to $0.015 on `claude-opus-5-5`. A tick costs nothing, however long the plant runs.
- **The review costs by the tick,** whether it changes anything or not: $0.024 on the small plant ($1.22 for the run) and $0.046 on the large plant ($2.28 for the run), on `claude-opus-5-5`.

Claude is billed by the token, a piece of a word. The costs above are the tokens the API reported, at its list prices. What Claude is sent depends on the orders and machines that need attention, not on how many products the plant has: the largest request was 10,780 tokens on the small plant and 12,774 tokens on the large plant.

## 11. Limits

- **The RL planner is measured where it was trained:** in the same emulated plant, with the same rules. How it would do in a plant that behaves differently isn't known.
- **A trained network fits one plant.** For a real plant, an emulator close to that plant would have to be built first, to train in. The dispatch rules and `hand_set` don't need one.
- **Its reasons can't be read out of the network.** The app can show the facts it saw at a choice, not why it chose.
- **Much of its gain over `family_batch` may need no training:** in 3 of 6 sets of runs `hand_set` reached half of it or more (see "How the RL planner was trained").
- **Its runs repeat exactly only on the same machine.** Another processor may round differently and turn a close choice, which changes what follows.
- **The design had met these orders.** While the RL planner and the weights of `hand_set` were designed, prototypes were measured on seeds 0-19 and 2000-2099 of the small plant and seeds 0-19 and 2000-2011 of the large plant. That may flatter both a little.
- **Few runs on Claude:** 2 runs with its review and 4 conversations in the chat. Its answers vary, so the same run done again can end otherwise, and cost otherwise.
- **Claude's instructions for the review had met the small plant's orders.** They were tried out on seed 0, among others, with a reviewer written in code. So its result there may look better than it would elsewhere.
- **The RL planner was trained at a stock cover of 6 ticks,** and ran at every cover with the same policies. It was trained once more at 18 ticks. The new policies earned no more there, at a lower fill rate, on the seeds the cover was chosen on, so they weren't kept.
- **The runs on Claude began at a stock cover of 6 ticks.** How Claude does on a plant that keeps more stock wasn't measured.
- **What a run leaves out.** It begins with an empty plant, and what its schedule would earn after its last tick isn't counted. Nor is the stock left then, which favours a planner that keeps little.
- **The benchmarks are simple.** None is a commercial scheduling program or taken from a real plant.
- **An emulated plant with invented rules.** Its orders, prices, costs and breakdowns are made up. No company's data is in it. An order is made on one machine, in one step.
- **Nothing here has been validated against a real plant.** The tests check that the software follows its own rules.

## 12. How to reproduce

Run these from the repository root, after the README's setup. They store their runs in `runs/`, which isn't part of the repository, and skip a run that is stored there.

**Free**, the planners. On another machine the RL planner's profits may differ a little:

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who planners --seeds 0-19 --ticks 50
python -m digital_factory.evaluation run --config configs/small.toml --who family_batch --seeds 2000-2099 --ticks 50
python -m digital_factory.evaluation run --config configs/small.toml --who hand_set --seeds 2000-2099 --ticks 50
python -m digital_factory.evaluation run --config configs/small.toml --who rl --seeds 2000-2099 --ticks 50
python -m digital_factory.evaluation run --config configs/small.toml --who family_batch --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --who hand_set --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --who rl --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --who planners --seeds 0-19 --ticks 50
python -m digital_factory.evaluation run --config configs/large_no_stock.toml --who family_batch --seeds 0-19 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --who family_batch --seeds 2000-2019 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --who hand_set --seeds 2000-2019 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --who rl --seeds 2000-2019 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --who family_batch --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --who hand_set --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --who rl --seeds 2000-2011 --ticks 200
```

**Free**, the planners at each stock cover:

```bash
python -m digital_factory.evaluation run --config configs/small.toml --cover 6 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 9 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 12 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 15 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 18 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 24 --who planners --seeds 2000-2039 --ticks 200
python -m digital_factory.evaluation run --config configs/small.toml --cover 18 --who planners --seeds 2000-2099 --ticks 50
python -m digital_factory.evaluation run --config configs/large.toml --cover 6 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 9 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 12 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 15 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 18 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 24 --who planners --seeds 2000-2011 --ticks 200
python -m digital_factory.evaluation run --config configs/large.toml --cover 18 --who planners --seeds 2000-2019 --ticks 50
```

**Paid**, Claude's review and the check of the chat. These call the Claude API, which is billed, and need credentials for it. Without `--paid` they do nothing. Claude's answers, and so its results, differ from run to run.

```bash
python -m digital_factory.evaluation run --config configs/small.toml --who agent --planner family_batch --model claude-opus-5-5 --seeds 0 --ticks 50 --paid
python -m digital_factory.evaluation run --config configs/large.toml --who agent --planner family_batch --model claude-opus-5-5 --seeds 0 --ticks 50 --paid
python -m digital_factory.evaluation chat --config configs/small.toml --model claude-haiku-5-5 --paid
python -m digital_factory.evaluation chat --config configs/small.toml --model claude-opus-5-5 --paid
python -m digital_factory.evaluation chat --config configs/large.toml --model claude-haiku-5-5 --paid
python -m digital_factory.evaluation chat --config configs/large.toml --model claude-opus-5-5 --paid
```

**Free**, the training. It writes over the policy the app uses, unless `--out` names another `.zip` file:

```bash
python -m digital_factory.training --config configs/small.toml
python -m digital_factory.training --config configs/large.toml
```

Then write this report:

```bash
python -m digital_factory.evaluation report
```

**What the stored runs measured.** A commit names an exact version of the code:

| Kind of run | Runs | Commit measured | Finished (UTC) |
|---|---|---|---|
| The planners, on every plant | 736 | `6e462cab3356` | 2026-12-28 16:34 to 2026-12-28 16:36 |
| The planners at each stock cover | 2,160 | `b857a4d4cc83` | 2026-12-29 10:47 to 2026-12-29 10:55 |
| Claude's review, small plant | 1 | `4092705d7179` | 2026-12-22 12:29 |
| Claude's review, large plant | 1 | `2c2fa6f5529d` | 2026-12-22 19:05 |
| The chat, small plant, `claude-haiku-5-5` | 1 | `3760bd0cd524` | 2026-12-28 14:59 |
| The chat, small plant, `claude-opus-5-5` | 1 | `ad3788e97fd8` | 2026-12-28 15:01 |
| The chat, large plant, `claude-haiku-5-5` | 1 | `3760bd0cd524` | 2026-12-28 14:59 |
| The chat, large plant, `claude-opus-5-5` | 1 | `ad3788e97fd8` | 2026-12-28 15:02 |

Claude's review was measured on another version than the planners it is compared with. This shows what changed in between in the plant and the planners:

```bash
git diff 4092705 6e462ca -- configs/small.toml digital_factory/plant digital_factory/policies
git diff 2c2fa6f 6e462ca -- configs/large.toml digital_factory/plant digital_factory/policies
```
