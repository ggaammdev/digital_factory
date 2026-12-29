# Showing the app to a company

You run a plant live, ask why one job is behind another, and overrule the planner. The plant and its planner are free. Each message to Claude is billed, at one to two cents, and the demo sends about six.

## Before the meeting

1. **Start the app** without Streamlit's Deploy button: `streamlit run app.py --client.toolbarMode viewer`.
2. **Check that Claude answers**: click **What needs attention?**. If the credentials are missing, the chat says so. Then click **New session**, at the foot of the sidebar.
3. **Fill the plant**: leave **Ticks to run** at 20 and click **Start**. It takes 10 seconds. A new plant has little to show.

## In the meeting

4. **Say what it is.**
   - *Say*: "This is an emulated plant. Its orders, prices and breakdowns are invented, and no real plant is connected. A reinforcement-learning planner, trained in this emulated plant, plans every hour of it. Claude answers my questions and does what I ask."
5. **Let the plant run**: click **Start** again, and while it runs ask "What did the last ten ticks bring?".
   - *See*: two ticks a second. The run's entry in the chat says what it brought and what the planner does next. The plant waits while Claude answers, a few seconds, and then goes on by itself.
   - *Say*: "The planner needs no Claude for this. It was trained beforehand, and nothing learns while the plant runs."
6. **Ask why a job is behind another.** When the run is over, scroll the sidebar down to **A machine's queue**. Choose a machine with at least two waiting jobs whose running job has a **Finish** equal to the plant's **Tick**. If there is none, click **Step** until there is, usually at most twice. Such a machine has to choose its next job now; on others, and now and then in a long queue, Claude may answer that there was no choice. Then ask about its last job and the one at place 0: "Why is J80 behind J81?"
   - *See*: how much of its preference the network gave each job, and the facts that differ: due tick, changeover, work, and whether it is for an order or for stock. A job for stock counts as due when its product runs out.
   - *Say*: "These are the facts the network saw. Its reasons can't be read out of a network."
7. **Lock that last job**: write "Make job J80 next on its machine".
   - *See*: the job is at place 0, marked as locked, and listed under **Locked and held jobs**. The jobs behind it finish later. If an order is then at risk of being late, **Orders that need attention** says so.
   - *Say*: "I overruled the planner, and it scheduled the rest around my job. Ask what that costs, and Claude says it can't tell, because everything else is rescheduled."
8. **Drop the lock**: click **Drop** beside the job.
   - *See*: the job usually goes back behind another one at once.
   - *Say*: "The planner decides about it again. The clock hasn't moved: only **Step** and **Start** move it."
9. **Lock it again and let the plant work**: send the message of step 7 once more, then click **Step** until the job is made, mostly two or three times. Wait for the tick to change before you click again.
   - *See*: the locked job runs next. The planner goes on scheduling the other jobs, and often moves one to another machine. When the job is made, its lock is gone from the list.
   - *Say*: "A lock holds until the job is made. The planner never undoes it."
10. **Close with the results and the next step.** Show the table in the [README](../README.md#results), or the [evaluation report](evaluation.md).
    - *Say*: "On average it earned more than a fixed rule on both plants, 23.2% on the small one and 10.9% on the large one over 200 ticks, about eight days. But it delivered less from stock, 3.4 and 3.1 points of fill rate. If you sell from stock, you may not want that trade."
    - *Say*: "The next step is read-only: we replay your order history, on a plant config written for your plant."

## Questions to expect

- **Why is the fill rate so low?** At first because the plant starts with nothing in stock: on the large plant the page shows about 63% after 20 ticks and 79% after 40. Over 200 ticks it is 88.7% on the small plant and 90.6% on the large one. That is still 3.4 and 3.1 points below `family_batch`, the dispatch rule in the results. The RL planner was trained for money alone, and a customer turned away costs it only that one sale.
- **How much stock does it keep?** Enough for 18 ticks of expected demand. This stock cover stands at the foot of the sidebar, and you can change it: tell Claude "Keep more of F002 in stock".
- **Why 18 ticks?** Six covers from 6 to 24 were tried. Of those within 1% of the highest profit, 18 had the highest fill rate. Against the 6 the plants had before, the RL planner earned 5.1% more on the small one and 2.0% more on the large one over 200 ticks, at a fill rate 22.0 and 18.6 points higher. A short run doesn't show that: over 50 ticks it earned 13.5% and 14.7% less, because the stock is paid for first, and what is left at the end counts for nothing.
- **Is the training worth it?** Not clearly, at this stock cover. Against `hand_set`, a score with weights set by hand, the RL planner earned 0.9% and 0.6% more over 200 ticks, too little to be a clear lead, at a fill rate 2.1 and 1.5 points lower. At a cover of 6 ticks its lead was clear on the large plant. Both clearly earned more than the dispatch rule.
- **Would it work in our plant?** Nobody knows yet. It would have to be trained in an emulator close to your plant, and that has to be built first. The dispatch rules and `hand_set` don't need one.
- **Does it learn from what I do?** No. It plans around your locks, but its network stays as it is.
- **How sure is Claude?** In a check of the chat, 47 of 48 messages passed, in 4 conversations, at a stock cover of 6 ticks. That is an example, not a rate.

## Good to know

- **To show scale**, start with `DIGITAL_FACTORY_CONFIG=configs/large_cover18.toml` in front of the command in step 1. There, 20 ticks take 10 seconds too, and many more jobs wait on 20 machines. For steps 6 to 9 the small plant is easier to follow: its sidebar and its queues are shorter.
- **Cash falls at first**, because materials are paid before anything is sold. It is usually back above its start by tick 25 on the large plant and by tick 40 on the small one, so after step 3 the small plant is mostly still below it.
- **On the small plant often nothing is late or at risk**, so don't promise a rescue. On the large one something usually is.
- **Don't reload the page**: the session is lost.
- **For the same orders every time**, use the command line, such as `python -m digital_factory --seed 1 --autopilot 20`. The chat page has no seed setting. Claude's answers still vary.
- **Don't compare planners live on one seed.** A single run can go either way: over 50 ticks of the small plant the RL planner earned less than `family_batch` on 6 of 100 seeds, and less than `hand_set` on 48. Show the report's averages.
