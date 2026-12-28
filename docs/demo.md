# Showing the app to a company

Do steps 1 to 3 before the meeting. A planner runs the plant, which is free. Only your messages to Claude are billed.

1. **Start the app** without Streamlit's Deploy button: `streamlit run app.py --client.toolbarMode viewer`.
2. **Check that Claude answers**: ask "What needs attention?", then click **New session** to start over.
3. **Run 20 ticks before you show anything**: set **Ticks to run** to 20 and click **Start**. It takes 10 seconds. A new plant has only a few open orders and almost never a problem to show.
4. **Say what it is**: an emulated plant with invented rules, not connected to a real one.
5. **Show the sidebar and let the plant run**: the orders that need attention, the machines' health, and one machine's queue. Often nothing is late or at risk. Then click **Start** again and let them watch the planner work, tick by tick. The run's entry in the chat says what it brings and what the planner does next.
6. **Talk to Claude while it runs**: ask "What needs attention?" or "What did the last ten ticks bring?". The plant waits while Claude answers, and then goes on. Open one of the steps in its reply to show what it looked up.
7. **Overrule the planner**: click **Pause**, pick a job from the end of a machine's queue and write, for example, "Make job J12 next on its machine". The sidebar now lists it as locked. Click **Step** a few times: the planner works around it until it is made. Lock another job the same way and click **Drop**: the planner decides about it again. If no job waits, run ten more ticks first.
8. **Close with the results and the next step.** The [evaluation report](evaluation.md) has one run on Claude for each plant: an example, not proof of a gain. The next step for a company is read-only: replaying its order history in shadow mode, on a plant config written for it.

Good to know:

- **To show scale**, start with `DIGITAL_FACTORY_CONFIG=configs/large.toml` in front of the command in step 1. There, 20 ticks take about 10 seconds too, and many more jobs wait on the machines.
- **Cash falls at first**, because the planner fills the empty stock and materials are paid before anything is sold. It is usually back above its start by tick 20 on the large plant and by tick 30 on the small one.
- **Don't reload the page**: the session is lost.
- **For the same orders every time**, use the command line, such as `python -m digital_factory --seed 0 --autopilot 20`. The chat page has no seed setting. Claude's answers still vary.
