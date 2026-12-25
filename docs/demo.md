# Showing the app to a company

Do steps 1 to 3 before the meeting. The times and costs are those of earlier runs on Claude Opus 5.5, so expect yours to differ.

1. **Start the app** without Streamlit's Deploy button: `streamlit run app.py --client.toolbarMode viewer`.
2. **Check that Claude answers**: run the autopilot for two ticks, then click **New session** to start over.
3. **Run 20 ticks before you show anything**: set **Ticks to run** to 20 and click **Start autopilot**. A new plant has only one or two open orders and almost never a problem to show. On the small plant this takes about 1.5 minutes and costs about $0.50. You can't send a message until it ends or you press **Stop**, which waits for the current tick.
4. **Say what it is**: an emulated plant with invented rules, not connected to a real one.
5. **Show the sidebar**: the orders that need attention, the machines' health, and one machine's queue. Often nothing is late or at risk, because Claude has already dealt with it. Step 6 shows that.
6. **Open a tick in the chat where Claude changed something**: look for a step such as "Move job J53 to M01, position 0". Show what the planner did, Claude's tool calls, and its note. In the stored run on the small plant, Claude changed something in 6 of the first 20 ticks. If you find none, run ten more.
7. **Talk to Claude**: ask "What needs attention?" or "What did you do on autopilot?" (it knows its notes on the last five ticks). Then overrule it: pick a job from the end of a machine's queue and write, for example, "Move job J12 to the front of its queue". Each message is one tick and is billed.
8. **Close with the results and the next step.** The [evaluation report](evaluation.md) has one run on Claude for each plant: an example, not proof of a gain. The next step for a company is read-only: replaying its order history in shadow mode, on a plant config written for it.

Good to know:

- **To show scale**, start with `DIGITAL_FACTORY_CONFIG=configs/large.toml` in front of the command in step 1. There, 20 ticks take about 3 minutes and cost about $1. Claude has more to do on it: in the stored run it changed something in 15 of the first 20 ticks.
- **Cash falls at first**, because the planner fills the empty stock and materials are paid before anything is sold. It is usually back above its start by tick 20 on the large plant and by tick 30 on the small one.
- **Don't reload the page**: the session is lost.
- **For the same orders every time**, use the command line, such as `python -m digital_factory --seed 0 --autopilot 20`. The chat page has no seed setting. Claude's answers still vary.
