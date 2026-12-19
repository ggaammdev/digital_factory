# Agent Factory Manager (AFM) v2.0

The **Agent Factory Manager** is a dynamic simulation where an AI agent acts as the operator of a digital twin of a manufacturing plant. This AI agent continuously monitors key business metrics like inventory, funds, and machine status to make informed, autonomous, and strategic decisions that optimize production efficiency. It adapts to changing market conditions and operational challenges, demonstrating how AI agents demonstrate agency in a simulated industrial environment.

## Features

- **Agentic Controller**: Powered by Claude (Opus 5.5 by default) through LangChain, running as a LangGraph tool-calling loop.
- **State Engine**: A Python-based digital twin simulation of a factory, with a production line of limited capacity, sales limited by each hour's demand, unsold stock, and running costs every tick.
- **Dynamic Forecasting**: Market demand and prices follow a daily cycle, with noise; the agent sees an 8-tick forecast.
- **Persistent Memory**: Factory state and job history are logged to a local SQLite database (`factory.db`). Conversations are not stored there.
- **Session Memory**: Each session's conversation is checkpointed by LangGraph, so the agent remembers earlier turns (in memory, for the life of the process).
- **Autopilot**: Claude can run the factory on its own, one turn per tick, for a set number of ticks. It stops early if you stop it, if a turn fails or is refused, or once the factory can do nothing more (no job running and too little cash to start one or repair the machine).
- **Long Sessions**: Every request resends the whole conversation, so the agent uses prompt caching (the repeated part is read from Anthropic's cache at a fraction of the price) and server-side compaction (once a request reaches 150,000 input tokens, Claude summarizes the earlier conversation and continues from the summary). Token and cache figures for each request are logged.

## How the agent works

```
START -> agent -> tools -> agent -> ... -> advance_clock -> END
```

The `agent` node sends the conversation to Claude together with the 8 factory tools. If Claude answers with tool calls, the `tools` node runs them against the state engine and hands the results back; when Claude answers with plain text, the turn ends and that text is the reply.

Before the turn ends, the `advance_clock` node moves the simulation on by one tick (about one hour). So every message you send is one tick of factory time: a job started now finishes five messages later, and its units then sell as demand allows.

On autopilot, each tick is a turn started by a standing message such as "Autopilot (3 of 10): manage the factory for this tick." The system instruction tells Claude what such a turn asks for: check the status and the forecast, act (or wait), and leave a one-sentence note of what it did and why. The autopilot's turns go into the same conversation as yours, so you can ask about them afterwards.

A stop never cuts a turn short. It takes effect once the current tick is over, because a turn stopped between a tool call and its result would leave the conversation in a state the API rejects.

## The factory's rules

| | |
|---|---|
| Starting cash | $5,000 |
| Materials | $50 per unit, paid when a job starts |
| Production | A job's units are finished 5 ticks after it starts. The line holds at most 30 units in production at once. |
| Sales | Each tick, buyers take up to that tick's demand (about 1 to 7 units) from stock at that tick's price (about $125 to $175). Demand and price rise and fall together over a 24-tick day. Demand the stock can't meet is lost. |
| Running costs | $300 per tick for wages, power and rent, busy or idle; cash can go below zero |
| Storage | $2 per unsold unit per tick |
| Machine | Each unit started wears it by 1 health point (1.6 on the night shift). A repair costs $200 and restores it to 100%. |

These numbers make the sensible strategy a modest one. In simulations with fixed rules (20 runs of 72 ticks each), producing to match the forecast demand earned about $4,400 over three days, roughly an 11% margin on sales. Producing as much as possible lost money to unsold stock, and an idle factory loses $7,200 a day.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd digital_factory
    ```

2.  **Create a virtual environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your Claude credentials**:
    Sign in with the Anthropic CLI (`ant auth login`), or export an API key from the [Claude Console](https://platform.claude.com/):
    ```bash
    export ANTHROPIC_API_KEY="your_api_key_here"
    ```

5.  **(Optional) Choose a different Claude model**:
    ```bash
    export AFM_MODEL="claude-sonnet-5-5"
    ```

## Usage

### Chat UI

```bash
streamlit run app.py
```

This opens a chat page in your browser. Claude's replies stream in as they are written, and each tool call it makes (starting a job, checking the forecast, repairing the machine) appears as a step you can expand to see its input and result. The sidebar shows the factory after every turn: tick, shift, cash, unsold stock, what the last tick sold and cost, machine health, the jobs in production, and a chart of cash over time.

To let Claude run the factory on its own, set **Ticks to run** under **Autopilot** in the sidebar (up to 50) and click **Start autopilot**. The ticks run one after another and show up in the chat as they happen; **Stop** ends the run once the current tick is over. Every tick is a billed Claude turn, much like a message you send.

Each browser tab gets its own factory and conversation; **New session** in the sidebar starts over.

### Command line

```bash
python3 main.py
```

Interact with the agent in the terminal. Type `autopilot 10` at the prompt to let it run the factory on its own for 10 ticks, or start with the autopilot:

```bash
python3 main.py --autopilot 10
```

Ctrl+C stops the autopilot after the current tick (press it again to stop at once). In either interface you can also ask the agent to:
- "Start a job for 10 units"
- "Check factory status"
- "Get market forecast"
- "Analyze financials"

## Components

- `app.py`: The chat UI (Streamlit).
- `main.py`: The command-line interface.
- `agent.py`: The AI agent: a LangGraph graph that drives Claude and the factory tools.
- `state_engine.py`: The core logic of the factory simulation.
- `tools.py`: The interface between the agent and the state engine.
- `system_instruction.txt`: The agent's system prompt: its role and the rules of the factory.
- `test_simulation.py`: Tests for the state engine and tools.
- `test_agent.py`: Offline tests for the agent loop.
- `test_app.py`: Tests for the chat UI, run headless.
- `test_main.py`: Tests for the command line's autopilot.

## Tests

None of the tests need an API key or network access: Claude is replaced by a scripted stand-in.

```bash
python3 -m unittest test_simulation test_agent test_app test_main
```
