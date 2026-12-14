# Agent Factory Manager (AFM) v2.0

The **Agent Factory Manager** is a dynamic simulation where an AI agent acts as the operator of a digital twin of a manufacturing plant. This AI agent continuously monitors key business metrics like inventory, funds, and machine status to make informed, autonomous, and strategic decisions that optimize production efficiency. It adapts to changing market conditions and operational challenges, demonstrating how AI agents demonstrate agency in a simulated industrial environment.

## Features

- **Agentic Controller**: Powered by Claude (Opus 5.5 by default) through LangChain, running as a LangGraph tool-calling loop.
- **State Engine**: A Python-based digital twin simulation of a factory.
- **Dynamic Forecasting**: Market demand and prices fluctuate based on a sine-wave model.
- **Persistent Memory**: Factory state and job history are logged to a local SQLite database (`factory.db`). Conversations are not stored there.
- **Session Memory**: Each session's conversation is checkpointed by LangGraph, so the agent remembers earlier turns (in memory, for the life of the process).
- **Long Sessions**: Every request resends the whole conversation, so the agent uses prompt caching (the repeated part is read from Anthropic's cache at a fraction of the price) and server-side compaction (once a request reaches 150,000 input tokens, Claude summarizes the earlier conversation and continues from the summary). Token and cache figures for each request are logged.

## How the agent works

```
START -> agent -> tools -> agent -> ... -> advance_clock -> END
```

The `agent` node sends the conversation to Claude together with the 8 factory tools. If Claude answers with tool calls, the `tools` node runs them against the state engine and hands the results back; when Claude answers with plain text, the turn ends and that text is the reply.

Before the turn ends, the `advance_clock` node moves the simulation on by one tick (about one hour). So every message you send is one tick of factory time: a job started now completes, and is sold, five messages later.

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

This opens a chat page in your browser. Claude's replies stream in as they are written, and each tool call it makes (starting a job, checking the forecast, repairing the machine) appears as a step you can expand to see its input and result. The sidebar shows the factory after every message: tick, shift, cash, inventory, machine health, running jobs, and a chart of cash over time.

Each browser tab gets its own factory and conversation; **New session** in the sidebar starts over.

### Command line

```bash
python3 main.py
```

Interact with the agent in the terminal. In either interface you can ask it to:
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

## Tests

None of the tests need an API key or network access: Claude is replaced by a scripted stand-in.

```bash
python3 -m unittest test_simulation test_agent test_app
```
