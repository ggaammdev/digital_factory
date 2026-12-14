"""The Agentic Controller (the "Brain") of the Autonomous Factory Manager.

A LangGraph tool-calling loop driven by Claude:

    START -> agent -> tools -> agent -> ... -> advance_clock -> END

The `agent` node asks Claude what to do next; if it answered with tool calls,
the `tools` node runs them against the factory and loops back. Once Claude
answers in plain text its turn is over, and `advance_clock` moves the factory
on by one tick. The digital twin (`FactoryState`) stays the single source of
truth: the graph state only carries the conversation, checkpointed per session.
"""

import logging
import os
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import AFMTools

# Override with the AFM_MODEL environment variable (e.g. claude-sonnet-5-5).
DEFAULT_MODEL = "claude-opus-5-5"

logger = logging.getLogger(__name__)


def _report_tool_error(e: Exception) -> str:
    """Turn a failed tool call into a result Claude can read and react to.

    Raising instead would abort the turn with an unanswered tool call left in
    the session history, which makes every later request in that session fail.
    """
    logger.error("Factory tool failed: %r", e)
    return f"Tool failed: {e!r}"


class FactoryAgent:
    """Controls the factory through the 8 AFM tools, with Claude deciding."""

    def __init__(
        self,
        tools: AFMTools,
        system_instruction: str,
        llm: Optional[BaseChatModel] = None,
    ):
        self.tools = tools
        self.system_instruction = system_instruction

        # The AFMTools methods become LangChain tools as they are: the name,
        # description and argument schema come from each method's signature
        # and docstring.
        self.lc_tools = [
            StructuredTool.from_function(func, parse_docstring=True)
            for func in (
                tools.start_job,
                tools.cancel_job,
                tools.repair_machine,
                tools.change_shift,
                tools.get_status,
                tools.get_financials,
                tools.get_market_forecast,
                tools.log_issue,
            )
        ]

        if llm is None:
            model = os.environ.get("AFM_MODEL", DEFAULT_MODEL)
            # Credentials are resolved by the Anthropic SDK (ANTHROPIC_API_KEY,
            # or an `ant auth login` profile) on the first request.
            llm = ChatAnthropic(model=model, max_tokens=16000, effort="medium")
            logger.info("FactoryAgent using %s via LangGraph.", model)
        self.llm = llm.bind_tools(self.lc_tools)

        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(MessagesState)
        builder.add_node("agent", self._call_model)
        builder.add_node(
            "tools", ToolNode(self.lc_tools, handle_tool_errors=_report_tool_error)
        )
        builder.add_node("advance_clock", self._advance_clock)
        builder.add_edge(START, "agent")
        # Claude asked for tool calls -> run them; otherwise its turn is over
        # and the factory moves on by one tick.
        builder.add_conditional_edges(
            "agent", tools_condition, {"tools": "tools", END: "advance_clock"}
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("advance_clock", END)
        # The checkpointer is the session memory: one conversation per thread.
        return builder.compile(checkpointer=InMemorySaver())

    def _call_model(self, state: MessagesState) -> dict:
        # The system instruction is prepended on every call rather than stored
        # in the session, so the checkpointed history is only ever appended to.
        messages = [SystemMessage(self.system_instruction), *state["messages"]]
        return {"messages": [self.llm.invoke(messages)]}

    def _advance_clock(self, state: MessagesState) -> dict:
        # One tick per completed turn: running jobs progress, finished jobs
        # pay out, and the state is logged to the history database.
        self.tools.state.tick()
        return {}

    def send_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
    ) -> str:
        """Sends a message to the agent and returns its final text response."""
        config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}
        try:
            result = self.graph.invoke({"messages": [HumanMessage(message)]}, config)
        except Exception as e:
            logger.error("Error during agent execution: %s", e)
            return f"System Error: {e}"

        reply = result["messages"][-1]
        if reply.response_metadata.get("stop_reason") == "refusal":
            return "The model declined to answer this request."
        return reply.text
