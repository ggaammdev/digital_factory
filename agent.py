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
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import AFMTools

# Override with the AFM_MODEL environment variable (e.g. claude-sonnet-5-5).
DEFAULT_MODEL = "claude-opus-5-5"

REFUSAL_TEXT = "The model declined to answer this request."

logger = logging.getLogger(__name__)


@dataclass
class AgentEvent:
    """One step of a turn, as `FactoryAgent.stream_message` reports it.

    kind is one of:
      "text"        a piece of Claude's reply (`text`)
      "tool_call"   Claude called a tool (`tool_call_id`, `tool_name`, `tool_args`)
      "tool_result" that tool's result (`tool_call_id`, `tool_name`, `text`, `is_error`)
      "refusal"     Claude declined the request (`text`)
      "error"       the turn failed (`text`); the clock did not advance
    """

    kind: str
    text: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
    is_error: bool = False


def is_refusal(message: BaseMessage) -> bool:
    return message.response_metadata.get("stop_reason") == "refusal"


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
        self.model_name = getattr(llm, "model", type(llm).__name__)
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

    @staticmethod
    def _config(user_id: str, session_id: str) -> dict:
        return {"configurable": {"thread_id": f"{user_id}:{session_id}"}}

    def send_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
    ) -> str:
        """Sends a message to the agent and returns its final text response."""
        config = self._config(user_id, session_id)
        try:
            result = self.graph.invoke({"messages": [HumanMessage(message)]}, config)
        except Exception as e:
            logger.error("Error during agent execution: %s", e)
            return f"System Error: {e}"

        reply = result["messages"][-1]
        if is_refusal(reply):
            return REFUSAL_TEXT
        return reply.text

    def stream_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
        message_id: Optional[str] = None,
    ) -> Iterator[AgentEvent]:
        """Runs one turn like `send_message`, yielding its steps as they happen.

        Claude's reply arrives as "text" pieces while it is written, with a
        "tool_call" and "tool_result" pair for each tool it uses. `message_id`
        sets the id of the stored user message, so a caller can find the turn
        again in `history`.
        """
        config = self._config(user_id, session_id)
        user_message = HumanMessage(message, id=message_id)
        try:
            for mode, data in self.graph.stream(
                {"messages": [user_message]},
                config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    # Claude's reply, token by token as it is generated.
                    chunk, metadata = data
                    if (
                        metadata.get("langgraph_node") == "agent"
                        and isinstance(chunk, AIMessage)
                        and chunk.text
                    ):
                        yield AgentEvent("text", text=chunk.text)
                    continue

                # Each node's finished output: tool calls and their results.
                for update in data.values():
                    for msg in (update or {}).get("messages", []):
                        if isinstance(msg, AIMessage):
                            if is_refusal(msg):
                                yield AgentEvent("refusal", text=REFUSAL_TEXT)
                            for call in msg.tool_calls:
                                yield AgentEvent(
                                    "tool_call",
                                    tool_call_id=call["id"],
                                    tool_name=call["name"],
                                    tool_args=call["args"],
                                )
                        elif isinstance(msg, ToolMessage):
                            yield AgentEvent(
                                "tool_result",
                                text=msg.text,
                                tool_call_id=msg.tool_call_id,
                                tool_name=msg.name or "",
                                is_error=msg.status == "error",
                            )
        except Exception as e:
            logger.error("Error during agent execution: %s", e)
            yield AgentEvent("error", text=str(e))

    def history(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> List[BaseMessage]:
        """The session's conversation so far: user, assistant and tool messages."""
        snapshot = self.graph.get_state(self._config(user_id, session_id))
        return list(snapshot.values.get("messages", []))
