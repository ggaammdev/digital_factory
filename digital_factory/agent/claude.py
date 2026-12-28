"""Claude, through LangChain: the chat model class, the settings it is made with, and the API's
limits.

Every request of a conversation resends all of it, so two API features keep
long sessions affordable and working:

- Prompt caching: each request repeats the previous one and adds to the end,
  so the repeated part is read from Anthropic's cache at a fraction of the
  price. `agent/conversation.py` only ever appends to the history and never
  edits it, which keeps the cache valid (and keeps Claude's earlier thinking
  blocks valid too).
- Server-side compaction: once a request passes COMPACTION_TRIGGER_TOKENS,
  the API summarizes the earlier conversation into a compaction block at the
  start of Claude's reply, and from then on ignores everything before it.
"""

from typing import Any

from anthropic.types import RawMessageStreamEvent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk

from digital_factory.agent.usage import USAGE_AT_START

# Override with the DIGITAL_FACTORY_MODEL environment variable (e.g. claude-sonnet-5-5).
DEFAULT_MODEL = "claude-opus-5-5"

# Summarize the session once a request reaches this many input tokens. The
# API's default; it accepts 50,000 at the lowest.
COMPACTION_TRIGGER_TOKENS = 150_000
COMPACTION_BETA = "compact-2026-01-12"

CACHE = {"type": "ephemeral"}

# The longest reply, in output tokens, thinking included: the API cuts it off there.
MAX_OUTPUT_TOKENS = 16_000
# Seconds a request waits on a silent connection. The Anthropic SDK's default,
# which LangChain switches off unless it is given one.
REQUEST_TIMEOUT = 600.0

# Why the API cut a reply off, by the reply's stop reason. Its last tool call may be cut
# short too, and LangChain completes such a call's JSON, so that it looks whole.
CUT_OFF = {
    "max_tokens": f"it reached the limit of {MAX_OUTPUT_TOKENS:,} output tokens",
    "model_context_window_exceeded": "the conversation fills the model's context window",
}


# How the Anthropic SDK's error starts when it finds no credentials for a request, which it then
# doesn't send. It is a plain TypeError, so only its words tell it from another one.
_UNRESOLVED = "Could not resolve authentication method"
MISSING_CREDENTIALS = (
    "No credentials for Claude were found. Set the ANTHROPIC_API_KEY environment variable, or log "
    "in with `ant auth login`, then start the app again. Everything but Claude works without them: "
    "the plant and its planner go on."
)


class ClaudeChatModel(ChatAnthropic):
    """ChatAnthropic that keeps a streamed compaction block whole, and the API's usage report.

    langchain-anthropic 1.9 builds a streamed compaction block from its
    `compaction_delta` event alone and ignores the block's start event. That
    is enough for the threshold compaction this agent uses: in live checks
    on Claude Opus 5.5 and Haiku 5.5 its start event carried only the block's
    type. But the API also sends compaction blocks whole on the start event,
    summary and `signature` included, with no delta (on-demand compaction
    does, on both models), and LangChain then loses the block entirely. This
    keeps whatever the start event carries, so the agent stays correct if
    threshold blocks ever arrive that way too.

    A streamed reply's own usage report would otherwise be lost: LangChain
    keeps only its summary of it. This keeps the report of the stream's start
    and of its end on the reply (see `agent/usage.py`), for pricing.
    """

    def _make_message_chunk_from_anthropic_event(
        self,
        event: RawMessageStreamEvent,
        *,
        stream_usage: bool,
        coerce_content_to_string: bool,
        block_start_event: RawMessageStreamEvent | None,
    ) -> tuple[AIMessageChunk | None, RawMessageStreamEvent | None]:
        if (
            event.type == "content_block_start"
            and getattr(event.content_block, "type", None) == "compaction"
        ):
            block = event.content_block.model_dump(exclude_none=True)
            block["index"] = event.index
            return AIMessageChunk(content=[block]), event

        chunk, block_start_event = super()._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=stream_usage,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )
        if (
            chunk is not None
            and event.type == "content_block_delta"
            and event.delta.type == "compaction_delta"
            and getattr(getattr(block_start_event, "content_block", None), "content", None)
        ):
            # The start event already carried the summary: don't add it twice.
            for block in chunk.content:
                block.pop("content", None)
        if chunk is not None:
            _keep_usage_report(event, chunk)
        return chunk, block_start_event


def _keep_usage_report(event: RawMessageStreamEvent, chunk: AIMessageChunk) -> None:
    """Keep the usage the API reports at a stream's start and end, under different keys.

    LangChain adds up numbers stored under the same key when it joins a
    stream's pieces, so one key for both would count the input twice.
    """
    if event.type == "message_start":
        chunk.response_metadata[USAGE_AT_START] = event.message.usage.model_dump(exclude_none=True)
    elif event.type == "message_delta":
        chunk.response_metadata["usage"] = event.usage.model_dump(exclude_none=True)


def make_claude(model: str, **overrides: Any) -> ClaudeChatModel:
    """Claude with prompt caching and server-side compaction turned on."""
    settings = dict(
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=REQUEST_TIMEOUT,
        effort="medium",
        betas=[COMPACTION_BETA],
        context_management={
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": COMPACTION_TRIGGER_TOKENS},
                }
            ]
        },
        # Automatic caching: the API puts a cache breakpoint on the last block
        # of each request, so the next request reads everything before it.
        model_kwargs={"cache_control": CACHE},
    )
    settings.update(overrides)
    return ClaudeChatModel(**settings)


def failure_text(error: Exception) -> str:
    """What a person is told of a turn that failed with `error`: its own words, or what to do when
    there are no credentials, which the SDK says in terms of its own arguments."""
    # LangChain raises the SDK's error again in words of its own, with the first as its cause.
    missing = isinstance(error, TypeError) and _UNRESOLVED in f"{error} {error.__cause__}"
    return MISSING_CREDENTIALS if missing else str(error)


def is_stand_in(llm: object) -> bool:
    """Whether `llm` is a chat model that isn't Claude's, such as the tests' scripted one.

    False for Claude's model class, and for anything that isn't a chat model
    itself: what is wrapped around a model (`bind`, `with_fallbacks`) hides
    which one it calls.
    """
    return isinstance(llm, BaseChatModel) and not isinstance(llm, ChatAnthropic)
