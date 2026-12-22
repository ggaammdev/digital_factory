"""The tokens each request to Claude used, as the API reports them.

The budget guard prices these (`evaluation/budget.py`), so every figure comes
from the API's own usage report, which LangChain keeps in a reply's
`response_metadata["usage"]`:

- `input_tokens`: input read neither from nor into the cache,
- `cache_creation_input_tokens`: input written to the cache (`cache_creation`
  splits it by cache lifetime: 5 minutes or 1 hour),
- `cache_read_input_tokens`: input read from the cache,
- `output_tokens`: Claude's output, thinking included.

The three input counts don't overlap; the prompt length is their sum.

A streamed reply reports usage twice: when it starts (`message_start`) and,
as cumulative totals, when it ends (`message_delta`). `ClaudeChatModel` keeps
the first under `USAGE_AT_START` and the second under `"usage"`, because
LangChain adds up numbers stored under the same key when it joins a stream's
pieces. The end's totals replace the start's, as in the Anthropic SDK, so
nothing is counted twice and the counts are the final ones.

Server-side compaction is an extra sampling step inside a request. It is
reported in `usage["iterations"]` and left out of the top-level counts, so
each compaction step becomes a `RequestUsage` of its own, priced on its own.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage

# Where `ClaudeChatModel` keeps the usage a streamed reply reports as it starts.
USAGE_AT_START = "usage_at_start"


@dataclass(frozen=True)
class RequestUsage:
    """The tokens of one billed sampling step: a request, or a compaction inside one."""

    input: int  # uncached input
    cache_write: int  # input written to the cache, both lifetimes
    cache_read: int  # input read from the cache
    output: int
    cache_write_1h: int = 0  # the part of cache_write kept for 1 hour rather than 5 minutes
    compaction: bool = False  # the step that summarized the earlier conversation

    @property
    def prompt(self) -> int:
        """The prompt length: all input tokens, cached or not."""
        return self.input + self.cache_write + self.cache_read


def raw_usage(reply: BaseMessage) -> dict[str, Any]:
    """The API's usage report for a reply: the final counts, streamed or not."""
    metadata = reply.response_metadata
    return {**(metadata.get(USAGE_AT_START) or {}), **(metadata.get("usage") or {})}


def request_usage(reply: BaseMessage) -> list[RequestUsage]:
    """The billed steps of the request that produced `reply`: compactions first, then the reply.

    A reply without the API's report (a model other than Claude's) falls back
    to LangChain's `usage_metadata`; with neither, it used nothing.
    """
    raw = raw_usage(reply)
    if raw:
        compactions = [
            _from_raw(step, compaction=True)
            for step in raw.get("iterations") or ()
            if step.get("type") == "compaction"
        ]
        return [*compactions, _from_raw(raw)]
    metadata = getattr(reply, "usage_metadata", None)
    return [_from_langchain(metadata)] if metadata else []


def is_reported(reply: BaseMessage) -> bool:
    """Whether `request_usage` gives all the tokens the API counted for `reply`.

    False when no report came with it, and when a streamed reply has only the
    report of its start: its output isn't in that one.
    """
    metadata = reply.response_metadata
    final = bool(metadata.get("usage")) or USAGE_AT_START not in metadata
    return final and any(step.prompt for step in request_usage(reply))


def _from_raw(usage: Mapping[str, Any], compaction: bool = False) -> RequestUsage:
    by_lifetime = usage.get("cache_creation") or {}
    write_5m = by_lifetime.get("ephemeral_5m_input_tokens") or 0
    write_1h = by_lifetime.get("ephemeral_1h_input_tokens") or 0
    return RequestUsage(
        input=usage.get("input_tokens") or 0,
        # Never less than its parts, so no written token goes unpriced.
        cache_write=max(usage.get("cache_creation_input_tokens") or 0, write_5m + write_1h),
        cache_read=usage.get("cache_read_input_tokens") or 0,
        output=usage.get("output_tokens") or 0,
        cache_write_1h=write_1h,
        compaction=compaction,
    )


def _from_langchain(metadata: Mapping[str, Any]) -> RequestUsage:
    # LangChain's input_tokens includes the cached input: take it back out.
    details = metadata.get("input_token_details") or {}
    write_1h = details.get("ephemeral_1h_input_tokens") or 0
    write = (
        (details.get("cache_creation") or 0)
        + (details.get("ephemeral_5m_input_tokens") or 0)
        + write_1h
    )
    read = details.get("cache_read") or 0
    return RequestUsage(
        input=max(0, (metadata.get("input_tokens") or 0) - write - read),
        cache_write=write,
        cache_read=read,
        output=metadata.get("output_tokens") or 0,
        cache_write_1h=write_1h,
    )


def totals(usage: Iterable[RequestUsage]) -> dict[str, int]:
    """Tokens by type over many steps, with the number of requests and compactions."""
    steps = list(usage)
    return {
        "requests": sum(not step.compaction for step in steps),
        "compactions": sum(step.compaction for step in steps),
        "input": sum(step.input for step in steps),
        "cache_write": sum(step.cache_write for step in steps),
        "cache_write_1h": sum(step.cache_write_1h for step in steps),
        "cache_read": sum(step.cache_read for step in steps),
        "output": sum(step.output for step in steps),
        "largest_prompt": max((step.prompt for step in steps), default=0),
    }
