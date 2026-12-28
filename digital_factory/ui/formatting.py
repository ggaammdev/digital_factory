"""Text and numbers as the chat page writes them."""

import re


def md(text: str) -> str:
    """Plain text that a person or Claude wrote, for Streamlit's Markdown: line breaks stay, and
    `$`, `~` and `<` are escaped, which it would read as math, strikethrough and HTML. Code in
    backticks is left as it is: nothing is read as Markdown there."""
    escaped = re.sub(
        r"(`+).+?\1|[$~<]",
        lambda found: found[0] if found[1] else f"\\{found[0]}",
        text,
        flags=re.DOTALL,
    )
    return escaped.replace("\n", "  \n")


def md_literal(text: object) -> str:
    """Escape every Markdown character, for text that isn't meant as Markdown: tool arguments
    the model chose, the plant's answers, errors."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", str(text))


def money(value: float) -> str:
    """Compact currency for tiles: $950, $12.9K, $4.2M."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.1f}M"
    if value >= 10_000:
        return f"{sign}${value / 1_000:.1f}K"
    return f"{sign}${value:,.0f}"


def signed_money(value: float) -> str:
    return f"+{money(value)}" if value > 0 else money(value)


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}%"
