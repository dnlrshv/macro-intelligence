"""Escape arbitrary engine Markdown as literal MarkdownV2, then split safely.

Engine Markdown and untrusted evidence may contain unmatched fences, links or markup.
Keeping it literal preserves every citation and avoids interpreting injected formatting.
Chunks never divide a Unicode code point or a Markdown escape. Count UTF-16 units
conservatively, including escape characters, to stay within Telegram's 4096 limit.
"""

SPECIAL = frozenset("\\_*[]()~`>#+-=|{}.!")


def message_chunks(text: str, limit: int = 4096) -> list[str]:
    chunks: list[str] = []
    pending: list[str] = []
    size = 0
    for char in text:
        escaped = "\\" + char if char in SPECIAL else char
        units = len(escaped.encode("utf-16-le")) // 2
        if size + units > limit:
            chunks.append("".join(pending))
            pending, size = [], 0
        pending.append(escaped)
        size += units
    if pending:
        chunks.append("".join(pending))
    return chunks
