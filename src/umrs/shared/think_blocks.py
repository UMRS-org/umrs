"""Remove the ``<think>…</think>`` blocks of a model reply in linear time."""

from __future__ import annotations

import re

_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_BLOCK_AND_SPACE = re.compile(_BLOCK.pattern + r"\s*", _BLOCK.flags)
_CLOSE = re.compile(r"</think>\s*", re.IGNORECASE)


def drop_think_blocks(text: str, *, trailing_space: bool = False) -> str:
    """The text without its closed blocks, and without the white space after
    each block when ``trailing_space`` is set.

    No block ends after the last closing tag. Searching there would take
    quadratic time on many opening tags without a closing one.
    """
    end = max((m.end() for m in _CLOSE.finditer(text)), default=0)
    pattern = _BLOCK_AND_SPACE if trailing_space else _BLOCK
    return pattern.sub("", text[:end]) + text[end:]
