"""Stance vocabulary for dissent-protected retrieval (views carry free-text stances)."""

from __future__ import annotations

POSITIVE = frozenset(
    {"bullish", "bull", "positive", "overweight", "long", "buy", "up", "higher", "optimistic"}
)
NEGATIVE = frozenset(
    {"bearish", "bear", "negative", "underweight", "short", "sell", "down", "lower", "pessimistic"}
)
NEUTRAL = frozenset({"neutral", "flat", "hold", "sideways", "mixed", "unchanged"})


def stance_sign(stance: int | str) -> int | None:
    """-1, 0 or +1 for a stance (int sign, ``'+1'``/``'-1'``/``'0'`` or a known word)."""
    if isinstance(stance, bool):
        raise ValueError("stance must be an int sign or a string")
    if isinstance(stance, int):
        if stance not in (-1, 0, 1):
            raise ValueError(f"stance sign must be -1, 0 or 1, got {stance}")
        return stance
    word = stance.strip().lower()
    if word in ("+1", "1"):
        return 1
    if word == "-1":
        return -1
    if word == "0" or word in NEUTRAL:
        return 0
    if word in POSITIVE:
        return 1
    if word in NEGATIVE:
        return -1
    return None


def opposing_signs(stance: int | str) -> tuple[int, ...]:
    """Signs that oppose ``stance``: the reverse sign; for a neutral stance, both directions."""
    sign = stance_sign(stance)
    if sign is None:
        raise ValueError(f"unrecognised stance: {stance!r}")
    return (-1, 1) if sign == 0 else (-sign,)


def labels_for(signs: tuple[int, ...]) -> list[str]:
    """Lower-case stance words (and numeric spellings) that map to any of ``signs``."""
    out: list[str] = []
    for sign, words, nums in (
        (1, POSITIVE, ("+1", "1")),
        (-1, NEGATIVE, ("-1",)),
        (0, NEUTRAL, ("0",)),
    ):
        if sign in signs:
            out.extend(sorted(words))
            out.extend(nums)
    return out
