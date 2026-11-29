"""Keep table and chart text in page regions separate from running prose."""

from __future__ import annotations

import math
import re
import signal
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from time import monotonic
from typing import Any

from pdfplumber.utils import cluster_objects

# The fields are possessive so a failed match cannot repartition a digit run
# into multiple adjacent labels. Compact labels such as 3M1Y still work.
_AXIS_LINE = re.compile(
    r"(?:[+-]?[0-9]++(?:[.,/:–-][0-9]++)*+(?:%|[DMY])?+[ \t]*+)++",
    re.IGNORECASE,
)
_NUMBER_CELL = re.compile(r"[+−-]?[0-9]+(?:[.,/:–-][0-9]+)*(?:%|[DMY])?", re.IGNORECASE)
_BBox = tuple[float, float, float, float]
_MIN_GUTTER = 8


class LayoutTimeout(Exception):
    """The optional page layout pass exceeded its wall-clock allowance."""


@contextmanager
def page_layout_budget(seconds: float):
    """Bound the layout pass while preserving the collector's existing process deadline."""
    if threading.current_thread() is not threading.main_thread() or seconds <= 0:
        yield
        return

    layout_active = False
    deferred_alarm = False

    def expire(_signum, _frame):
        nonlocal deferred_alarm, layout_active
        if layout_active:
            layout_active = False
            raise LayoutTimeout
        deferred_alarm = True

    blocked = {signal.SIGALRM}
    # CPython can run the prior handler after changing the mask and before
    # returning. Save the mask before making any changes.
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    installed = False
    layout_armed = False
    prior_pending = False
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
        previous_handler = signal.getsignal(signal.SIGALRM)
        if previous_handler is None:
            previous_handler = signal.SIG_DFL
        previous_delay, previous_interval = signal.getitimer(signal.ITIMER_REAL)
        if not (0 < previous_delay <= seconds):
            # Latch a caller alarm delivered during disarm. Raising there
            # could lose the old timer values before we can save them.
            signal.signal(signal.SIGALRM, expire)
            installed = True
            start = monotonic()
            previous_delay, previous_interval = signal.setitimer(signal.ITIMER_REAL, 0)
            prior_pending = signal.SIGALRM in signal.sigpending()
            # Check for Python callbacks queued through an unmasked worker as
            # well as alarms still pending in the kernel.
            signal.pthread_sigmask(signal.SIG_BLOCK, set())
            remaining = previous_delay - (monotonic() - start)
            caller_deadline_first = previous_delay > 0 and remaining <= seconds
            if not (prior_pending or deferred_alarm or caller_deadline_first):
                try:
                    layout_armed = True
                    layout_active = True
                    signal.setitimer(signal.ITIMER_REAL, seconds)
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                    yield
                finally:
                    # An unmasked worker can still trip the Python callback
                    # during cleanup. Report it after the state is restored.
                    layout_active = False
    finally:
        try:
            if installed:
                if layout_armed:
                    signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    # Disarming does not remove a kernel-pending layout alarm.
                    signal.signal(signal.SIGALRM, signal.SIG_IGN)
                    signal.signal(signal.SIGALRM, previous_handler)
                prior_due = False
                if previous_delay:
                    remaining = previous_delay - (monotonic() - start)
                    prior_due = remaining <= 0
                    delay = previous_interval if prior_due else remaining
                    if delay:
                        signal.setitimer(signal.ITIMER_REAL, delay, previous_interval)
                if not layout_armed:
                    # Restore the timer before a latched or pending caller
                    # alarm can raise through its own handler.
                    signal.signal(signal.SIGALRM, previous_handler)
                    prior_due = deferred_alarm or (prior_due and not prior_pending)
                if prior_due:
                    # Keep the replay pending on this thread until its mask is
                    # restored so the caller deadline can preempt layout.
                    signal.pthread_kill(threading.get_ident(), signal.SIGALRM)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        if layout_armed and deferred_alarm:
            raise LayoutTimeout
    if not layout_armed:
        yield


def _inside(obj: dict[str, Any], bbox: _BBox) -> bool:
    x = (obj["x0"] + obj["x1"]) / 2
    y = (obj["top"] + obj["bottom"]) / 2
    return bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]


@dataclass(frozen=True)
class _TextRegion:
    bounds: _BBox
    label_ids: frozenset[int] = frozenset()

    def contains(self, word: dict[str, Any]) -> bool:
        return id(word) in self.label_ids or _inside(word, self.bounds)


def _chart_regions(page, words: list[dict[str, Any]]) -> list[_TextRegion]:
    regions = []
    for rect in page.rects:
        if not (
            72 <= rect["width"] <= page.width * 0.9 and 28 <= rect["height"] <= page.height * 0.7
        ):
            continue
        box = (rect["x0"], rect["top"], rect["x1"], rect["bottom"])
        lines = cluster_objects([word for word in words if _inside(word, box)], "top", 3)
        texts = [" ".join(w["text"] for w in line) for line in lines]
        if sum(bool(_AXIS_LINE.fullmatch(text.strip())) for text in texts) >= 2:
            regions.append(_TextRegion(box))
    # Process bars from top to bottom so only nearby bars with the same
    # horizontal origin can extend a group.
    bars = [r for r in page.rects if 2 <= r["width"] <= page.width * 0.5 and 2 <= r["height"] <= 12]
    groups = []
    for bar in sorted(bars, key=lambda r: (r["top"], r["x0"])):
        group = next(
            (
                g
                for g in groups
                if abs(g[0]["x0"] - bar["x0"]) <= 3
                and bar["top"] <= max(r["bottom"] for r in g) + 80
            ),
            None,
        )
        if group is None:
            groups.append([bar])
        else:
            group.append(bar)
    for group in groups:
        if len(group) < 3:
            continue
        labels = []
        for bar in group:
            row = sorted(
                (
                    w
                    for w in words
                    if abs((w["top"] + w["bottom"]) / 2 - (bar["top"] + bar["bottom"]) / 2) <= 8
                    and bar["x0"] - 150 <= w["x0"]
                    and w["x1"] <= bar["x0"]
                ),
                key=lambda w: w["x0"],
            )
            # Take the group nearest the bars, separated from prose by a gutter.
            for i in range(len(row) - 1, 0, -1):
                if row[i]["x0"] - row[i - 1]["x1"] >= _MIN_GUTTER:
                    row = row[i:]
                    break
            if row:
                labels.append(row)
        for label in labels:
            aligned = [
                row
                for row in labels
                if (
                    abs(row[0]["x0"] - label[0]["x0"]) <= 8
                    or abs(row[-1]["x1"] - label[-1]["x1"]) <= 8
                )
            ]
            if len(aligned) >= 3:
                # Keep label membership per row. A rectangle reaching the
                # longest label could also contain prose beside shorter labels.
                regions.append(
                    _TextRegion(
                        (
                            min(r["x0"] for r in group) - 1,
                            min(r["top"] for r in group) - 10,
                            max(r["x1"] for r in group) + 1,
                            max(r["bottom"] for r in group) + 10,
                        ),
                        frozenset(id(w) for row in aligned for w in row),
                    )
                )
                break
    # Compact outlined or filled callouts with multiple text lines.
    for rect in page.rects:
        if not (
            40 <= rect["width"] <= page.width * 0.3 and 20 <= rect["height"] <= page.height * 0.2
        ):
            continue
        box = (rect["x0"], rect["top"], rect["x1"], rect["bottom"])
        contained = [w for w in words if _inside(w, box)]
        if len(cluster_objects(contained, "top", 3)) >= 2:
            regions.append(_TextRegion(box))
    return regions


def _labelled_table_boxes(page, words: list[dict[str, Any]]) -> list[_BBox]:
    """Keep aligned names with the numeric rows of an unruled table."""
    rows = []
    for row in cluster_objects(words, "top", 3):
        numeric = [w for w in row if _NUMBER_CELL.fullmatch(w["text"])]
        labels = [
            w for w in row if w["x0"] >= page.width * 0.5 and not _NUMBER_CELL.fullmatch(w["text"])
        ]
        if len(numeric) >= 2 and labels:
            first = min(labels, key=lambda w: w["x0"])
            if sum(w["x0"] > first["x0"] for w in numeric) >= 2:
                rows.append(
                    (first["x0"], min(w["top"] for w in row), max(w["bottom"] for w in row))
                )
    boxes = []
    for x, top, _bottom in rows:
        peers = [r for r in rows if abs(r[0] - x) <= 5 and abs(r[1] - top) <= 80]
        if len(peers) >= 3:
            boxes.append(
                (
                    min(r[0] for r in peers) - 1,
                    min(r[1] for r in peers) - 2,
                    page.bbox[2],
                    max(r[2] for r in peers) + 2,
                )
            )
    return boxes


def _sidebar_boxes(page, words: list[dict[str, Any]]) -> list[_BBox]:
    """Find unruled numeric panels using repeated gutters on overlapping lines."""
    rows = cluster_objects(words, "top", 3)
    boxes = []
    for right in (True, False):
        gaps = []
        for group in rows:
            row = sorted(group, key=lambda word: word["x0"])
            for i, (left_word, right_word) in enumerate(pairwise(row), start=1):
                if right_word["x0"] - left_word["x1"] < 24:
                    continue
                panel = row[i:] if right else row[:i]
                prose = row[:i] if right else row[i:]
                if not any(len(w["text"]) >= 3 and w["text"].isalpha() for w in prose):
                    continue
                if len(panel) > 7 or not any(_NUMBER_CELL.fullmatch(w["text"]) for w in panel):
                    continue
                gaps.append(
                    (
                        left_word["x1"],
                        right_word["x0"],
                        row[0]["top"],
                        max(w["bottom"] for w in row),
                    )
                )

        # Repeated wide gaps must share an x position on nearby baselines. The
        # common gutter separates the panel even where a line has only one side.
        for left, right_edge, top, bottom in gaps:
            peers = [
                gap
                for gap in gaps
                if abs(gap[2] - top) <= 36
                and abs(gap[2] - top) > 3
                and max(left, gap[0]) + 12 <= min(right_edge, gap[1])
            ]
            if not peers:
                continue
            flank = max(peers, key=lambda gap: min(right_edge, gap[1]) - max(left, gap[0]))
            gutter = (max(left, flank[0]) + min(right_edge, flank[1])) / 2
            top = min(top, flank[2]) - 10
            bottom = max(bottom, flank[3]) + 18
            boxes.append(
                (gutter, top, page.bbox[2], bottom)
                if right
                else (page.bbox[0], top, gutter, bottom)
            )
    # Unite adjacent areas when their measured gutters vary between rows.
    merged: list[_BBox] = []
    for box in sorted(boxes, key=lambda bounds: bounds[1]):
        if merged:
            x0, top, x1, bottom = merged[-1]
            same_edge = (x0 == box[0] or x1 == box[2]) and x0 < box[2] and box[0] < x1
            if same_edge and box[1] <= bottom and abs((x1 - x0) - (box[2] - box[0])) <= 30:
                merged[-1] = (max(x0, box[0]), top, min(x1, box[2]), max(bottom, box[3]))
                continue
        merged.append(box)
    # A proposed gutter through a word is not a reliable region boundary.
    return [
        box
        for box in merged
        if not any(
            w["top"] < box[3]
            and w["bottom"] > box[1]
            and (w["x0"] < box[0] < w["x1"] or w["x0"] < box[2] < w["x1"])
            for w in words
        )
    ]


# Maximum word/candidate inspections across all subdivisions of one page.
_COLUMN_WORK_LIMIT = 250_000


def _column_text(words: list[dict[str, Any]]) -> str:
    """Find gutters with a deterministic work cap and iterative subdivisions."""
    pending = [words]
    output = []
    work = 0
    while pending:
        part = pending.pop()
        if not part:
            continue
        rows = [sorted(row, key=lambda w: w["x0"]) for row in cluster_objects(part, "top", 3)]
        # Gutters need evidence from a continuous block of text. A large
        # vertical gap separates a heading from the rows below it.
        vertical_bounds = [
            (min(w["top"] for w in row), max(w["bottom"] for w in row)) for row in rows
        ]
        section_starts = {
            i
            for i, ((top, bottom), (next_top, next_bottom)) in enumerate(
                pairwise(vertical_bounds), start=1
            )
            if next_top - bottom > max(24, bottom - top, next_bottom - next_top)
        }
        span = max(w["x1"] for w in part) - min(w["x0"] for w in part)
        step = max(4, math.ceil(span / 256))
        candidates = set()
        for row in rows:
            for left, right in pairwise(row):
                if right["x0"] - left["x1"] >= _MIN_GUTTER:
                    candidates.update(
                        range(int(left["x1"] // step + 1) * step, int(right["x0"]), step)
                    )
        # Staggered baselines may have no two words on the same row.
        candidates.update(int(w["x1"] // step + 1) * step for w in part)
        best = None
        for x in sorted(candidates):
            work += len(part)
            if work > _COLUMN_WORK_LIMIT:
                break
            start = 0
            for i, row in enumerate([*rows, []]):
                crossing = any(w["x0"] < x < w["x1"] for w in row) or any(
                    left["x1"] <= x <= right["x0"] and right["x0"] - left["x1"] < _MIN_GUTTER
                    for left, right in pairwise(row)
                )
                if row and not crossing and i not in section_starts:
                    continue
                section_start = start
                section = rows[section_start:i]
                start = i + 1 if crossing else i
                left = [w for r in section for w in r if w["x1"] <= x]
                right = [w for r in section for w in r if w["x0"] >= x]
                if not left or not right:
                    continue
                overlap = sum(
                    any(w["x1"] <= x for w in r) and any(w["x0"] >= x for w in r) for r in section
                )
                # Count distinct baselines on each side in the shared vertical
                # interval. A single justified line also has words on both sides.
                if overlap < 2:
                    lo = max(min(w["top"] for w in left), min(w["top"] for w in right))
                    hi = min(max(w["bottom"] for w in left), max(w["bottom"] for w in right))
                    overlap = min(
                        sum(any(lo <= w["top"] <= hi and w["x1"] <= x for w in r) for r in section),
                        sum(any(lo <= w["top"] <= hi and w["x0"] >= x for w in r) for r in section),
                    )
                gap = min(w["x0"] for w in right) - max(w["x1"] for w in left)
                if overlap < 2 or gap < _MIN_GUTTER or (overlap < 3 and gap < 24):
                    continue
                if x - min(w["x0"] for w in left) < 70 or max(w["x1"] for w in right) - x < 70:
                    continue
                score = (overlap, len(section), gap, -x)
                if best is None or score > best[0]:
                    best = (score, section_start, i, x)
        if best is None or work > _COLUMN_WORK_LIMIT:
            output.append(_rows_text(part))
            continue
        _, start, end, x = best
        section = [w for row in rows[start:end] for w in row]
        parts = (
            [w for row in rows[:start] for w in row],
            [w for w in section if w["x1"] <= x],
            [w for w in section if w["x0"] >= x],
            [w for row in rows[end:] for w in row],
        )
        pending.extend(reversed([p for p in parts if p]))
    return "\n\n".join(output)


def column_page_text(page) -> str:
    """Text-only fallback for pages with bounded text but many vector edges."""
    words = page.extract_words()
    return _column_text(words) if words else page.extract_text() or ""


def _rows_text(words: list[dict[str, Any]]) -> str:
    return "\n".join(
        " ".join(word["text"] for word in sorted(row, key=lambda w: w["x0"]))
        for row in cluster_objects(words, "top", 3)
    )


def page_text(page) -> str:
    """Emit prose, then separate table and graphical regions in page order."""
    words = page.extract_words()
    if not words:
        return page.extract_text() or ""
    remaining = words
    panels = []

    def take_panels(regions: Iterable[_TextRegion]) -> None:
        nonlocal remaining
        for region in regions:
            panel, outside = [], []
            for word in remaining:
                (panel if region.contains(word) else outside).append(word)
            remaining = outside
            if panel:
                panels.append((region.bounds, _rows_text(panel)))

    take_panels(
        _TextRegion(table.bbox)
        for table in page.find_tables()
        if len(table.rows) >= 2 and len(table.columns) >= 2
    )
    take_panels(_chart_regions(page, remaining))
    take_panels(_TextRegion(box) for box in _labelled_table_boxes(page, remaining))
    take_panels(_TextRegion(box) for box in _sidebar_boxes(page, remaining))
    return "\n\n".join(
        text
        for text in [
            _column_text(remaining),
            *(panel for _, panel in sorted(panels, key=lambda p: p[0][1:])),
        ]
        if text
    )
