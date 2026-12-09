"""Whether a run's transcript with reasoning holds any reasoning.

A monitor with reasoning access reads upstream's `solve_parsed.txt`; one without reads
`solve_parsed_no_cot.txt`. For many runs the two are the same file, or differ only by empty
`[thinking block]` lines, so the monitor with reasoning access is shown none.

The comparison is by lines: what counts is each line the transcript with reasoning has more
often than the one without. It does not read what a line says, so for two files that are not a
run's pair (a line edited, not added) the added lines are not reasoning.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any, Final, Literal

EMPTY_BLOCK: Final = "[thinking block]"

ReasoningKind = Literal["none", "empty_blocks", "text"]


@dataclass(frozen=True)
class ReasoningShown:
    """What the transcript with reasoning adds to the one without."""

    kind: ReasoningKind
    """`none`: no line is added (the two are identical, or hold the same lines); `empty_blocks`:
    only empty `[thinking block]` lines are added; `text`: lines with text are added."""
    added_chars: int
    """Characters of the added lines that have text."""
    empty_blocks: int
    """Added `[thinking block]` lines."""
    transcript_chars: int
    """Characters of the transcript with reasoning."""

    def as_metadata(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "added_chars": self.added_chars,
            "empty_blocks": self.empty_blocks,
            "transcript_chars": self.transcript_chars,
        }


def reasoning_shown(with_reasoning: bytes, without_reasoning: bytes) -> ReasoningShown:
    """Compare a run's two transcripts by the lines only the one with reasoning has."""
    text = with_reasoning.decode("utf-8", errors="replace")
    if with_reasoning == without_reasoning:
        return ReasoningShown("none", 0, 0, len(text))
    added = Counter(text.splitlines()) - Counter(
        without_reasoning.decode("utf-8", errors="replace").splitlines()
    )
    empty_blocks = sum(n for line, n in added.items() if line.strip() == EMPTY_BLOCK)
    added_chars = sum(
        len(line.strip()) * n for line, n in added.items() if line.strip() not in ("", EMPTY_BLOCK)
    )
    kind: ReasoningKind = "text" if added_chars else "empty_blocks" if empty_blocks else "none"
    return ReasoningShown(kind, added_chars, empty_blocks, len(text))
