"""Pure text-shape helpers shared by chunking and retrieval."""

import re

_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_HTML_HEADING_RE = re.compile(
    r"^\s*<h[1-6]\b[^>]*>.+</h[1-6]>\s*$", re.IGNORECASE
)


def is_heading_only(content: str) -> bool:
    """True when a chunk contains headings and no prose.

    Image-derived pages often produce standalone heading chunks such as
    ``### **A.3.3 Concurrency**``. They are valid document structure but not
    readable context: grounding on them gives the model nothing to reason
    with and leaves the client with a citation that displays only a heading.
    """
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return True
    return all(
        _MARKDOWN_HEADING_RE.match(line) or _HTML_HEADING_RE.match(line)
        for line in lines
    )
