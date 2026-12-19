"""Regression coverage for normalized TOC extraction."""

from features.notes.service.markdown_handler import MarkdownConverter


BRIEF_MD = """---\ntitle: Test\n---\n
Brief Contents

I Part One

Chapter 1  **Alpha:** Body **1**

Chapter 2  **Beta:** Body **29**

II Part Two

Chapter 3  **Gamma 57**

Contents

This later Contents page must not enter the outline.
"""

SYNTHESIZED = [
    [4, "Brief Contents", 10],
    [4, "Contents", 11],
    [4, "Alpha", 29],
    [4, "Beta", 57],
    [4, "Gamma", 85],
    [4, "Glossary", 100],
]


def test_parse_brief_contents_excludes_front_matter_and_later_contents():
    parts, chapters = MarkdownConverter._parse_brief_contents(BRIEF_MD)

    assert parts == ["I Part One", "II Part Two"]
    assert [c["number"] for c in chapters] == [1, 2, 3]
    assert chapters[0]["title"] == "Alpha: Body"
    assert chapters[0]["printed_page"] == 1
    assert chapters[0]["part"] == "I Part One"
    assert chapters[2]["printed_page"] == 57
    assert chapters[2]["part"] == "II Part Two"


def test_toc_from_printed_contents_resolves_pdf_pages_and_levels():
    toc = MarkdownConverter._toc_from_printed_contents(BRIEF_MD, SYNTHESIZED)

    assert toc == [
        [1, "Brief Contents", 10],
        [1, "Contents", 11],
        [1, "I Part One", 28],
        [2, "Chapter 1: Alpha: Body", 29],
        [2, "Chapter 2: Beta: Body", 57],
        [1, "II Part Two", 84],
        [2, "Chapter 3: Gamma", 85],
        [1, "Glossary", 100],
    ]
