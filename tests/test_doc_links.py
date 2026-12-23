"""Every relative link and #anchor in the reader-facing documents resolves.

The documents are README.md, CONTRIBUTING.md, SECURITY.md, CORRECTIONS.md, DECISIONS.md,
STATUS.md, docs/*.md, outbound/*.md, and every folder README. docs/BUILD_BRIEF.md is left
out: the brief is immutable (CLAUDE.md, rule 10), so a dead link in it could not be fixed.

Each document is rendered with cmark-gfm, the Markdown renderer GitHub uses, with raw HTML
kept, and its links are read from the HTML. So every form GitHub turns into a link is seen:
inline (with or without a title or angle brackets), by reference through its definition,
as an image, or as an HTML <a href>. Nothing in a code block, a code span, or an HTML
comment counts. A definition that no link uses renders nothing, so each one is also probed
by a reference placed ahead of the text.

Links with http(s): or mailto:, absolute paths, and paths that climb two or more levels
above the repository root (GitHub pages such as ../../issues from README.md) are skipped. A
path that climbs exactly one level reaches no GitHub page and fails. Any other target must
exist with every part spelled in its exact case, as GitHub paths are case-sensitive. An
#anchor into a Markdown file must be one of the file's GitHub heading anchors or an explicit
anchor (an element's id, or an <a name>). Everything runs offline: no network, no
subprocess.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import cmarkgfm
import pytest
from cmarkgfm.cmark import Options

REPO = Path(__file__).resolve().parents[1]

TOP_LEVEL = (
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CORRECTIONS.md",
    "DECISIONS.md",
    "STATUS.md",
)
FOLDERS = (
    "artifacts",
    "demo",
    "designs",
    "docs",
    "examples",
    "outbound",
    "prereg",
    "src",
    "tests",
    "tools",
)
"""The tracked top-level folders: a README.md anywhere under one is a folder README. Hidden
and git-ignored top-level folders (.venv, runs/, private/, models/) are not listed, so they
are never searched."""
IMMUTABLE = frozenset({"docs/BUILD_BRIEF.md"})

SKIPPED_RE = re.compile(r"(?:https?|mailto):", re.IGNORECASE)
SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
DEFINITION_RE = re.compile(r"\[(?!\^)([^\[\]<\n]+)\]:")
"""A link definition's label, matched loosely: a probe for a label that no definition has
renders as plain text, so matching too much costs nothing and hides nothing."""
NOT_IN_SLUG_RE = re.compile(r"[^\w\- ]")
HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})


@dataclass(frozen=True)
class Page:
    """What a Markdown document links to, and the anchors it offers, as GitHub renders it."""

    links: tuple[str, ...]
    anchors: frozenset[str]


class _Rendered(HTMLParser):
    """The link targets, heading texts, and explicit anchors of a rendered document."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.headings: list[str] = []
        self.ids: set[str] = set()
        self._heading: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = {name: value for name, value in attrs if value is not None}
        if tag == "a" and "href" in found:
            self.links.append(found["href"])
        if tag == "img" and "src" in found:
            self.links.append(found["src"])
        if "id" in found:
            self.ids.add(found["id"])
        if tag == "a" and "name" in found:
            self.ids.add(found["name"])
        if tag in HEADINGS:
            self._heading = []

    def handle_endtag(self, tag: str) -> None:
        if tag in HEADINGS and self._heading is not None:
            self.headings.append("".join(self._heading))
            self._heading = None

    def handle_data(self, data: str) -> None:
        if self._heading is not None:
            self._heading.append(data)


def github_slug(text: str) -> str:
    """GitHub's anchor for a heading whose rendered text is ``text``, before any -N suffix.

    The text is lowercased, every character that is not a letter, digit, underscore, hyphen,
    or space is dropped (letters and digits of any script stay), and each space becomes a
    hyphen. Nothing is trimmed.
    """
    return NOT_IN_SLUG_RE.sub("", text.lower()).replace(" ", "-")


def heading_anchors(texts: Iterable[str]) -> list[str]:
    """The anchors GitHub gives headings with these rendered texts, in document order: the
    second heading with a slug gets -1, the third -2, and so on."""
    seen: dict[str, int] = {}
    anchors: list[str] = []
    for text in texts:
        slug = github_slug(text)
        count = seen.get(slug, 0)
        anchors.append(f"{slug}-{count}" if count else slug)
        seen[slug] = count + 1
    return anchors


def parse_page(text: str) -> Page:
    """Render a Markdown document as GitHub does and read its links and anchors.

    Rendering strips backticks, emphasis, and link syntax from heading text (keeping the
    link text) and drops HTML comments, as GitHub does before it makes a heading's anchor.
    One probe paragraph per definition label goes ahead of the text, so an unused
    definition's target is rendered as a link and checked too.
    """
    probes = "".join(f"[{label}]\n\n" for label in dict.fromkeys(DEFINITION_RE.findall(text)))
    rendered = cmarkgfm.github_flavored_markdown_to_html(
        probes + text, options=Options.CMARK_OPT_UNSAFE
    )
    page = _Rendered()
    page.feed(rendered)
    page.close()
    return Page(tuple(page.links), frozenset(page.ids) | frozenset(heading_anchors(page.headings)))


def page_reader(root: Path) -> Callable[[str], Page]:
    """Parses a Markdown file under ``root``, given its relative path, once per file."""

    @cache
    def page(rel: str) -> Page:
        return parse_page((root / rel).read_text(encoding="utf-8"))

    return page


def path_part(target: str) -> str:
    """A link target as written, up to any ?query or #anchor."""
    return target.partition("#")[0].partition("?")[0]


def resolve(doc: str, target: str) -> tuple[str, str] | None:
    """The path under the repository root and the decoded anchor that ``target``, a link in
    ``doc``, names; None for a link outside the repository's files: http(s) or mailto, an
    absolute path, or a path that climbs two or more levels above the root (a GitHub page
    such as ../../issues from README.md)."""
    if SKIPPED_RE.match(target) or target.startswith("/"):
        return None
    path = unquote(path_part(target))
    rel = posixpath.normpath(posixpath.join(posixpath.dirname(doc), path)) if path else doc
    if rel.split("/").count("..") >= 2:
        return None
    return rel, unquote(target.partition("#")[2])


def exists_as_spelled(root: Path, rel: str) -> bool:
    """Whether ``rel`` exists under ``root`` with every part in exactly this case.

    GitHub paths are case-sensitive; some file systems are not, so each part is looked up in
    its folder's listing rather than with ``Path.exists``.
    """
    folder = root
    for part in rel.split("/"):
        if part in ("", "."):
            continue
        try:
            names = os.listdir(folder)
        except OSError:  # a file, not a folder
            return False
        if part not in names:
            return False
        folder = folder / part
    return True


def is_markdown_file(root: Path, rel: str) -> bool:
    return Path(rel).suffix.lower() in MARKDOWN_SUFFIXES and (root / rel).is_file()


def link_problem(root: Path, doc: str, target: str, page: Callable[[str], Page]) -> str | None:
    """Why ``target``, a link in ``doc``, does not resolve under ``root``; None if it resolves
    or is skipped. ``page`` parses a Markdown file, given its path under ``root``."""
    if SCHEME_RE.match(target) and not SKIPPED_RE.match(target):
        return f"{target}: not a relative path, an http(s) URL, or mailto"
    resolved = resolve(doc, target)
    if resolved is None:
        return None
    rel, anchor = resolved
    if rel.split("/")[0] == "..":
        return f"{target}: leaves the repository by one level, which is no GitHub page"
    if not exists_as_spelled(root, rel):
        return f"{target}: no file or folder {rel}"
    if path_part(target).endswith("/") and not (root / rel).is_dir():
        return f"{target}: {rel} is not a folder"
    if anchor and is_markdown_file(root, rel) and anchor not in page(rel).anchors:
        return f"{target}: {rel} has no heading or anchor #{anchor}"
    return None


def broken_links(root: Path, doc: str) -> list[str]:
    """Why each relative link or #anchor in ``doc``, a Markdown file under ``root``, does not
    resolve; empty when every one does."""
    page = page_reader(root)
    problems = (link_problem(root, doc, target, page) for target in page(doc).links)
    return list(dict.fromkeys(problem for problem in problems if problem))


def documents(root: Path) -> list[str]:
    """The reader-facing Markdown documents under ``root``, as sorted relative paths."""
    found = {name for name in TOP_LEVEL if (root / name).is_file()}
    for folder in ("docs", "outbound"):
        found.update(path.relative_to(root).as_posix() for path in (root / folder).glob("*.md"))
    for folder in FOLDERS:
        found.update(
            path.relative_to(root).as_posix()
            for path in (root / folder).rglob("README.md")
            if "__pycache__" not in path.parts
        )
    return sorted(found - IMMUTABLE)


DOCUMENTS = documents(REPO)


@pytest.mark.parametrize("doc", DOCUMENTS)
def test_every_relative_link_and_anchor_resolves(doc: str) -> None:
    problems = broken_links(REPO, doc)
    assert not problems, f"{doc} has dead links:\n" + "\n".join(problems)


def test_the_reader_facing_documents_are_all_checked() -> None:
    expected = {
        *TOP_LEVEL,
        "docs/README.md",
        "docs/MITIGATIONS.md",
        "docs/BENCH_GUIDE.md",
        "docs/CLAIMS.md",
        "docs/REPORT.md",
        "outbound/README.md",
        "outbound/one-pager.md",
        "artifacts/README.md",
        "prereg/README.md",
        "tools/README.md",
    }
    assert expected <= set(DOCUMENTS), sorted(expected - set(DOCUMENTS))
    nested = "tests/fixtures/claude_transcripts/README.md"
    assert nested in DOCUMENTS or not (REPO / nested).is_file()
    assert "docs/BUILD_BRIEF.md" not in DOCUMENTS


def test_each_link_in_the_documents_fails_once_broken() -> None:
    """Misspell a real link's path, or its anchor into a Markdown file, and the helpers the
    document test uses report it: no link in the documents passes unexamined."""
    page = page_reader(REPO)
    paths = anchors = 0
    for doc in DOCUMENTS:
        for target in page(doc).links:
            resolved = resolve(doc, target)
            if resolved is None or link_problem(REPO, doc, target, page):
                continue  # skipped, or already reported by the document test
            rel, anchor = resolved
            end = len(path_part(target))
            if end:
                misspelled = target[:end] + "-dead" + target[end:]
                assert link_problem(REPO, doc, misspelled, page), f"{doc}: {misspelled}"
                paths += 1
            if anchor and is_markdown_file(REPO, rel):
                assert link_problem(REPO, doc, f"{target}-dead", page), f"{doc}: {target}-dead"
                anchors += 1
    assert paths and anchors, "the documents should hold relative links and anchors to check"


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Install", "install"),
        ("What it is, and is not", "what-it-is-and-is-not"),
        ("2026-11-11: `--max-turns` in Claude Code", "2026-11-11---max-turns-in-claude-code"),
        ("D-007 2026-10-23: goal_turn starts at 0", "d-007-2026-10-23-goal_turn-starts-at-0"),
        ("Use *both* [rules](x.md) <!-- note -->and **the guard**", "use-both-rules-and-the-guard"),
        ("Q&amp;A: `a_b` &lt;c&gt;", "qa-a_b-c"),
        ("\u00dcber die Stra\u00dfe", "\u00fcber-die-stra\u00dfe"),
    ],
)
def test_heading_anchor_matches_github(heading: str, anchor: str) -> None:
    assert parse_page(f"## {heading}\n").anchors == {anchor}


def test_repeated_headings_explicit_anchors_and_code() -> None:
    page = parse_page(
        "# Install\n\n## Install\n\n### Install\n\n"
        '<a id="by-id"></a> <a name="by-name"></a>\n\n'
        "```text\n## Fenced\n[fenced](fenced.md)\n```\n\n"
        "    ## Indented\n\n"
        "A `[span](span.md)` and <!-- [comment](comment.md) -->.\n"
    )
    assert page.anchors == {"install", "install-1", "install-2", "by-id", "by-name"}
    assert page.links == ()


FIXTURE_GUIDE = """\
# Guide

## Install

## Install

## Use `make demo` <!-- note -->**now**

<a id="by-id"></a> <a name="by-name"></a>
"""

FIXTURE_README = """\
# Top

An [inline link](docs/GUIDE.md "with a title"), an [angle one](<docs/GUIDE.md#install-1>),
a [reference][guide], a [folder](docs/), an ![image](tools/run.py), and an
<a href="tools/run.py#L3">HTML link</a>. Anchors: [markup](docs/GUIDE.md#use-make-demo-now),
[an id](docs/GUIDE.md#by-id), [a name](docs/GUIDE.md#by-name), and [this page](#top).

Skipped: [web](https://example.com/missing.md), [mail](mailto:someone@example.com),
[absolute](/missing.md), [issues](../../issues), and code: `[span](missing.md)`.

```text
[fenced](missing.md)
```

[guide]: docs/GUIDE.md#install
[unused]: tools/run.py
"""


def write_fixture(root: Path, readme: str) -> None:
    """A small repository: README.md (given), docs/GUIDE.md, and tools/run.py."""
    (root / "docs").mkdir()
    (root / "tools").mkdir()
    (root / "docs" / "GUIDE.md").write_text(FIXTURE_GUIDE, encoding="utf-8")
    (root / "tools" / "run.py").write_text("print('run')\n", encoding="utf-8")
    (root / "README.md").write_text(readme, encoding="utf-8")


def test_every_link_form_is_read_and_code_is_not() -> None:
    assert set(parse_page(FIXTURE_README).links) == {
        "docs/GUIDE.md",
        "docs/GUIDE.md#install-1",
        "docs/GUIDE.md#install",
        "docs/",
        "tools/run.py",
        "tools/run.py#L3",
        "docs/GUIDE.md#use-make-demo-now",
        "docs/GUIDE.md#by-id",
        "docs/GUIDE.md#by-name",
        "#top",
        "https://example.com/missing.md",
        "mailto:someone@example.com",
        "/missing.md",
        "../../issues",
    }


def test_the_sound_fixture_passes(tmp_path: Path) -> None:
    write_fixture(tmp_path, FIXTURE_README)
    assert broken_links(tmp_path, "README.md") == []
    assert broken_links(tmp_path, "docs/GUIDE.md") == []


@pytest.mark.parametrize(
    ("good", "bad", "problem"),
    [
        pytest.param(
            '(docs/GUIDE.md "with a title")',
            '(docs/GIUDE.md "with a title")',
            "docs/GIUDE.md: no file or folder docs/GIUDE.md",
            id="dead-file",
        ),
        pytest.param(
            "(<docs/GUIDE.md#install-1>)",
            "(<docs/GUIDE.md#install-2>)",
            "docs/GUIDE.md#install-2: docs/GUIDE.md has no heading or anchor #install-2",
            id="dead-anchor",
        ),
        pytest.param(
            "(#top)",
            "(#tpo)",
            "#tpo: README.md has no heading or anchor #tpo",
            id="dead-anchor-on-the-same-page",
        ),
        pytest.param(
            "[guide]: docs/GUIDE.md#install",
            "[guide]: docs/GUIDE.md#instal",
            "docs/GUIDE.md#instal: docs/GUIDE.md has no heading or anchor #instal",
            id="dead-reference",
        ),
        pytest.param(
            "[unused]: tools/run.py",
            "[unused]: tools/ran.py",
            "tools/ran.py: no file or folder tools/ran.py",
            id="dead-unused-definition",
        ),
        pytest.param(
            '<a href="tools/run.py#L3">',
            '<a href="tools/rum.py#L3">',
            "tools/rum.py#L3: no file or folder tools/rum.py",
            id="dead-html-link",
        ),
        pytest.param(
            "![image](tools/run.py)",
            "![image](tools/run.txt)",
            "tools/run.txt: no file or folder tools/run.txt",
            id="dead-image",
        ),
        pytest.param(
            "(docs/GUIDE.md#by-id)",
            "(docs/guide.md#by-id)",
            "docs/guide.md#by-id: no file or folder docs/guide.md",
            id="wrong-case",
        ),
        pytest.param(
            "(docs/)",
            "(docs/GUIDE.md/)",
            "docs/GUIDE.md/: docs/GUIDE.md is not a folder",
            id="file-as-folder",
        ),
        pytest.param(
            "(../../issues)",
            "(../issues)",
            "../issues: leaves the repository by one level, which is no GitHub page",
            id="one-level-out",
        ),
    ],
)
def test_a_dead_link_in_a_temporary_copy_fails(
    tmp_path: Path, good: str, bad: str, problem: str
) -> None:
    """Each case writes the sound fixture to a temporary folder with one link broken; the
    helpers the document test uses report exactly that link."""
    assert good in FIXTURE_README
    write_fixture(tmp_path, FIXTURE_README.replace(good, bad))
    assert broken_links(tmp_path, "README.md") == [problem]
