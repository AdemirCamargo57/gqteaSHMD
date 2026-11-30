"""Build the HTML user manual of the project website, docs/manual.html, from USER_MANUAL.md.

Usage, in WSL from the repository root (after every change of USER_MANUAL.md):

    python tools/site/make_manual.py            # writes docs/manual.html and docs/USER_MANUAL.md
    python tools/site/make_manual.py --check    # exit 1 if either is out of date

docs/USER_MANUAL.md is a byte-for-byte copy of the Markdown, for the website's download link (a
file on the site's own address can be saved with the ``download`` attribute; one on GitHub
cannot).

The page uses the look of docs/student-guide.html (style.css). The Markdown is converted with
markdown-it-py (CommonMark, tables, strikethrough) and mdit-py-plugins (dollar maths); the
formulas are written out as TeX inside ``math-inline``/``math-display`` elements and drawn in the
browser by the KaTeX copy in docs/vendor/katex/ (manual.js). Headings get GitHub's anchors, so a
link to USER_MANUAL.md#<anchor> on GitHub and to manual.html#<anchor> lead to the same section.
Section references such as "§4.2" become links when that section exists here (not when they
follow the word "manual", which names another program's manual). Relative links point to the
file on GitHub. The output depends only on the Markdown text, so it is reproducible.
"""

# ruff: noqa: E501  (the HTML page template below has long lines)

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "USER_MANUAL.md"
TARGET = ROOT / "docs" / "manual.html"
MARKDOWN_COPY = ROOT / "docs" / "USER_MANUAL.md"
REPO_BLOB = "https://github.com/AdemirCamargo57/gqteaSHMD/blob/main/"
MANUAL_ON_GITHUB = REPO_BLOB + "USER_MANUAL.md"
SECTION_REF = re.compile(r"§(\d+(?:\.\d+)*)")
# "§" after "manual" or "master plan" in the same sentence names another document (the SHARC 4.1
# manual, the master plan): it is not linked, nor are the references that continue its list or
# range ("the public manual §4.1–§4.3, `output.dat` from §5.3.1").
NOT_OURS = re.compile(r"\b(manual|master plan)\b[^.;§]{0,60}$", re.IGNORECASE)
CHAIN_GAP = 40
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")
MARKER = re.compile(r"<strong>\[(IMPLEMENTED|PLANNED)([^\]<]*)\]</strong>")


def github_slug(text: str, seen: dict[str, int]) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens, -n repeats."""
    slug = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return slug if n == 0 else f"{slug}-{n}"


def _plain_text(inline: Token) -> str:
    """The rendered text of a heading's inline token (what GitHub slugs)."""
    parts: list[str] = []
    for child in inline.children or []:
        if child.type in ("text", "code_inline", "math_inline", "html_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
    return "".join(parts)


def _section_anchors(tokens: list[Token]) -> dict[str, str]:
    """Give every heading its GitHub id; return section number -> anchor ("4.2" -> "42-...")."""
    seen: dict[str, int] = {}
    numbers: dict[str, str] = {}
    for i, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        text = _plain_text(tokens[i + 1])
        slug = github_slug(text, seen)
        token.attrSet("id", slug)
        m = SECTION_NUMBER.match(text.strip())
        if m and m.group(1) not in numbers:
            numbers[m.group(1)] = slug
    return numbers


def _link_target(href: str) -> str:
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href
    path, _, fragment = href.partition("#")
    if path == "USER_MANUAL.md":
        return "#" + fragment if fragment else "#top"
    return REPO_BLOB + path + ("#" + fragment if fragment else "")


def _foreign(preceding: str, last_foreign_end: int | None) -> bool:
    """Whether a § reference whose block text before it is `preceding` names another document."""
    if NOT_OURS.search(preceding):
        return True
    if last_foreign_end is None:
        return False
    gap = preceding[last_foreign_end:]
    return len(gap) <= CHAIN_GAP and ". " not in gap


def _link_sections(tokens: list[Token], numbers: dict[str, str]) -> None:
    """Turn "§4.2" in plain text (not in code, links or headings) into a link to that section."""
    for i, block in enumerate(tokens):
        if block.type != "inline" or (i and tokens[i - 1].type == "heading_open"):
            continue
        children: list[Token] = []
        in_link = 0
        seen = ""  # the block's text so far (text, code and maths), for the context rules
        last_foreign_end: int | None = None
        for child in block.children or []:
            if child.type == "link_open":
                in_link += 1
                child.attrSet("href", _link_target(str(child.attrGet("href") or "")))
            elif child.type == "link_close":
                in_link -= 1
            if child.type != "text" or in_link or "§" not in child.content:
                children.append(child)
                if child.type in ("text", "code_inline", "math_inline"):
                    seen += child.content
                continue
            text, pos = child.content, 0
            for m in SECTION_REF.finditer(text):
                anchor = numbers.get(m.group(1))
                if anchor is None or _foreign(seen + text[: m.start()], last_foreign_end):
                    last_foreign_end = len(seen) + m.end()
                    continue
                if m.start() > pos:
                    children.append(_text(text[pos : m.start()]))
                opening = Token("link_open", "a", 1)
                opening.attrSet("href", "#" + anchor)
                children += [opening, _text(m.group(0)), Token("link_close", "a", -1)]
                pos = m.end()
            if pos < len(text):
                children.append(_text(text[pos:]))
            seen += text
        block.children = children


def _text(content: str) -> Token:
    token = Token("text", "", 0)
    token.content = content
    return token


def _renderer() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "typographer": False})
    md.enable(["table", "strikethrough"])
    # allow_digits must stay True: with False, mdit-py-plugins 0.7 tests the character before
    # a "$" at the start of a paragraph or cell as src[-1] (the last one) and drops the formula.
    dollarmath_plugin(md, allow_space=True, allow_digits=True, double_inline=False)

    def math_inline(self, tokens, idx, options, env):
        return f'<span class="math-inline">{html.escape(tokens[idx].content)}</span>'

    def math_block(self, tokens, idx, options, env):
        return f'<div class="math-display">{html.escape(tokens[idx].content.strip())}</div>\n'

    def table_open(self, tokens, idx, options, env):
        return '<div class="table-scroll">\n<table>\n'

    def table_close(self, tokens, idx, options, env):
        return "</table>\n</div>\n"

    md.add_render_rule("math_inline", math_inline)
    md.add_render_rule("math_block", math_block)
    md.add_render_rule("table_open", table_open)
    md.add_render_rule("table_close", table_close)
    return md


CODE_OR_MATH = re.compile(r"(`+)(.*?)\1|\$[^$\n]+\$")


def protect_table_bars(markdown: str) -> str:
    """In table rows, write a "|" inside $...$ as "\\vert{}" (the same symbol), so that it does
    not split the cell ("$|x|$" in a table cell would end the cell on GitHub too)."""

    def fix_row(line: str) -> str:
        def fix(m: re.Match[str]) -> str:
            text = m.group(0)
            return text if text.startswith("`") else text.replace("|", "\\vert{}")

        return CODE_OR_MATH.sub(fix, line)

    out, in_fence = [], False
    for line in markdown.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        out.append(fix_row(line) if not in_fence and line.lstrip().startswith("|") else line)
    return "\n".join(out)


def body_html(markdown: str) -> tuple[str, str]:
    """The manual's title and its body as HTML."""
    md = _renderer()
    env: dict = {}
    tokens = md.parse(protect_table_bars(markdown), env)
    numbers = _section_anchors(tokens)
    _link_sections(tokens, numbers)
    title = next(
        (
            _plain_text(tokens[i + 1])
            for i, t in enumerate(tokens)
            if t.type == "heading_open" and t.tag == "h1"
        ),
        "gqteashmd user manual",
    )
    body = md.renderer.render(tokens, md.options, env)
    body = MARKER.sub(
        lambda m: (
            f'<strong class="mark mark-{m.group(1).lower()}">[{m.group(1)}{m.group(2)}]</strong>'
        ),
        body,
    )
    return title, body


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="The gqteashmd user manual: installation, the input file, the commands, the output files, how a run works, and the computational methods with their formulas and validation.">
<link rel="icon" type="image/svg+xml" href="icon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,600;0,700;1,400&family=Public+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="vendor/katex/katex.min.css">
<link rel="stylesheet" href="style.css">
<script src="vendor/katex/katex.min.js" defer></script>
<script src="manual.js" defer></script>
</head>
<body>
<!-- Generated from USER_MANUAL.md by tools/site/make_manual.py: edit the Markdown, then rerun it. -->

<header class="site-header">
  <div class="wrap header-row">
    <a class="brand" href="index.html" aria-label="gqteashmd home">
      <img src="icon.svg" alt="" width="36" height="36">
      <span>gqteashmd</span>
    </a>
    <nav aria-label="Main">
      <a href="index.html">Home</a>
      <a href="student-guide.html">Student guide</a>
      <a href="#contents">Contents</a>
      <a href="USER_MANUAL.md" download>Download as Markdown</a>
    </nav>
  </div>
</header>

<main id="top" class="guide manual">
  <div class="wrap">
{body}
  </div>
</main>

<footer class="site-footer">
  <div class="wrap">
    <p>This page is generated from <a href="{source}">USER_MANUAL.md</a>, with the same text; <a href="USER_MANUAL.md" download>download the Markdown</a>. gqteashmd is free software released under the <a href="{blob}LICENSE">MIT License</a>. © 2026 the gqteashmd developers, State University of Goiás. Formulas are drawn by <a href="https://katex.org/">KaTeX</a> (MIT License). <a href="#top">Back to the top</a>.</p>
  </div>
</footer>

</body>
</html>
"""


def build_html(markdown: str) -> str:
    title, body = body_html(markdown)
    return PAGE.format(
        title=html.escape(title),
        body=body.rstrip("\n"),
        source=MANUAL_ON_GITHUB,
        blob=REPO_BLOB,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if docs/manual.html or its copy is stale"
    )
    args = parser.parse_args(argv)
    source = SOURCE.read_bytes()
    outputs = {TARGET: build_html(source.decode("utf-8")).encode("utf-8"), MARKDOWN_COPY: source}
    if args.check:
        stale = [p for p, data in outputs.items() if not p.is_file() or p.read_bytes() != data]
        for path in stale:
            print(f"{path} is out of date: run python tools/site/make_manual.py", file=sys.stderr)
        if not stale:
            print(f"{TARGET} and {MARKDOWN_COPY} are up to date")
        return 1 if stale else 0
    for path, data in outputs.items():
        path.write_bytes(data)
        print(f"wrote {path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
