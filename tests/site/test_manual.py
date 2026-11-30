"""The HTML manual docs/manual.html and its generator tools/site/make_manual.py."""

import html
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "site"))
import make_manual as mm  # noqa: E402


def _load_site_tests():
    """test_site.py by its path (tests/ is not a package, and "site" is a standard module)."""
    spec = importlib.util.spec_from_file_location(
        "_site_tests", Path(__file__).with_name("test_site.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_site = _load_site_tests()
_parse, github_slugs = _site._parse, _site.github_slugs

MARKDOWN = (ROOT / "USER_MANUAL.md").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "manual.html").read_text(encoding="utf-8")


def _body(markdown: str) -> str:
    return mm.body_html(markdown)[1]


def test_the_page_is_up_to_date():
    """docs/manual.html is what the generator makes of USER_MANUAL.md: after editing the manual,
    run python tools/site/make_manual.py."""
    assert mm.build_html(MARKDOWN) == PAGE


def test_every_heading_has_githubs_anchor():
    ids = {a for a in _parse(ROOT / "docs" / "manual.html").ids}
    assert github_slugs(MARKDOWN) <= ids


def test_no_dollar_is_left_outside_maths_and_code():
    text = re.sub(
        r'<span class="math-inline">.*?</span>|<div class="math-display">.*?</div>'
        r"|<code[^>]*>.*?</code>|<pre>.*?</pre>",
        "",
        PAGE,
        flags=re.S,
    )
    stray = [
        html.unescape(text[max(0, m.start() - 60) : m.end() + 20]) for m in re.finditer(r"\$", text)
    ]
    assert not stray, stray[:5]


def test_inline_and_display_maths():
    body = _body("Energy $E_h$ and\n\n$$\na = b\n$$\n")
    assert '<span class="math-inline">E_h</span>' in body
    assert '<div class="math-display">a = b</div>' in body


def test_a_formula_at_the_start_of_a_cell_or_paragraph_is_maths():
    body = _body("$A$ 0.01, $B$ 1.6\n\n| a | b |\n|---|---|\n| x | $E_h$, eV, 1 |\n")
    assert '<span class="math-inline">A</span>' in body
    assert '<span class="math-inline">E_h</span>' in body


def test_bars_inside_maths_do_not_split_a_table_cell():
    body = _body("| a | b |\n|---|---|\n| x | stops when $|x|$ > 10 |\n")
    assert body.count("<td>") == 2
    assert '<span class="math-inline">\\vert{}x\\vert{}</span>' in body


def test_tex_backslashes_survive_inside_maths():
    body = _body("$c\\,\\exp\\!\\big[x\\big]$\n")
    assert '<span class="math-inline">c\\,\\exp\\!\\big[x\\big]</span>' in body


def test_section_references_become_links():
    md = "## 4.2 Keys\n\nSee §4.2 and (P9a plan 2, §4.2).\n"
    assert _body(md).count('<a href="#42-keys">§4.2</a>') == 2


def test_references_to_another_manual_are_not_linked():
    md = (
        "## 4.1 A\n\n## 4.3 B\n\n## 5.3.1 C\n\n"
        "SHARC 4.1 manual §4.1; input from the public manual §4.1–§4.3, `output.dat` from §5.3.1.\n"
        "\nThe master plan §4.3 has them.\n"
    )
    assert "<a href" not in _body(md)


def test_an_unknown_section_number_is_left_as_text():
    assert "<a " not in _body("See §9.99.\n")


def test_relative_links_point_to_github_and_manual_links_stay_on_the_page():
    body = _body(
        "[notes](CHANGELOG.md), [keys](USER_MANUAL.md#42-keys), [x](#a), [w](https://x.y)\n"
    )
    assert 'href="https://github.com/AdemirCamargo57/gqteaSHMD/blob/main/CHANGELOG.md"' in body
    assert 'href="#42-keys"' in body
    assert 'href="#a"' in body
    assert 'href="https://x.y"' in body


def test_tables_scroll_and_markers_are_badges():
    body = _body("**[IMPLEMENTED, P4]** text\n\n| a |\n|---|\n| b |\n")
    assert '<strong class="mark mark-implemented">[IMPLEMENTED, P4]</strong>' in body
    assert '<div class="table-scroll">' in body


def test_raw_html_in_the_markdown_is_shown_as_text():
    assert "&lt;name&gt;" in _body("a <name> b\n")


def test_the_page_loads_katex_and_manual_js_only():
    page = _parse(ROOT / "docs" / "manual.html")
    assert page.scripts == ["vendor/katex/katex.min.js", "manual.js"]
    for tag, attr, value in page.links:
        if tag in ("script", "img") and attr == "src":
            assert not value.startswith("http"), value


def test_every_font_the_katex_stylesheet_names_is_present():
    css = (ROOT / "docs" / "vendor" / "katex" / "katex.min.css").read_text(encoding="utf-8")
    fonts = set(re.findall(r"url\(fonts/([^)]+\.woff2)\)", css))
    assert fonts
    for name in fonts:
        assert (ROOT / "docs" / "vendor" / "katex" / "fonts" / name).is_file(), name


def test_check_mode(tmp_path, monkeypatch, capsys):
    target, copy = tmp_path / "manual.html", tmp_path / "USER_MANUAL.md"
    monkeypatch.setattr(mm, "TARGET", target)
    monkeypatch.setattr(mm, "MARKDOWN_COPY", copy)
    assert mm.main(["--check"]) == 1
    assert mm.main([]) == 0
    assert copy.read_bytes() == (ROOT / "USER_MANUAL.md").read_bytes()
    assert mm.main(["--check"]) == 0
    target.write_text("stale", encoding="utf-8")
    assert mm.main(["--check"]) == 1
    assert mm.main([]) == 0
    copy.write_text("stale", encoding="utf-8")
    assert mm.main(["--check"]) == 1


def test_the_markdown_copy_is_the_manual():
    """docs/USER_MANUAL.md, the website's download, is the manual byte for byte."""
    copy = ROOT / "docs" / "USER_MANUAL.md"
    assert copy.read_bytes() == (ROOT / "USER_MANUAL.md").read_bytes()


def test_the_pages_offer_the_markdown_download():
    for name in ("index.html", "manual.html"):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert 'href="USER_MANUAL.md" download' in text, name
