"""The project website in docs/: links, manual anchors, the sample input, the figure data,
the student guide page and the links of the HTML manual (its content: tests/site/test_manual.py)."""

import html
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest

from gqteashmd.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
INDEX = DOCS / "index.html"
GUIDE = DOCS / "student-guide.html"
MANUAL = DOCS / "manual.html"
PAGES = ("index.html", "student-guide.html", "manual.html")
SAMPLE_INPUT = ROOT / "tools" / "sharc_compare" / "p9b" / "ethylene_seed2028.toml"
EXAMPLE_INPUT = DOCS / "examples" / "water-test.toml"
EXAMPLE_GEOMETRY = DOCS / "examples" / "water.xyz"
SITE_URL = "https://ademircamargo57.github.io/gqteaSHMD/"
# Written by hand: no local path may appear in them (the generated manual quotes example paths).
HAND_WRITTEN = (
    "index.html",
    "student-guide.html",
    "style.css",
    "app.js",
    "manual.js",
    "icon.svg",
    "trajectory.json",
    ".nojekyll",
    "examples/water-test.toml",
    "examples/water.xyz",
)
SITE_FILES = (
    *HAND_WRITTEN,
    "manual.html",
    "vendor/katex/katex.min.js",
    "vendor/katex/katex.min.css",
    "vendor/katex/LICENSE",
)
BEGIN = "<!-- populations-svg:begin -->"
END = "<!-- populations-svg:end -->"
FONT_HOSTS = ("https://fonts.googleapis.com", "https://fonts.gstatic.com")


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str, str]] = []  # (tag, attribute, value)
        self.ids: set[str] = set()
        self.scripts: list[str | None] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        for name in ("href", "src"):
            if a.get(name):
                self.links.append((tag, name, a[name]))
        if tag == "script":
            self.scripts.append(a.get("src"))


def _parse(path: Path) -> _Page:
    p = _Page()
    p.feed(path.read_text(encoding="utf-8"))
    return p


@pytest.fixture(scope="module")
def page() -> _Page:
    return _parse(INDEX)


@pytest.fixture(scope="module", params=PAGES)
def any_page(request) -> _Page:
    return _parse(DOCS / request.param)


@pytest.fixture(scope="module")
def manual_ids() -> set[str]:
    return _parse(MANUAL).ids


def github_slugs(markdown: str) -> set[str]:
    """GitHub's heading anchors: lower case, punctuation dropped, spaces to hyphens, -n repeats."""
    slugs: set[str] = set()
    seen: dict[str, int] = {}
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        m = None if in_code else re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        slug = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        slugs.add(slug if n == 0 else f"{slug}-{n}")
    return slugs


def test_the_slug_rule():
    md = "## 5.3 `gqteashmd single-point`\n```\n## not a heading\n```\n## A\n## A\n"
    assert github_slugs(md) == {"53-gqteashmd-single-point", "a", "a-1"}


def test_every_site_file_exists():
    for name in SITE_FILES:
        assert (DOCS / name).is_file(), name


def test_local_links_exist(any_page):
    for _tag, _attr, value in any_page.links:
        if value.startswith(("http://", "https://", "mailto:", "#")):
            continue
        assert (DOCS / value.split("#")[0]).is_file(), value


def test_fragment_links_have_targets(any_page):
    for _tag, _attr, value in any_page.links:
        if value.startswith("#"):
            assert value[1:] in any_page.ids, value


def test_links_to_manual_sections_have_targets(any_page, manual_ids):
    """A link to manual.html#x needs the section x on the page; manual.html#top is its main."""
    anchors = [v.split("#", 1)[1] for _t, _a, v in any_page.links if v.startswith("manual.html#")]
    missing = [a for a in anchors if a not in manual_ids]
    assert not missing, missing


def test_manual_anchors_exist(any_page):
    """Links to USER_MANUAL.md#x on GitHub, where a page still has any, name a real heading."""
    slugs = github_slugs((ROOT / "USER_MANUAL.md").read_text(encoding="utf-8"))
    anchors = [
        v.split("#", 1)[1] for _t, _a, v in any_page.links if re.search(r"USER_MANUAL\.md#", v)
    ]
    missing = [a for a in anchors if a not in slugs]
    assert not missing, missing


@pytest.mark.parametrize("name", ["index.html", "student-guide.html"])
def test_the_pages_link_to_the_html_manual(name):
    links = [v for _t, _a, v in _parse(DOCS / name).links]
    assert any(v.split("#")[0] == "manual.html" for v in links)
    assert not any("blob/main/USER_MANUAL.md" in v for v in links)


def test_only_app_js_and_the_fonts_are_loaded(page):
    assert page.scripts == ["app.js"]
    for tag, attr, value in page.links:
        if tag == "link" and value.startswith("http"):
            assert value.startswith(FONT_HOSTS), value
        if tag in ("script", "img") and attr == "src":
            assert not value.startswith("http"), value


def test_the_guide_loads_no_script_and_only_the_fonts():
    guide = _parse(GUIDE)
    assert guide.scripts == []
    for tag, attr, value in guide.links:
        if tag == "link" and value.startswith("http"):
            assert value.startswith(FONT_HOSTS), value
        if tag == "img" and attr == "src":
            assert not value.startswith("http"), value


def test_the_home_page_links_to_the_guide(page):
    assert any(v == "student-guide.html" for _t, _a, v in page.links)


def test_the_guide_names_the_release_on_the_home_page():
    m = re.search(r"Get gqteashmd (\d+\.\d+\.\d+)", INDEX.read_text(encoding="utf-8"))
    assert m, "no release on the home page"
    version = m.group(1)
    text = GUIDE.read_text(encoding="utf-8")
    assert f"For release {version}" in text
    assert f"releases/tag/v{version}" in text
    assert f"gqteashmd-{version}-py3-none-any.whl" in text


def _sample_input_text() -> str:
    text = INDEX.read_text(encoding="utf-8")
    m = re.search(
        r'<figure class="feature-figure input-sample">\s*<pre><code>(.*?)</code></pre>',
        text,
        re.S,
    )
    assert m, "no sample input figure"
    return html.unescape(m.group(1))


def test_the_sample_input_is_the_ensemble_input():
    assert _sample_input_text() == SAMPLE_INPUT.read_text(encoding="utf-8")


def test_the_sample_input_validates(tmp_path):
    shutil.copy(SAMPLE_INPUT, tmp_path / SAMPLE_INPUT.name)
    shutil.copy(ROOT / "tests" / "data" / "ethylene.xyz", tmp_path / "ethylene.xyz")
    assert cli_main(["validate", str(tmp_path / SAMPLE_INPUT.name)]) == 0


def test_the_trajectory_data():
    rec = json.loads((DOCS / "trajectory.json").read_text(encoding="utf-8"))
    assert set(rec) == {
        "source",
        "method",
        "dt_fs",
        "symbols",
        "state_labels",
        "time_fs",
        "active",
        "hop_index",
        "positions_angstrom",
    }
    n, atoms = len(rec["time_fs"]), len(rec["symbols"])
    assert len(rec["active"]) == n
    assert [len(f) for f in rec["positions_angstrom"]] == [atoms] * n
    assert all(len(xyz) == 3 for f in rec["positions_angstrom"] for xyz in f)
    h = rec["hop_index"]
    assert 0 < h < n and rec["active"][h] != rec["active"][h - 1]
    assert rec["time_fs"] == sorted(rec["time_fs"])


def test_the_hero_caption_names_the_hop_time():
    rec = json.loads((DOCS / "trajectory.json").read_text(encoding="utf-8"))
    hop_fs = rec["time_fs"][rec["hop_index"]]
    m = re.search(r"hops to S0 at (\d+) fs", INDEX.read_text(encoding="utf-8"))
    assert m and int(m.group(1)) == round(hop_fs)


def test_the_population_figure_and_its_caption():
    text = INDEX.read_text(encoding="utf-8")
    block = text.split(BEGIN)[1].split(END)[0]
    assert block.count("<svg ") == 1
    n = int(re.search(r'data-n-included="(\d+)"', block).group(1))
    total = int(re.search(r'data-n-selected="(\d+)"', block).group(1))
    tau = float(re.search(r'data-tau-fs="([\d.]+)"', block).group(1))
    lo, hi = (
        float(v) for v in re.search(r'data-tau-interval-fs="([\d.]+) ([\d.]+)"', block).groups()
    )
    caption = text.split(END)[1].split("<figcaption>")[1].split("</figcaption>")[0]
    assert f"Populations of the {n} of {total} trajectories" in caption
    assert f"tau {round(tau)} fs" in caption
    assert f"95 % interval {round(lo)} to {round(hi)} fs" in caption
    assert f"The other {total - n} ended early" in caption


def test_no_local_path_in_the_site_files():
    for name in HAND_WRITTEN:
        text = (DOCS / name).read_text(encoding="utf-8")
        # The page names "/mnt/c" and "a OneDrive folder" as places to avoid; a real path has a
        # separator after them.
        for pattern in (r"/home/\w", r"/mnt/[a-z]/", r"[A-Za-z]:\\", r"OneDrive[/\\]"):
            assert not re.search(pattern, text), (name, pattern)


def _example_input_text() -> str:
    text = INDEX.read_text(encoding="utf-8")
    m = re.search(
        r'<details class="example-input">\s*<summary>[^<]*</summary>\s*'
        r"<pre><code>(.*?)</code></pre>",
        text,
        re.S,
    )
    assert m, "no example input on the home page"
    return html.unescape(m.group(1))


def test_the_example_input_on_the_page_is_the_download():
    assert _example_input_text() == EXAMPLE_INPUT.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["index.html", "student-guide.html"])
def test_the_pages_offer_the_example_files_for_download(name):
    text = (DOCS / name).read_text(encoding="utf-8")
    for path in ("examples/water-test.toml", "examples/water.xyz"):
        assert f'<a href="{path}" download>' in text, (name, path)


def test_the_download_commands_name_site_files():
    text = INDEX.read_text(encoding="utf-8")
    urls = re.findall(r"curl -LO (\S+)", text)
    assert len(urls) == 2
    for url in urls:
        assert url.startswith(SITE_URL), url
        assert (DOCS / url.removeprefix(SITE_URL)).is_file(), url


def test_the_example_input_validates(tmp_path):
    shutil.copy(EXAMPLE_INPUT, tmp_path / EXAMPLE_INPUT.name)
    shutil.copy(EXAMPLE_GEOMETRY, tmp_path / EXAMPLE_GEOMETRY.name)
    assert cli_main(["validate", str(tmp_path / EXAMPLE_INPUT.name)]) == 0


@pytest.mark.pyscf
@pytest.mark.slow
def test_the_example_input_runs_to_the_analysis(tmp_path):
    """The home page promises a run through all eight stages with every trajectory finished."""
    shutil.copy(EXAMPLE_INPUT, tmp_path / EXAMPLE_INPUT.name)
    shutil.copy(EXAMPLE_GEOMETRY, tmp_path / EXAMPLE_GEOMETRY.name)
    assert cli_main(["run", str(tmp_path / EXAMPLE_INPUT.name)]) == 0
    run = tmp_path / "run"
    summary = json.loads((run / "06_dynamics" / "dynamics_summary.json").read_text())
    outcomes = [row["outcome"] for row in summary["trajectories"]]
    assert outcomes == ["finished"] * 3
    analysis = json.loads((run / "07_analysis" / "analysis.json").read_text())
    assert analysis["n_complete"] == 3
