"""Keep the READMEs, the figures and the rest of the repository consistent and readable."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Every README opens with a switcher that lists the languages in this order.
LANGUAGES = [
    ("README.md", "🇺🇸", "English"),
    ("README.ko.md", "🇰🇷", "한국어"),
    ("README.zh-CN.md", "🇨🇳", "简体中文"),
    ("README.zh-HK.md", "🇭🇰", "繁體中文"),
    ("README.ja.md", "🇯🇵", "日本語"),
]
READMES = [name for name, _, _ in LANGUAGES]
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")


def _prose_lines(markdown: str) -> list[str]:
    """Return the lines of ``markdown`` that are outside fenced code blocks."""
    lines: list[str] = []
    fence = ""
    for line in markdown.splitlines():
        match = _FENCE.match(line)
        if not fence:
            if match:
                fence = match.group(1)
            else:
                lines.append(line)
        elif (
            match
            and match.group(1)[0] == fence[0]
            and len(match.group(1)) >= len(fence)
            and not match.group(2).strip()
        ):
            fence = ""
    return lines


def _github_anchor(heading: str) -> str:
    """Return GitHub's anchor for a heading.

    GitHub takes the heading's text without Markdown syntax, lower-cases it, deletes every
    character that is not a letter, mark, number, connector punctuation (such as '_'), space
    or hyphen, and turns each space into '-'. Kana, CJK ideographs and Hangul are letters and
    stay, while ASCII and full-width punctuation is deleted.
    """
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link counts as its text
    kept = (
        char
        for char in text.strip().lower()
        if char in " -" or unicodedata.category(char).startswith(("L", "M", "N", "Pc"))
    )
    return "".join(kept).replace(" ", "-")


def _anchors(markdown: str) -> set[str]:
    """Return the anchors of the headings in ``markdown``. Repeats get -1, -2, ..."""
    anchors: set[str] = set()
    seen: Counter[str] = Counter()
    for line in _prose_lines(markdown):
        if match := _HEADING.match(line):
            anchor = _github_anchor(match.group(2))
            anchors.add(f"{anchor}-{seen[anchor]}" if seen[anchor] else anchor)
            seen[anchor] += 1
    return anchors


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Held-out confirmations", "held-out-confirmations"),
        ("`sqbudget` **CLI** [reference](#cli)", "sqbudget-cli-reference"),
        ("真实的 INT8 内核", "真实的-int8-内核"),
        ("実際の INT8 カーネル", "実際の-int8-カーネル"),
        ("예산 세기", "예산-세기"),
        (
            "安裝\N{FULLWIDTH LEFT PARENTHESIS}可選\N{FULLWIDTH RIGHT PARENTHESIS}"
            "\N{FULLWIDTH COLON}步驟、說明。為何\N{FULLWIDTH QUESTION MARK}",
            "安裝可選步驟說明為何",
        ),
    ],
)
def test_github_anchor(heading: str, anchor: str) -> None:
    assert _github_anchor(heading) == anchor


def test_anchors_skip_code_blocks_and_number_repeats() -> None:
    markdown = "# 概要\n\n```bash\n# 这是注释\n```\n\n~~~text\n## Not a heading\n~~~\n\n## 概要\n"
    assert _anchors(markdown) == {"概要", "概要-1"}


@pytest.mark.parametrize("name", READMES)
def test_readme_links_resolve(name: str) -> None:
    readme = (ROOT / name).read_text(encoding="utf-8")
    prose = "\n".join(_prose_lines(readme))
    targets = re.findall(r"\]\(([^)\s]+)\)", prose) + re.findall(r'src="([^"]+)"', prose)
    anchors = _anchors(readme)
    local = [target for target in targets if not re.match(r"[a-z][a-z0-9+.-]*:", target)]
    assert local
    for target in local:
        path, _, anchor = target.partition("#")
        if path:
            assert (ROOT / path).exists(), f"{name} links to missing {path}"
        else:
            assert anchor in anchors, f"{name} links to missing section #{anchor}"


@pytest.mark.parametrize("name", READMES)
def test_readme_opens_with_the_language_switcher(name: str) -> None:
    switcher = " | ".join(
        f"{flag} **{language}**" if readme == name else f"{flag} [{language}]({readme})"
        for readme, flag, language in LANGUAGES
    )
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    assert lines[:3] == ['<div align="center">', "", switcher]


def _skeleton(markdown: str) -> dict[str, object]:
    """What a faithful translation keeps: sections, code blocks, tables and file links."""
    prose = _prose_lines(markdown)
    files = re.findall(r"\]\(((?!README|#|[a-z][a-z0-9+.-]*:)[^)\s]+)\)", "\n".join(prose))
    return {
        "heading levels": [len(m.group(1)) for line in prose if (m := _HEADING.match(line))],
        "code blocks": sum(1 for line in markdown.splitlines() if _FENCE.match(line)) // 2,
        "table rows": sum(1 for line in prose if line.startswith("|")),
        "file links": sorted(files),
        "images": re.findall(r'src="([^"]+)"', "\n".join(prose)),
    }


@pytest.mark.parametrize("name", READMES[1:])
def test_translations_follow_the_english_readme(name: str) -> None:
    english = _skeleton((ROOT / "README.md").read_text(encoding="utf-8"))
    assert _skeleton((ROOT / name).read_text(encoding="utf-8")) == english


def _commands(markdown: str) -> list[str]:
    """Return the shell commands in ``markdown``'s code blocks, without their comments."""
    blocks = re.findall(r"^```(?:bash|python)\n(.*?)^```", markdown, flags=re.M | re.S)
    return [re.sub(r"\s+#.*", "", block) for block in blocks]


@pytest.mark.parametrize("name", READMES[1:])
def test_translations_keep_the_commands(name: str) -> None:
    english = _commands((ROOT / "README.md").read_text(encoding="utf-8"))
    assert _commands((ROOT / name).read_text(encoding="utf-8")) == english


def _headline_numbers() -> list[str]:
    """The numbers every README states, formatted from results/findings.json."""
    findings = json.loads((ROOT / "results" / "findings.json").read_text(encoding="utf-8"))
    reproduction = findings["reproduction"]
    c4 = findings["c4_shard3"]
    headline = c4["ranked_vs_uniform"]
    int8 = findings["int8_latency"]
    numbers = [f"{method['ppl']:.3f}" for method in reproduction["methods"].values()]
    numbers += [f"{reproduction['windows']:,}", f"{reproduction['targets']:,}"]
    numbers.append(f"{reproduction['gap_recovered_percent']:.1f}%")
    numbers += [f"{c4['documents']:,}", f"{c4['targets_per_seed']:,}"]
    for method in c4["methods"].values():
        numbers += [f"{ppl:.3f}" for ppl in method["ppl"].values()]
    numbers += [f"{headline['delta_nll']:.5f}", *(f"{end:.5f}" for end in headline["ci95"])]
    numbers.append(f"{headline['ppl_change_percent']:.2f}%")
    numbers += [f"{share:.1f}%" for share in c4["share_of_fine_gain_percent"].values()]
    numbers += [f"{findings['budget']['fine_groups']['8']['extra_weight_scales']:,}"]
    numbers += [f"{findings['budget']['all_fine']['extra_weight_scales']:,}"]
    for method in int8["methods"].values():
        numbers += [f"{method['latency_ms']:.1f}", f"{method['peak_gpu_bytes'] / 1e9:.2f}"]
        numbers.append(f"{method['ppl']:.3f}")
    numbers += [f"{int8['speedup_over_fp16']:.2f}", f"{int8['memory_saving_percent']:.1f}%"]
    return numbers


def test_headline_numbers_are_formatted_as_expected() -> None:
    numbers = _headline_numbers()
    for expected in ["17.386", "73.6%", "18.063", "-0.00398", "-0.40%", "71.3%", "275.1", "1.63"]:
        assert expected in numbers


@pytest.mark.parametrize("name", READMES)
def test_readme_states_the_recorded_numbers(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8").replace("\N{MINUS SIGN}", "-")
    missing = [number for number in _headline_numbers() if number not in text]
    assert not missing, f"{name} does not state {missing}"


def test_figures_are_up_to_date() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# Symbols that read as machine-written in this project's prose: the em dash, the middle dots
# and the full-width semicolon. Code may still use ';', so the ASCII semicolon is only checked
# in prose below.
_BANNED = re.compile("[\N{EM DASH}\N{MIDDLE DOT}\N{KATAKANA MIDDLE DOT}\N{FULLWIDTH SEMICOLON}]")
_CHECKED = {".md", ".py", ".js", ".mjs", ".html", ".css", ".svg", ".yml", ".toml", ".sh", ".json"}
_SKIPPED = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "_site",
    "node_modules",
    "rankings",
    "runs",
}


def _own_files() -> Iterator[Path]:
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.is_file() and path.suffix in _CHECKED and not _SKIPPED & set(relative.parts):
            yield path


def test_own_files_are_listed() -> None:
    names = {path.relative_to(ROOT).as_posix() for path in _own_files()}
    assert {"README.md", "site/index.html", "docs/banner.svg", "pyproject.toml"} <= names


def test_no_banned_symbols() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in _own_files()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _BANNED.search(line)
    ]
    assert not offenders, offenders


def _prose_semicolons(markdown: str) -> list[str]:
    lines = []
    for line in _prose_lines(markdown):
        text = re.sub(r"`[^`]*`", "", line)  # inline code
        text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
        text = re.sub(r"&#?\w+;", "", text)  # HTML entities
        if ";" in text:
            lines.append(line)
    return lines


def test_prose_semicolon_check_ignores_code() -> None:
    markdown = "Run `a; b` and see [x](https://e.com/?a=1;b=2) &amp; more.\n```sh\na; b\n```\n"
    assert _prose_semicolons(markdown) == []
    assert _prose_semicolons("One clause; another.") == ["One clause; another."]


def test_no_semicolons_in_markdown_prose() -> None:
    offenders = {
        str(path.relative_to(ROOT)): found
        for path in _own_files()
        if path.suffix == ".md" and (found := _prose_semicolons(path.read_text(encoding="utf-8")))
    }
    assert not offenders, offenders


def test_no_semicolons_in_figure_text() -> None:
    for path in _own_files():
        if path.suffix == ".svg":
            texts = re.findall(r"<(?:title|desc|text)\b[^>]*>([^<]*)<", path.read_text("utf-8"))
            assert not [text for text in texts if ";" in text], path
