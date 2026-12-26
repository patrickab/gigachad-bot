"""Tests of `lib.host_files.wiki_links`: which file a wiki link opens, how it is rewritten, and how often the mounts are walked."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from urllib.parse import quote

import pytest

from lib.host_files import wiki_links
from lib.host_files.file_walk import walk_files

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def note(tmp_path: Path) -> Path:
    """A note in a folder of its own, outside the mounts."""
    return _file(tmp_path / "notes" / "note.md")


@pytest.fixture
def mounts(tmp_path: Path) -> list[Path]:
    """Two empty mounts, in the order they are searched."""
    folders = [tmp_path / "first", tmp_path / "second"]
    for folder in folders:
        folder.mkdir()
    return folders


@pytest.fixture
def walks(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    """How often each mount was walked."""
    counts: Counter[Path] = Counter()

    def counting_walk(base: Path):
        counts[base] += 1
        return walk_files(base)

    monkeypatch.setattr(wiki_links, "walk_files", counting_walk)
    return counts


def _file(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _resolve(content: str, note: Path, mounts: list[Path], *, admitted: bool = True) -> str:
    return wiki_links.resolve_wiki_content(content, str(note), mounts, lambda _path: admitted)


def test_note_folder_wins_over_the_mounts(note: Path, mounts: list[Path]) -> None:
    beside = _file(note.parent / "target.md")
    _file(mounts[0] / "target.md")
    assert _resolve("[[target]]", note, mounts) == f"[target](#file:{beside})"


def test_file_beside_the_note_needs_access_and_else_falls_back_to_the_mounts(note: Path, mounts: list[Path]) -> None:
    _file(note.parent / "target.md")
    mounted = _file(mounts[0] / "target.md")
    assert _resolve("[[target]]", note, mounts, admitted=False) == f"[target](#file:{mounted})"


def test_earlier_mount_wins(note: Path, mounts: list[Path]) -> None:
    # The earlier mount wins even with the less preferred name.
    first = _file(mounts[0] / "deep" / "target")
    _file(mounts[1] / "target.md")
    assert _resolve("[[target]]", note, mounts) == f"[target](#file:{first})"


def test_markdown_file_wins_over_the_bare_name_within_a_mount(note: Path, mounts: list[Path]) -> None:
    _file(mounts[0] / "target")
    markdown = _file(mounts[0] / "deep" / "target.md")
    assert _resolve("[[target]]", note, mounts) == f"[target](#file:{markdown})"


def test_file_wins_over_its_namesakes_in_subfolders(note: Path, mounts: list[Path]) -> None:
    # Subfolders on both sides of the file, since directory order is arbitrary.
    for index in range(10):
        _file(mounts[0] / f"before{index}" / "dir" / "target.md")
    upper = _file(mounts[0] / "dir" / "target.md")
    for index in range(10):
        _file(mounts[0] / f"after{index}" / "dir" / "target.md")
    assert _resolve("[[dir/target]]", note, mounts) == f"[dir/target](#file:{upper})"


def test_name_with_a_folder_matches_the_end_of_the_path(note: Path, mounts: list[Path]) -> None:
    _file(mounts[0] / "other" / "target.md")
    _file(mounts[0] / "subdir" / "target.md")
    match = _file(mounts[0] / "deep" / "dir" / "target.md")
    assert _resolve("[[dir/target]]", note, mounts) == f"[dir/target](#file:{match})"


def test_mount_folder_itself_is_no_part_of_a_match(note: Path, mounts: list[Path]) -> None:
    _file(mounts[0] / "target.md")
    assert _resolve("[[first/target]]", note, mounts) == "[first/target](#)"


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("[[target#Heading]]", "[target#Heading](#file:{target})"),
        ("[[target|Alias]]", "[Alias](#file:{target})"),
        ("[[target#Heading|Alias]]", "[Alias](#file:{target})"),
        ("[[#Heading]]", "[#Heading](#)"),
        ("[[missing]]", "[missing](#)"),
        ("[[missing|Alias]]", "[Alias](#)"),
        ("![[target]]", "[target](#file:{target})"),
        ("![[target|Alias]]", "[target](#file:{target})"),
        ("![[my plot.png|300]]", "![my plot.png](/api/fileviewer/raw?path={plot})"),
        # The embed pass leaves it as written, then the link pass rewrites the `[[missing]]` in it.
        ("![[missing.png]]", "![missing.png](#)"),
        ("![[target]] and [[target]]", "[target](#file:{target}) and [target](#file:{target})"),
    ],
)
def test_rewriting(note: Path, mounts: list[Path], written: str, expected: str) -> None:
    target = _file(mounts[0] / "target.md")
    plot = _file(mounts[0] / "my plot.png")
    assert _resolve(written, note, mounts) == expected.format(target=target, plot=quote(str(plot)))


@pytest.mark.parametrize(
    "code",
    [
        "```bash\nif {markup}; then\n```",
        "~~~toml\n{markup}\n~~~",
        "```\r\n{markup}\r\n```",
        "````\n```\n{markup}\n```\n{markup}\n````",
        "~~~\n```\n{markup}\n~~~",
        '```python\n"""\n    ```\n    x\n    ```\n{markup}\n```',
        "- item\n\n    ```\n    {markup}\n    ```",
        "10. ```\n    {markup}\n    ```",
        "> ```\n> {markup}\n> ```",
        "`{markup}`",
        "``a ` {markup}``",
        "```{markup}```",
        "`two\nlines {markup}`",
    ],
)
def test_code_stays_as_written_beside_a_link(note: Path, mounts: list[Path], code: str) -> None:
    target = _file(mounts[0] / "target.md")
    _file(note.parent / "plot.png")
    code = code.format(markup="[[target]] ![[target]] ![p](plot.png)")
    link = f"[target](#file:{target})"
    assert _resolve(f"[[target]]\n\n{code}\n[[target]]", note, mounts) == f"{link}\n\n{code}\n{link}"


@pytest.mark.parametrize(
    "written",
    [
        "text\n\n    [[ -f x ]]\n\n    [[ -f x ]]\n{link}",
        "text\r\n\r\n\t[[ -f x ]]\r\n{link}",
        "    [[ -f x ]]\n\n{link}",
        "text\n\n    ```\n\n{link}",
        "- item\n\ntext\n\n    [[ -f x ]]\n\n{link}",
    ],
)
def test_indented_code_stays_as_written(note: Path, mounts: list[Path], written: str) -> None:
    resolved = _resolve(written.format(link="[[missing]]"), note, mounts)
    assert resolved == written.format(link="[missing](#)")


@pytest.mark.parametrize(
    "written",
    [
        "text\n    {link}",
        "- item\n\n    {link}",
        "1. item\nlazy\n\n\t{link}",
        "- item\n\n  more\n\n    {link}",
        "- item\n\n    - nested\n\n        {link}",
        "text[^1]\n\n[^1]: note\n\n    {link}",
    ],
)
def test_indented_continuation_is_no_code(note: Path, mounts: list[Path], written: str) -> None:
    resolved = _resolve(written.format(link="[[missing]]"), note, mounts)
    assert resolved == written.format(link="[missing](#)")


def test_an_unclosed_fence_is_code_to_the_end(note: Path, mounts: list[Path]) -> None:
    code = "```\n[[target]]\n\n~~~\n![[target]]"
    assert _resolve(f"[[missing]]\n{code}", note, mounts) == f"[missing](#)\n{code}"


@pytest.mark.parametrize(
    "written",
    ["a ` stray\n\n{link} ` stray", r"\`{link}\`", "`` {link} `", "a ` stray\n```\n`\n```\n{link}", "{link} `code` {link}"],
)
def test_backticks_that_enclose_no_code_hide_no_link(note: Path, mounts: list[Path], written: str) -> None:
    resolved = _resolve(written.format(link="[[missing]]"), note, mounts)
    assert resolved == written.format(link="[missing](#)")


def test_relative_images_resolve_only_beside_the_note(note: Path, mounts: list[Path]) -> None:
    plot = _file(note.parent / "img" / "plot.png")
    _file(mounts[0] / "mounted.png")
    untouched = "![a](mounted.png) ![b](https://example.org/x.png) ![c](/img/plot.png)"
    assert _resolve(f"![p](img/plot.png) {untouched}", note, mounts) == (
        f"![p](/api/fileviewer/raw?path={plot}) {untouched}"
    )
    assert _resolve("![p](img/plot.png)", note, mounts, admitted=False) == "![p](img/plot.png)"


def test_ignored_files_do_not_resolve_through_a_mount(note: Path, mounts: list[Path]) -> None:
    _file(mounts[0] / ".gitignore", "hidden.md\n")
    _file(mounts[0] / "hidden.md")
    _file(mounts[0] / "node_modules" / "package.md")
    assert _resolve("[[hidden]] [[package]]", note, mounts) == "[hidden](#) [package](#)"


@pytest.mark.parametrize("name", ["*", "targe?", "**/target", "/target"])
def test_glob_characters_and_a_leading_slash_match_no_other_file(note: Path, mounts: list[Path], name: str) -> None:
    _file(mounts[0] / "target.md")
    assert _resolve(f"[[{name}]]", note, mounts) == f"[{name}](#)"


def test_glob_characters_match_themselves(note: Path, mounts: list[Path]) -> None:
    _file(mounts[0] / "axb.md")
    starred = _file(mounts[0] / "deep" / "a*b.md")
    assert _resolve("[[a*b]]", note, mounts) == f"[a*b](#file:{quote(str(starred))})"


def test_unresolved_links_walk_each_mount_once(note: Path, mounts: list[Path], walks: Counter[Path]) -> None:
    _resolve("![[one.png]] [[two]] [[dir/three]] [[two]]", note, mounts)
    assert walks == {mounts[0]: 1, mounts[1]: 1}


def test_later_mount_is_not_walked_once_every_name_is_found(
    note: Path, mounts: list[Path], walks: Counter[Path]
) -> None:
    _file(mounts[0] / "one.png")
    _file(mounts[0] / "two.md")
    _resolve("![[one.png]] [[two]]", note, mounts)
    assert walks == {mounts[0]: 1}


@pytest.mark.parametrize("content", ["[[beside]] ![[beside]]", "no links", "[[#Heading]]", "`[[code]]`"])
def test_no_walk_without_a_name_to_find(note: Path, mounts: list[Path], walks: Counter[Path], content: str) -> None:
    _file(note.parent / "beside.md")
    _resolve(content, note, mounts)
    assert not walks
