"""Measures the script bytes each page of an existing static build of the web frontend loads at first.

- Reads files only and builds nothing. `bytes` is the uncompressed size, which the browser must parse; detail `gzip_bytes`
  is about what it downloads
- Counts the scripts a page's HTML names. What the page loads later on demand, such as an editor, is not in it, nor are
  the polyfills modern browsers skip
- Recorded under the commit its checkout is on now: measure right after a build. A build older than that commit is refused
- Recorded as instance `dev`, whichever checkout it is: no backend is involved
"""

import argparse
import gzip
from html.parser import HTMLParser
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit

from perf.bench.common import REPOSITORY, percentile
from perf.recorder import record, start_recording

BUILD_FOLDER = Path("src/frontend/out")


class ScriptSources(HTMLParser):
    """Collects the scripts of a page that a modern browser loads, each once."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        source = attributes.get("src")
        if tag == "script" and source and "nomodule" not in attributes:
            self.sources.add(unquote(urlsplit(source).path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkout", type=Path, default=REPOSITORY, help=f"whose {BUILD_FOLDER} is measured (default: this one)")
    parser.add_argument("--allow-old", action="store_true", help="measure a build older than the checkout's commit, unrecorded")
    arguments = parser.parse_args()
    build = arguments.checkout / BUILD_FOLDER
    if not (build / "index.html").is_file():
        parser.error(f"{build} holds no build: run `npm --prefix src/frontend run build` in its checkout")
    is_old = (build / "index.html").stat().st_mtime < commit_time(arguments.checkout)
    if is_old and not arguments.allow_old:
        parser.error(f"{build} is older than its checkout's commit: build again, or pass --allow-old to only print it")
    if not is_old:
        start_recording("bench", "dev", arguments.checkout)

    measure_pages(build)
    if is_old:
        print("  Not recorded: the build is older than its checkout's commit")


def measure_pages(build: Path) -> None:
    print(f"bench.bundle_size: scripts per page of {build}")
    print("       KB  gzip KB  scripts  page")
    page_sizes = []
    for page in sorted(build.rglob("*.html")):
        sources = script_sources(page)
        scripts = [(build / source.lstrip("/")).read_bytes() for source in sources]
        size = sum(len(script) for script in scripts)
        gzip_size = sum(len(gzip.compress(script)) for script in scripts)
        name = f"/{page.relative_to(build).with_suffix('')}".removesuffix("index")
        record("bench.bundle_size", name, bytes=size, detail={"run": 1, "gzip_bytes": gzip_size, "scripts": len(scripts)})
        page_sizes.append(size)
        print(f"  {size / 1000:7.0f}  {gzip_size / 1000:7.0f}  {len(scripts):7}  {name}")
    p50_kb, p95_kb = (percentile(page_sizes, percent) / 1000 for percent in (50, 95))
    print(f"  p50 {p50_kb:.0f} KB, p95 {p95_kb:.0f} KB over {len(page_sizes)} pages")


def script_sources(page: Path) -> set[str]:
    parser = ScriptSources()
    parser.feed(page.read_text(encoding="utf-8"))
    return parser.sources


def commit_time(checkout: Path) -> int:
    """When the checkout's commit was made, in seconds since 1970."""
    command = ["git", "-C", str(checkout), "show", "--no-patch", "--format=%ct", "HEAD"]
    return int(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


if __name__ == "__main__":
    main()
