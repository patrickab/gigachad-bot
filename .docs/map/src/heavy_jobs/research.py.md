# `src/heavy_jobs/research.py`

Run GPT-Researcher once: `research.py <result file>`.

## Directory

- [`src/heavy_jobs/`](../heavy_jobs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResearchResult`](#interface-ResearchResult) | class | ×0 | ×0 |  | `src/heavy_jobs/research.py:20-23` |
| [`collect_sources`](#interface-collect_sources) | function | ×0 | ×0 | List the URLs the report rests on, without duplicates. | `src/heavy_jobs/research.py:26-34` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/heavy_jobs/research.py:48-53` |
| [`run_research`](#interface-run_research) | function | ×0 | ×0 |  | `src/heavy_jobs/research.py:37-45` |

<a id="interface-ResearchResult"></a>

**`ResearchResult`** · `src/heavy_jobs/research.py:20-23` · class · ×0 files · ×0 uses

```python
class ResearchResult(TypedDict)
```

<a id="interface-collect_sources"></a>

**`collect_sources`** · `src/heavy_jobs/research.py:26-34` · function · ×0 files · ×0 uses

```python
def collect_sources(researcher: GPTResearcher) -> list[str]
```

List the URLs the report rests on, without duplicates.

Scraped pages are the source urls. A search hit with a snippet over 100 characters is used as it came (DuckDuckGo's
usually are) and lands only in the research sources.

<a id="interface-main"></a>

**`main`** · `src/heavy_jobs/research.py:48-53` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-run_research"></a>

**`run_research`** · `src/heavy_jobs/research.py:37-45` · function · ×0 files · ×0 uses

```python
async def run_research(query: str, report_type: str, config: dict[str, object]) -> ResearchResult
```
