# `perf/review_records.py`

Declares the lasting tables of code reviews and their translations, and tells what became of each finding.

Reviews by the factory and of workspaces are kept so they can be judged and run again. The export command fills the tables and factory analysis reads them.

Consumes:
- The table storage of the factory records and the columns of its reviews table
- The fields of the factory's `ReviewFindingRow` and `ReviewTextRow` (packages/agent-factory/src/answers.ts)

Provides:
- Tables for workspace reviews, findings, review texts, workspace rounds and translations
- Per finding the last answer, settlement, ruling and point state, joined from wave and workspace sources

Invariants:
- A workspace round is named by workspace, number and start: a deleted round frees its number
- Serving processes must not import it: polars costs memory and start time

Facts:
- Review texts are split by day, so frequent exports do not rewrite every stored prompt and patch
- Outcomes of workspace findings come from the app's database rounds; the factory leaves them null

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/factory_records.py`](factory_records.py.md)

## Imported by

- [`perf/factory_export.py`](factory_export.py.md)
- [`skills/analyze-factory/frames.py`](../skills/analyze-factory/frames.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WORKSPACE_REVIEWS`](#interface-WORKSPACE_REVIEWS) | constant | ×2 | ×5 |  | `perf/review_records.py:14-24` |
| [`REVIEW_FINDINGS`](#interface-REVIEW_FINDINGS) | constant | ×1 | ×3 |  | `perf/review_records.py:26-46` |
| [`REVIEW_TEXTS`](#interface-REVIEW_TEXTS) | constant | ×1 | ×3 |  | `perf/review_records.py:47-64` |
| [`TRANSLATIONS`](#interface-TRANSLATIONS) | constant | ×1 | ×3 |  | `perf/review_records.py:87-106` |
| [`WORKSPACE_ROUNDS`](#interface-WORKSPACE_ROUNDS) | constant | ×1 | ×3 |  | `perf/review_records.py:68-86` |
| [`finding_outcomes`](#interface-finding_outcomes) | function | ×1 | ×1 | Tell for each row of `REVIEW_FINDINGS` what was last said of it; what nobody said is null. | `perf/review_records.py:109-146` |
| [`COLUMNS_OF_WAVE_REVIEWS_ONLY`](#interface-COLUMNS_OF_WAVE_REVIEWS_ONLY) | constant | ×0 | ×0 |  | `perf/review_records.py:13` |
| [`ROUND_KEY`](#interface-ROUND_KEY) | constant | ×0 | ×0 |  | `perf/review_records.py:66` |

<a id="interface-WORKSPACE_REVIEWS"></a>

**`WORKSPACE_REVIEWS`** · `perf/review_records.py:14-24` · constant · ×2 files · ×5 uses

```python
WORKSPACE_REVIEWS
```

<a id="interface-REVIEW_FINDINGS"></a>

**`REVIEW_FINDINGS`** · `perf/review_records.py:26-46` · constant · ×1 files · ×3 uses

```python
REVIEW_FINDINGS
```

<a id="interface-REVIEW_TEXTS"></a>

**`REVIEW_TEXTS`** · `perf/review_records.py:47-64` · constant · ×1 files · ×3 uses

```python
REVIEW_TEXTS
```

<a id="interface-TRANSLATIONS"></a>

**`TRANSLATIONS`** · `perf/review_records.py:87-106` · constant · ×1 files · ×3 uses

```python
TRANSLATIONS
```

<a id="interface-WORKSPACE_ROUNDS"></a>

**`WORKSPACE_ROUNDS`** · `perf/review_records.py:68-86` · constant · ×1 files · ×3 uses

```python
WORKSPACE_ROUNDS
```

<a id="interface-finding_outcomes"></a>

**`finding_outcomes`** · `perf/review_records.py:109-146` · function · ×1 files · ×1 uses

```python
def finding_outcomes() -> pl.LazyFrame
```

Tell for each row of `REVIEW_FINDINGS` what was last said of it; what nobody said is null.

- `workspace`: null for a finding of a wave's review
- `answer`, `answerReason`: of who had to fix it
- `isSettled`: whether the last reviewer asked about it closed it
- `mustFix`: the ruling of the wave's orchestrator or of the workspace's user
- `pointState`: of a medium finding on its plan's list of points

<a id="interface-COLUMNS_OF_WAVE_REVIEWS_ONLY"></a>

**`COLUMNS_OF_WAVE_REVIEWS_ONLY`** · `perf/review_records.py:13` · constant · ×0 files · ×0 uses

```python
COLUMNS_OF_WAVE_REVIEWS_ONLY
```

<a id="interface-ROUND_KEY"></a>

**`ROUND_KEY`** · `perf/review_records.py:66` · constant · ×0 files · ×0 uses

```python
ROUND_KEY
```
