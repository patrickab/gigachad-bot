# `src/lib/threads/workspace_reviews.py`

Keeps every review round of a session's workspace, the agent's answer to its findings and a short summary of them

The factory keeps only a workspace's latest review, so each round is recorded here and shown to the user as a chain of review and fix.

Consumes:
- The factory's review of a workspace: its verdict and its findings as lines of text
- The cheap model, asked for a summary and per finding a problem and implication
- The table `workspace_reviews`
- The agent's fix report: per finding number fixed or rejected with a note

Provides:
- Rounds with their findings, plus summary, problem and implications once written
- Findings numbered from 1 in the reviewer's order, the numbers a fix report uses

Invariants:
- A fix report must name every finding of the latest round that has a verdict exactly once

State:
- Rounds, digests and fixes in PostgreSQL
- Digests of unrecorded reviews, running digest tasks and failure times in process memory

Facts:
- A finding is split into place, severity and text only when it reads `path:line severity: text`, else it is shown as it is
- A round without a verdict is `running` while it is the last one and not ended, else `failed`
- The cheap model's prose is parsed by number and label lines; an answer without a summary or any problem is dropped and asked again after 300 s
- `shown_rounds` never waits for the digest

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewFix`](#interface-ReviewFix) | class | ×2 | ×2 |  | `src/lib/threads/workspace_reviews.py:78-80` |
| [`FindingOutcome`](#interface-FindingOutcome) | class | ×1 | ×1 | How the agent fixed the finding of this number, or why it rejected it; findings count from 1. | `src/lib/threads/workspace_reviews.py:70-75` |
| [`NoReviewToAnswer`](#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:56-57` |
| [`ReviewRound`](#interface-ReviewRound) | class | ×1 | ×1 | One review with the fix that followed it. | `src/lib/threads/workspace_reviews.py:83-101` |
| [`DIGEST_REQUEST`](#interface-DIGEST_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:35-53` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:28` |
| [`ReviewFinding`](#interface-ReviewFinding) | class | ×0 | ×0 | One finding; `problem` and `implications` are its `text` in short, None and empty until that is written. | `src/lib/threads/workspace_reviews.py:60-67` |
| [`Severity`](#interface-Severity) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:29` |
| [`ensure_started`](#interface-ensure_started) | function | ×0 | ×0 | Record the running review as a round unless its start is recorded already. | `src/lib/threads/workspace_reviews.py:131-140` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:26` |
| [`record_end`](#interface-record_end) | function | ×0 | ×0 | Record how the latest round ended, None when it broke off; a recorded end stays. | `src/lib/threads/workspace_reviews.py:143-151` |
| [`record_fix`](#interface-record_fix) | function | ×0 | ×0 | Store what the agent made of the latest review's findings, in place of an earlier report. | `src/lib/threads/workspace_reviews.py:154-173` |
| [`record_start`](#interface-record_start) | function | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:122-128` |
| [`shown_rounds`](#interface-shown_rounds) | function | ×0 | ×0 | The workspace's rounds, the oldest first, or *latest* as the only one where none was recorded. | `src/lib/threads/workspace_reviews.py:176-184` |

<a id="interface-ReviewFix"></a>

**`ReviewFix`** · `src/lib/threads/workspace_reviews.py:78-80` · class · ×2 files · ×2 uses

```python
class ReviewFix(BaseModel)
```

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `src/lib/threads/workspace_reviews.py:70-75` · class · ×1 files · ×1 uses

```python
class FindingOutcome(BaseModel)
```

How the agent fixed the finding of this number, or why it rejected it; findings count from 1.

<a id="interface-NoReviewToAnswer"></a>

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:56-57` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

<a id="interface-ReviewRound"></a>

**`ReviewRound`** · `src/lib/threads/workspace_reviews.py:83-101` · class · ×1 files · ×1 uses

```python
class ReviewRound(BaseModel)
```

One review with the fix that followed it.

- `state`: `failed` when the review broke off
- `summary`: the review in one sentence; `is_summarizing` while it is being written
- `fix`: None until the agent reported it
- `started_at`, `ended_at`: also None for a review from before rounds were recorded

<a id="interface-DIGEST_REQUEST"></a>

**`DIGEST_REQUEST`** · `src/lib/threads/workspace_reviews.py:35-53` · constant · ×0 files · ×0 uses

```python
DIGEST_REQUEST
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/threads/workspace_reviews.py:28` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-ReviewFinding"></a>

**`ReviewFinding`** · `src/lib/threads/workspace_reviews.py:60-67` · class · ×0 files · ×0 uses

```python
class ReviewFinding(BaseModel)
```

One finding; `problem` and `implications` are its `text` in short, None and empty until that is written.

<a id="interface-Severity"></a>

**`Severity`** · `src/lib/threads/workspace_reviews.py:29` · constant · ×0 files · ×0 uses

```python
Severity
```

<a id="interface-ensure_started"></a>

**`ensure_started`** · `src/lib/threads/workspace_reviews.py:131-140` · function · ×0 files · ×0 uses

```python
def ensure_started(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

Record the running review as a round unless its start is recorded already.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_reviews.py:26` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-record_end"></a>

**`record_end`** · `src/lib/threads/workspace_reviews.py:143-151` · function · ×0 files · ×0 uses

```python
def record_end(pool: ConnectionPool, workspace_id: str, review: WorkspaceReview | None) -> None
```

Record how the latest round ended, None when it broke off; a recorded end stays.

<a id="interface-record_fix"></a>

**`record_fix`** · `src/lib/threads/workspace_reviews.py:154-173` · function · ×0 files · ×0 uses

```python
def record_fix(pool: ConnectionPool, workspace_id: str, fix: ReviewFix) -> None
```

Store what the agent made of the latest review's findings, in place of an earlier report.

`NoReviewToAnswer` when there are none or *fix* does not name each of them once.

<a id="interface-record_start"></a>

**`record_start`** · `src/lib/threads/workspace_reviews.py:122-128` · function · ×0 files · ×0 uses

```python
def record_start(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

<a id="interface-shown_rounds"></a>

**`shown_rounds`** · `src/lib/threads/workspace_reviews.py:176-184` · function · ×0 files · ×0 uses

```python
async def shown_rounds(pool: ConnectionPool, workspace_id: str, latest: WorkspaceReview | None) -> list[ReviewRound]
```

The workspace's rounds, the oldest first, or *latest* as the only one where none was recorded.

Never waits for a missing summary: it is written in the background, and a later call carries it.
