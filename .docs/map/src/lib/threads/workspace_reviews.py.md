# `src/lib/threads/workspace_reviews.py`

Keeps every review round of a session's workspace, the agent's answer to its findings and a short summary of them

The factory keeps only a workspace's latest review, so each round is recorded here and shown to the user as a chain of review and fix.

Consumes:
- The factory's review of a workspace: verdict and findings as plain strings
- The cheap model, asked for a summary and per finding a problem and implication
- The table `workspace_reviews`
- The agent's fix report: per finding number fixed or rejected with a note

Provides:
- Rounds with findings split into severity, place and text, plus summary, problem and implications once written

Invariants:
- A fix report must name every finding of the latest ended round exactly once

State:
- Rounds, digests and fixes in PostgreSQL
- Digests of unrecorded reviews, running digest tasks and failure times in process memory

Facts:
- A finding is parsed back from `path:line severity: text`, the line format of the factory's workspace review runner; a string that does not match keeps severity and place empty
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
| [`ReviewFix`](#interface-ReviewFix) | class | ×2 | ×2 |  | `src/lib/threads/workspace_reviews.py:68-70` |
| [`FindingOutcome`](#interface-FindingOutcome) | class | ×1 | ×1 | What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words. | `src/lib/threads/workspace_reviews.py:60-65` |
| [`NoReviewToAnswer`](#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:47-48` |
| [`ReviewRound`](#interface-ReviewRound) | class | ×1 | ×1 | One review with the fix that followed it. | `src/lib/threads/workspace_reviews.py:73-91` |
| [`DIGEST_REQUEST`](#interface-DIGEST_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:41-44` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:37` |
| [`ReviewFinding`](#interface-ReviewFinding) | class | ×0 | ×0 | One finding. `place`: file with its line; `title`: the problem in a few words, None until the cheap model wrote it. | `src/lib/threads/workspace_reviews.py:51-57` |
| [`Severity`](#interface-Severity) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:38` |
| [`ensure_started`](#interface-ensure_started) | function | ×0 | ×0 | Record the running review as a round unless its start is recorded: its worker may have died in between. | `src/lib/threads/workspace_reviews.py:114-123` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:35` |
| [`record_end`](#interface-record_end) | function | ×0 | ×0 | The latest round ended with *review*, None when it broke off; nothing when its end is recorded already. | `src/lib/threads/workspace_reviews.py:126-134` |
| [`record_fix`](#interface-record_fix) | function | ×0 | ×0 | Store what the agent made of the latest round's findings; a second report replaces the first. | `src/lib/threads/workspace_reviews.py:137-153` |
| [`record_start`](#interface-record_start) | function | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:105-111` |
| [`shown_rounds`](#interface-shown_rounds) | function | ×0 | ×0 | The workspace's rounds, the oldest first; *latest* is the factory's, for a workspace without recorded ones. | `src/lib/threads/workspace_reviews.py:156-161` |

<a id="interface-ReviewFix"></a>

**`ReviewFix`** · `src/lib/threads/workspace_reviews.py:68-70` · class · ×2 files · ×2 uses

```python
class ReviewFix(BaseModel)
```

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `src/lib/threads/workspace_reviews.py:60-65` · class · ×1 files · ×1 uses

```python
class FindingOutcome(BaseModel)
```

What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words.

<a id="interface-NoReviewToAnswer"></a>

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:47-48` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

<a id="interface-ReviewRound"></a>

**`ReviewRound`** · `src/lib/threads/workspace_reviews.py:73-91` · class · ×1 files · ×1 uses

```python
class ReviewRound(BaseModel)
```

One review with the fix that followed it.

- `state`: `failed` when the review broke off
- `summary`: the review in one sentence; `is_summarizing` while the cheap model writes it
- `fix`: None until the agent reported it, for good when it never does
- Times are None for a review of before rounds were recorded

<a id="interface-DIGEST_REQUEST"></a>

**`DIGEST_REQUEST`** · `src/lib/threads/workspace_reviews.py:41-44` · constant · ×0 files · ×0 uses

```python
DIGEST_REQUEST
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/threads/workspace_reviews.py:37` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-ReviewFinding"></a>

**`ReviewFinding`** · `src/lib/threads/workspace_reviews.py:51-57` · class · ×0 files · ×0 uses

```python
class ReviewFinding(BaseModel)
```

One finding. `place`: file with its line; `title`: the problem in a few words, None until the cheap model wrote it.

<a id="interface-Severity"></a>

**`Severity`** · `src/lib/threads/workspace_reviews.py:38` · constant · ×0 files · ×0 uses

```python
Severity
```

<a id="interface-ensure_started"></a>

**`ensure_started`** · `src/lib/threads/workspace_reviews.py:114-123` · function · ×0 files · ×0 uses

```python
def ensure_started(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

Record the running review as a round unless its start is recorded: its worker may have died in between.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_reviews.py:35` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-record_end"></a>

**`record_end`** · `src/lib/threads/workspace_reviews.py:126-134` · function · ×0 files · ×0 uses

```python
def record_end(pool: ConnectionPool, workspace_id: str, review: WorkspaceReview | None) -> None
```

The latest round ended with *review*, None when it broke off; nothing when its end is recorded already.

<a id="interface-record_fix"></a>

**`record_fix`** · `src/lib/threads/workspace_reviews.py:137-153` · function · ×0 files · ×0 uses

```python
def record_fix(pool: ConnectionPool, workspace_id: str, fix: ReviewFix) -> None
```

Store what the agent made of the latest round's findings; a second report replaces the first.

<a id="interface-record_start"></a>

**`record_start`** · `src/lib/threads/workspace_reviews.py:105-111` · function · ×0 files · ×0 uses

```python
def record_start(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

<a id="interface-shown_rounds"></a>

**`shown_rounds`** · `src/lib/threads/workspace_reviews.py:156-161` · function · ×0 files · ×0 uses

```python
async def shown_rounds(pool: ConnectionPool, workspace_id: str, latest: WorkspaceReview | None) -> list[ReviewRound]
```

The workspace's rounds, the oldest first; *latest* is the factory's, for a workspace without recorded ones.
