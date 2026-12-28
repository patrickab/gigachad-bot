# `src/lib/threads/workspace_reviews.py`

Keeps every review round of a session's workspace, what became of its findings and their plain-language version

The factory's view of a workspace holds only its latest review, so each round is recorded here and shown to the user as a chain of review and fix. It also carries findings from one review to the next: the agent's answers, the reviewer's reasons for keeping one open and the user's rulings on disputed ones.

Consumes:
- The factory's review of a workspace: its verdict, findings with ids, what it said of earlier findings, failure and the git tree it judged
- `review_translations`, which has the cheap model translate the findings and reads its answer, new or stored
- The table `workspace_reviews`
- The agent's fix report: per finding id fixed, rejected or left open with a reason, and the user's rulings

Provides:
- Rounds with their findings in the reviewer's order, each with the agent's answer, why it was kept open, whether it waits for the user's decision and the ruling, plus summary, problem and implications once translated
- What the next review is told: the latest judged round's findings with answers and rulings, and every finding the user waived
- A refusal (`DisputeUndecided`) of that while a rejecting finding the agent rejected was kept open by the reviewer and the user has not ruled
- A stored round's findings and the agent's answers by finding id, older row shapes included, also for the performance records' factory export (`perf/factory_export.py`)

Invariants:
- A fix report must answer every finding of the latest round that has a verdict exactly once, and rules on each at most once
- A later fix report replaces the answers; an earlier ruling stays unless the report rules on the same finding

State:
- Rounds, translations, fixes, the reviewer's words on earlier findings and the user's rulings in PostgreSQL; older rounds hold a `digest` in place of a translation
- Translations of unrecorded reviews, running translation tasks and failure times in process memory

Facts:
- Older rounds hold answers by finding number from 1, not by id; they are still read
- A dispute needs two judged rounds: the rejection in the one before the latest, the refusal to settle it in the latest
- `shown_rounds` never waits for a translation: a call for a round with findings and none yet starts one, a later call carries it
- A translation is tied to findings by their id; a finding it does not translate is shown as the reviewer wrote it
- A finding carried over from an earlier round is translated without code, since its line was named in an earlier tree
- An older digest is keyed by finding number and read as a translation; one with titles only is translated anew
- A failed translation is started again only by a call 300 s later or more
- A round without a verdict is `running` while it is the last one and not ended, else `failed`
- A workspace without recorded rounds shows the factory's latest review as its only round; its translation is not stored
- The reviewed tree is stored when a round ends, for the translation to read code from

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/generated_models.py`](../factory_client/generated_models.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/review_translations.py`](review_translations.py.md)

## Imported by

- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FixReport`](#interface-FixReport) | class | ×2 | ×2 | The agent's answers to all findings of a round, and what the user decided on any of them. | `src/lib/threads/workspace_reviews.py:75-80` |
| [`DisputeUndecided`](#interface-DisputeUndecided) | class | ×1 | ×1 | The user has not decided yet on rejections the reviewer did not accept; the message names their findings. | `src/lib/threads/workspace_reviews.py:47-54` |
| [`NoReviewToAnswer`](#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:43-44` |
| [`ReviewRound`](#interface-ReviewRound) | class | ×1 | ×1 | One review with the fix that followed it. | `src/lib/threads/workspace_reviews.py:89-108` |
| [`finding_answers`](#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:282-299` |
| [`stored_findings`](#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:268-275` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:40` |
| [`ReviewFinding`](#interface-ReviewFinding) | class | ×0 | ×0 | One finding and what became of it. | `src/lib/threads/workspace_reviews.py:57-72` |
| [`ReviewFix`](#interface-ReviewFix) | class | ×0 | ×0 | What the agent made of a round's findings as a whole; its answers stand with the findings. | `src/lib/threads/workspace_reviews.py:83-86` |
| [`disputed_ids`](#interface-disputed_ids) | function | ×0 | ×0 | The findings of the latest judged round the user has to decide on. | `src/lib/threads/workspace_reviews.py:219-221` |
| [`ensure_started`](#interface-ensure_started) | function | ×0 | ×0 | Record the running review as a round unless its start is recorded already. | `src/lib/threads/workspace_reviews.py:127-136` |
| [`findings_to_settle`](#interface-findings_to_settle) | function | ×0 | ×0 | What the workspace's next review is told: the latest judged round's findings, and every one the user waived. | `src/lib/threads/workspace_reviews.py:191-216` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:38` |
| [`record_end`](#interface-record_end) | function | ×0 | ×0 | Record how the latest round ended, None when it broke off; a recorded end stays. | `src/lib/threads/workspace_reviews.py:139-152` |
| [`record_fix`](#interface-record_fix) | function | ×0 | ×0 | Store the agent's answers to the latest judged round and the user's rulings on it. | `src/lib/threads/workspace_reviews.py:155-177` |
| [`record_start`](#interface-record_start) | function | ×0 | ×0 |  | `src/lib/threads/workspace_reviews.py:118-124` |
| [`shown_rounds`](#interface-shown_rounds) | function | ×0 | ×0 | The workspace's rounds, the oldest first, or *latest* as the only one where none was recorded. | `src/lib/threads/workspace_reviews.py:224-235` |

<a id="interface-FixReport"></a>

**`FixReport`** · `src/lib/threads/workspace_reviews.py:75-80` · class · ×2 files · ×2 uses

```python
class FixReport(BaseModel)
```

The agent's answers to all findings of a round, and what the user decided on any of them.

<a id="interface-DisputeUndecided"></a>

**`DisputeUndecided`** · `src/lib/threads/workspace_reviews.py:47-54` · class · ×1 files · ×1 uses

```python
class DisputeUndecided(Exception)
```

The user has not decided yet on rejections the reviewer did not accept; the message names their findings.

<a id="interface-NoReviewToAnswer"></a>

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:43-44` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

<a id="interface-ReviewRound"></a>

**`ReviewRound`** · `src/lib/threads/workspace_reviews.py:89-108` · class · ×1 files · ×1 uses

```python
class ReviewRound(BaseModel)
```

One review with the fix that followed it.

- `state`: `failed` when the review judged nothing; `failure` says why, None when it broke off without a reason
- `summary`: the review in one sentence; `is_summarizing` while it is being written
- `fix`: None until the agent reported it, for good when it never does
- `started_at`, `ended_at`: None for a review from before rounds were recorded

<a id="interface-finding_answers"></a>

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:282-299` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

<a id="interface-stored_findings"></a>

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:268-275` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/threads/workspace_reviews.py:40` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-ReviewFinding"></a>

**`ReviewFinding`** · `src/lib/threads/workspace_reviews.py:57-72` · class · ×0 files · ×0 uses

```python
class ReviewFinding(WorkspaceFinding)
```

One finding and what became of it.

- `problem` and `implications`: it in short, None and empty until that is written
- `answer`: the agent's with its reason as `note`, None until it answered
- `kept_open_because`: the reviewer's reason for one carried over from an earlier round, None for a new one
- `is_disputed`: it waits for the user's decision, which is `ruling` then

<a id="interface-ReviewFix"></a>

**`ReviewFix`** · `src/lib/threads/workspace_reviews.py:83-86` · class · ×0 files · ×0 uses

```python
class ReviewFix(BaseModel)
```

What the agent made of a round's findings as a whole; its answers stand with the findings.

<a id="interface-disputed_ids"></a>

**`disputed_ids`** · `src/lib/threads/workspace_reviews.py:219-221` · function · ×0 files · ×0 uses

```python
def disputed_ids(pool: ConnectionPool, workspace_id: str) -> list[str]
```

The findings of the latest judged round the user has to decide on.

<a id="interface-ensure_started"></a>

**`ensure_started`** · `src/lib/threads/workspace_reviews.py:127-136` · function · ×0 files · ×0 uses

```python
def ensure_started(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

Record the running review as a round unless its start is recorded already.

<a id="interface-findings_to_settle"></a>

**`findings_to_settle`** · `src/lib/threads/workspace_reviews.py:191-216` · function · ×0 files · ×0 uses

```python
def findings_to_settle(pool: ConnectionPool, workspace_id: str) -> list[FindingToSettle]
```

What the workspace's next review is told: the latest judged round's findings, and every one the user waived.

`DisputeUndecided` while the user has to decide on one.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_reviews.py:38` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-record_end"></a>

**`record_end`** · `src/lib/threads/workspace_reviews.py:139-152` · function · ×0 files · ×0 uses

```python
def record_end(pool: ConnectionPool, workspace_id: str, review: WorkspaceReview | None) -> None
```

Record how the latest round ended, None when it broke off; a recorded end stays.

<a id="interface-record_fix"></a>

**`record_fix`** · `src/lib/threads/workspace_reviews.py:155-177` · function · ×0 files · ×0 uses

```python
def record_fix(pool: ConnectionPool, workspace_id: str, report: FixReport) -> None
```

Store the agent's answers to the latest judged round and the user's rulings on it.

A second report replaces the answers; an earlier ruling stays unless it rules on the same finding.

<a id="interface-record_start"></a>

**`record_start`** · `src/lib/threads/workspace_reviews.py:118-124` · function · ×0 files · ×0 uses

```python
def record_start(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None
```

<a id="interface-shown_rounds"></a>

**`shown_rounds`** · `src/lib/threads/workspace_reviews.py:224-235` · function · ×0 files · ×0 uses

```python
async def shown_rounds(
    pool: ConnectionPool, workspace_id: str, repository: Path, latest: WorkspaceReview | None
) -> list[ReviewRound]
```

The workspace's rounds, the oldest first, or *latest* as the only one where none was recorded.

Never waits for a missing translation: it is written in the background from the code in *repository*, and a later
call carries it.
