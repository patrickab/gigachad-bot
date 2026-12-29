# `src/lib/factory_client/generated_models.py`

Generated Python models of what the agent factory answers and its agents hand over.

The backend validates factory answers against these, such as workspaces, their reviews and landings, task locations, decisions and review findings. They are generated from the TypeScript schemas so that no model is written twice.

Consumes:
- `packages/agent-factory/src/answer-schemas.ts` and `agents/contracts/index.ts`, through `scripts/sync-factory-answers.sh`
- `AnswerModel` from the foundation's upstream client as the base of every model

Provides:
- Typed models of factory answers for backend routes, preview cleanup and thread handling

Invariants:
- Never edited by hand: change the schema and rerun `scripts/sync-factory-answers.sh`

Facts:
- Many fields default to None because an older factory release leaves them out of its answer
- `failing_scenario`, `is_settled` and `must_fix` carry explicit aliases that keep them in snake_case on the wire

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](mounted_repositories.py.md)
- [`src/lib/factory_client/plan_starts.py`](plan_starts.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/decisions.py`](../threads/decisions.py.md)
- [`src/lib/threads/review_translations.py`](../threads/review_translations.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)
- [`src/lib/threads/workspace_reviews.py`](../threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RecordedConflict`](#interface-RecordedConflict) | class | ×3 | ×5 |  | `src/lib/factory_client/generated_models.py:28-34` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | class | ×3 | ×5 | The branches a workspace can fork from and land on; `current` is the one it takes when none is named. | `src/lib/factory_client/generated_models.py:16-22` |
| [`FindingAnswer`](#interface-FindingAnswer) | class | ×2 | ×5 |  | `src/lib/factory_client/generated_models.py:284-290` |
| [`FindingRuling`](#interface-FindingRuling) | class | ×2 | ×2 |  | `src/lib/factory_client/generated_models.py:300-306` |
| [`FindingToSettle`](#interface-FindingToSettle) | class | ×2 | ×5 | One earlier finding as a review is given it. | `src/lib/factory_client/generated_models.py:309-319` |
| [`FindingTranslation`](#interface-FindingTranslation) | class | ×2 | ×6 |  | `src/lib/factory_client/generated_models.py:331-335` |
| [`GateProgress`](#interface-GateProgress) | class | ×2 | ×3 | How far the gates of a landing or full run are. | `src/lib/factory_client/generated_models.py:191-206` |
| [`RegisteredRepositories`](#interface-RegisteredRepositories) | class | ×2 | ×2 |  | `src/lib/factory_client/generated_models.py:209-211` |
| [`Workspace`](#interface-Workspace) | class | ×2 | ×17 | A workspace as the factory reports it, without what only its other clients read. | `src/lib/factory_client/generated_models.py:148-171` |
| [`WorkspaceBase`](#interface-WorkspaceBase) | class | ×2 | ×2 | What a workspace of the factory and one shown in the browser have in common. | `src/lib/factory_client/generated_models.py:126-145` |
| [`DuePlans`](#interface-DuePlans) | class | ×1 | ×1 | The answer of `plans.start` when no plan is named. | `src/lib/factory_client/generated_models.py:221-224` |
| [`EarlierFinding`](#interface-EarlierFinding) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:81-87` |
| [`Finding`](#interface-Finding) | class | ×1 | ×1 | A review finding as the factory holds it. | `src/lib/factory_client/generated_models.py:61-78` |
| [`ListedDecision`](#interface-ListedDecision) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:274-277` |
| [`ListedDecisions`](#interface-ListedDecisions) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:280-281` |
| [`ListedTasks`](#interface-ListedTasks) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:231-232` |
| [`RemovedTask`](#interface-RemovedTask) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:258-260` |
| [`Ruling`](#interface-Ruling) | class | ×1 | ×3 |  | `src/lib/factory_client/generated_models.py:293-297` |
| [`Severity`](#interface-Severity) | constant | ×1 | ×5 |  | `src/lib/factory_client/generated_models.py:58` |
| [`TaskDiffBase`](#interface-TaskDiffBase) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:253-255` |
| [`TaskLocation`](#interface-TaskLocation) | class | ×1 | ×2 | Where a task's code is, of the answer of `tasks.get`. | `src/lib/factory_client/generated_models.py:240-250` |
| [`TranslatedFinding`](#interface-TranslatedFinding) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:322-328` |
| [`WorkspaceLandFailure`](#interface-WorkspaceLandFailure) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:44-48` |
| [`WorkspaceLanded`](#interface-WorkspaceLanded) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:37-41` |
| [`WorkspaceReviewDone`](#interface-WorkspaceReviewDone) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:90-103` |
| [`WorkspaceReviewRunning`](#interface-WorkspaceReviewRunning) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:51-54` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×1 | ×4 |  | `src/lib/factory_client/generated_models.py:25` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:178-179` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:174-175` |
| [`DecisionCard`](#interface-DecisionCard) | class | ×0 | ×0 |  | `src/lib/factory_client/generated_models.py:263-266` |
| [`DecisionOnBehalf`](#interface-DecisionOnBehalf) | class | ×0 | ×0 |  | `src/lib/factory_client/generated_models.py:269-271` |
| [`DuePlan`](#interface-DuePlan) | class | ×0 | ×0 |  | `src/lib/factory_client/generated_models.py:214-218` |
| [`GateTests`](#interface-GateTests) | class | ×0 | ×0 | What the running gate did of its tests. | `src/lib/factory_client/generated_models.py:182-188` |
| [`ListedTask`](#interface-ListedTask) | class | ×0 | ×0 |  | `src/lib/factory_client/generated_models.py:227-228` |
| [`TaskBranchSettings`](#interface-TaskBranchSettings) | class | ×0 | ×0 |  | `src/lib/factory_client/generated_models.py:235-237` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/factory_client/generated_models.py:106-110` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/factory_client/generated_models.py:113-123` |

<a id="interface-RecordedConflict"></a>

**`RecordedConflict`** · `src/lib/factory_client/generated_models.py:28-34` · class · ×3 files · ×5 uses

```python
class RecordedConflict(AnswerModel)
```

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/factory_client/generated_models.py:16-22` · class · ×3 files · ×5 uses

```python
class WorkspaceTargets(AnswerModel)
```

The branches a workspace can fork from and land on; `current` is the one it takes when none is named.

<a id="interface-FindingAnswer"></a>

**`FindingAnswer`** · `src/lib/factory_client/generated_models.py:284-290` · class · ×2 files · ×5 uses

```python
class FindingAnswer(AnswerModel)
```

<a id="interface-FindingRuling"></a>

**`FindingRuling`** · `src/lib/factory_client/generated_models.py:300-306` · class · ×2 files · ×2 uses

```python
class FindingRuling(AnswerModel)
```

<a id="interface-FindingToSettle"></a>

**`FindingToSettle`** · `src/lib/factory_client/generated_models.py:309-319` · class · ×2 files · ×5 uses

```python
class FindingToSettle(AnswerModel)
```

One earlier finding as a review is given it.

<a id="interface-FindingTranslation"></a>

**`FindingTranslation`** · `src/lib/factory_client/generated_models.py:331-335` · class · ×2 files · ×6 uses

```python
class FindingTranslation(AnswerModel)
```

<a id="interface-GateProgress"></a>

**`GateProgress`** · `src/lib/factory_client/generated_models.py:191-206` · class · ×2 files · ×3 uses

```python
class GateProgress(AnswerModel)
```

How far the gates of a landing or full run are.

<a id="interface-RegisteredRepositories"></a>

**`RegisteredRepositories`** · `src/lib/factory_client/generated_models.py:209-211` · class · ×2 files · ×2 uses

```python
class RegisteredRepositories(AnswerModel)
```

<a id="interface-Workspace"></a>

**`Workspace`** · `src/lib/factory_client/generated_models.py:148-171` · class · ×2 files · ×17 uses

```python
class Workspace(AnswerModel)
```

A workspace as the factory reports it, without what only its other clients read.

<a id="interface-WorkspaceBase"></a>

**`WorkspaceBase`** · `src/lib/factory_client/generated_models.py:126-145` · class · ×2 files · ×2 uses

```python
class WorkspaceBase(AnswerModel)
```

What a workspace of the factory and one shown in the browser have in common.

<a id="interface-DuePlans"></a>

**`DuePlans`** · `src/lib/factory_client/generated_models.py:221-224` · class · ×1 files · ×1 uses

```python
class DuePlans(AnswerModel)
```

The answer of `plans.start` when no plan is named.

<a id="interface-EarlierFinding"></a>

**`EarlierFinding`** · `src/lib/factory_client/generated_models.py:81-87` · class · ×1 files · ×1 uses

```python
class EarlierFinding(AnswerModel)
```

<a id="interface-Finding"></a>

**`Finding`** · `src/lib/factory_client/generated_models.py:61-78` · class · ×1 files · ×1 uses

```python
class Finding(AnswerModel)
```

A review finding as the factory holds it.

<a id="interface-ListedDecision"></a>

**`ListedDecision`** · `src/lib/factory_client/generated_models.py:274-277` · class · ×1 files · ×1 uses

```python
class ListedDecision(AnswerModel)
```

<a id="interface-ListedDecisions"></a>

**`ListedDecisions`** · `src/lib/factory_client/generated_models.py:280-281` · class · ×1 files · ×1 uses

```python
class ListedDecisions(AnswerModel)
```

<a id="interface-ListedTasks"></a>

**`ListedTasks`** · `src/lib/factory_client/generated_models.py:231-232` · class · ×1 files · ×1 uses

```python
class ListedTasks(AnswerModel)
```

<a id="interface-RemovedTask"></a>

**`RemovedTask`** · `src/lib/factory_client/generated_models.py:258-260` · class · ×1 files · ×1 uses

```python
class RemovedTask(AnswerModel)
```

<a id="interface-Ruling"></a>

**`Ruling`** · `src/lib/factory_client/generated_models.py:293-297` · class · ×1 files · ×3 uses

```python
class Ruling(AnswerModel)
```

<a id="interface-Severity"></a>

**`Severity`** · `src/lib/factory_client/generated_models.py:58` · constant · ×1 files · ×5 uses

```python
Severity
```

<a id="interface-TaskDiffBase"></a>

**`TaskDiffBase`** · `src/lib/factory_client/generated_models.py:253-255` · class · ×1 files · ×1 uses

```python
class TaskDiffBase(AnswerModel)
```

<a id="interface-TaskLocation"></a>

**`TaskLocation`** · `src/lib/factory_client/generated_models.py:240-250` · class · ×1 files · ×2 uses

```python
class TaskLocation(AnswerModel)
```

Where a task's code is, of the answer of `tasks.get`.

<a id="interface-TranslatedFinding"></a>

**`TranslatedFinding`** · `src/lib/factory_client/generated_models.py:322-328` · class · ×1 files · ×1 uses

```python
class TranslatedFinding(AnswerModel)
```

<a id="interface-WorkspaceLandFailure"></a>

**`WorkspaceLandFailure`** · `src/lib/factory_client/generated_models.py:44-48` · class · ×1 files · ×1 uses

```python
class WorkspaceLandFailure(AnswerModel)
```

<a id="interface-WorkspaceLanded"></a>

**`WorkspaceLanded`** · `src/lib/factory_client/generated_models.py:37-41` · class · ×1 files · ×1 uses

```python
class WorkspaceLanded(AnswerModel)
```

<a id="interface-WorkspaceReviewDone"></a>

**`WorkspaceReviewDone`** · `src/lib/factory_client/generated_models.py:90-103` · class · ×1 files · ×1 uses

```python
class WorkspaceReviewDone(AnswerModel)
```

<a id="interface-WorkspaceReviewRunning"></a>

**`WorkspaceReviewRunning`** · `src/lib/factory_client/generated_models.py:51-54` · class · ×1 files · ×1 uses

```python
class WorkspaceReviewRunning(AnswerModel)
```

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/factory_client/generated_models.py:25` · constant · ×1 files · ×4 uses

```python
WorkspaceState
```

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `src/lib/factory_client/generated_models.py:178-179` · class · ×1 files · ×1 uses

```python
class WorkspaceSync(AnswerModel)
```

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `src/lib/factory_client/generated_models.py:174-175` · class · ×1 files · ×1 uses

```python
class WorkspacesListAnswer(AnswerModel)
```

<a id="interface-DecisionCard"></a>

**`DecisionCard`** · `src/lib/factory_client/generated_models.py:263-266` · class · ×0 files · ×0 uses

```python
class DecisionCard(AnswerModel)
```

<a id="interface-DecisionOnBehalf"></a>

**`DecisionOnBehalf`** · `src/lib/factory_client/generated_models.py:269-271` · class · ×0 files · ×0 uses

```python
class DecisionOnBehalf(AnswerModel)
```

<a id="interface-DuePlan"></a>

**`DuePlan`** · `src/lib/factory_client/generated_models.py:214-218` · class · ×0 files · ×0 uses

```python
class DuePlan(AnswerModel)
```

<a id="interface-GateTests"></a>

**`GateTests`** · `src/lib/factory_client/generated_models.py:182-188` · class · ×0 files · ×0 uses

```python
class GateTests(AnswerModel)
```

What the running gate did of its tests.

<a id="interface-ListedTask"></a>

**`ListedTask`** · `src/lib/factory_client/generated_models.py:227-228` · class · ×0 files · ×0 uses

```python
class ListedTask(AnswerModel)
```

<a id="interface-TaskBranchSettings"></a>

**`TaskBranchSettings`** · `src/lib/factory_client/generated_models.py:235-237` · class · ×0 files · ×0 uses

```python
class TaskBranchSettings(AnswerModel)
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/factory_client/generated_models.py:106-110` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(AnswerModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/factory_client/generated_models.py:113-123` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(AnswerModel)
```

The full gates on the landed commit.
