# `packages/agent-factory/src/generated-answers.ts`

Generated types of the published factory answers that have a schema, and a limit clients check

`scripts/sync-factory-answers.sh` writes it from `answer-schemas.ts` and the agents' contracts, so clients get these shapes as plain types without the schema library. Clients and factory modules reach them through `answers.ts`, which re-exports the types.

Consumes:
- The `PUBLISHED_TYPES` list of `answer-schemas.ts`, at generation time
- The constants of `agents/contracts` that the generator's `PUBLISHED_CONSTANTS` list names, the maximum length of a commit title

Provides:
- The types of a review finding, an earlier finding and a ruling, of `reads` (the paths a receiver starts with), of the workspace answers and of the work graph of plans, waves and tasks
- The maximum length of a commit title, which `answers.ts` cannot import from the contracts

Invariants:
- Never edited by hand: change `answer-schemas.ts` (or the contracts it takes from) and rerun the script
- It imports nothing, so `answers.ts` type-checks in a client without the factory's dependencies

Facts:
- The set of work causes grows: for an unknown cause or `other`, the node's `why` says it
- A work node waiting for a folder has the cause `work_folder` but `waitingFor` `pi-slot`
- Fields marked absent in answers of older releases are optional and must be treated as such
- The `openapi` step of `factory/gates.sh` fails while this file lags behind the schemas

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imported by

- [`packages/agent-factory/src/answers.ts`](answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceView`](#interface-WorkspaceView) | type | ×9 | ×26 | The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. | `packages/agent-factory/src/generated-answers.ts:123-160` |
| [`WorkNode`](#interface-WorkNode) | type | ×6 | ×20 |  | `packages/agent-factory/src/generated-answers.ts:221-245` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | type | ×4 | ×5 | The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. | `packages/agent-factory/src/generated-answers.ts:163-166` |
| [`WorkCause`](#interface-WorkCause) | type | ×3 | ×6 | Why a node waits or is stuck. The set grows: for a cause a reader does not know, and for `other`, `why` says it.… | `packages/agent-factory/src/generated-answers.ts:200` |
| [`WorkGraph`](#interface-WorkGraph) | type | ×3 | ×3 |  | `packages/agent-factory/src/generated-answers.ts:247-249` |
| [`WorkLink`](#interface-WorkLink) | type | ×3 | ×8 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `packages/agent-factory/src/generated-answers.ts:206-210` |
| [`WorkspaceState`](#interface-WorkspaceState) | type | ×3 | ×5 |  | `packages/agent-factory/src/generated-answers.ts:55` |
| [`Severity`](#interface-Severity) | type | ×2 | ×5 | critical: breaks the task or the build. high: a real bug or a missed requirement. Only these reject. medium: everything… | `packages/agent-factory/src/generated-answers.ts:6` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | type | ×2 | ×4 | The answer of `workspaces.sync`. | `packages/agent-factory/src/generated-answers.ts:169-175` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/generated-answers.ts:3` |
| [`EarlierFinding`](#interface-EarlierFinding) | type | ×1 | ×1 |  | `packages/agent-factory/src/generated-answers.ts:27-34` |
| [`Finding`](#interface-Finding) | type | ×1 | ×1 | A review finding as the factory holds it. | `packages/agent-factory/src/generated-answers.ts:9-25` |
| [`FindingRuling`](#interface-FindingRuling) | type | ×1 | ×1 |  | `packages/agent-factory/src/generated-answers.ts:36-43` |
| [`Reads`](#interface-Reads) | type | ×1 | ×2 | What the receiver should know beside what it changes: the map views it starts with. Each path once, none blank; a path… | `packages/agent-factory/src/generated-answers.ts:53` |
| [`WorkAction`](#interface-WorkAction) | type | ×1 | ×1 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `packages/agent-factory/src/generated-answers.ts:213` |
| [`WorkspaceActionName`](#interface-WorkspaceActionName) | type | ×1 | ×2 |  | `packages/agent-factory/src/generated-answers.ts:57` |
| [`WorkspaceReviewDone`](#interface-WorkspaceReviewDone) | type | ×1 | ×1 |  | `packages/agent-factory/src/generated-answers.ts:88-102` |
| [`ReadEntry`](#interface-ReadEntry) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:45-50` |
| [`WorkKind`](#interface-WorkKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:177` |
| [`WorkProgress`](#interface-WorkProgress) | type | ×0 | ×0 | Parts finished of parts known. | `packages/agent-factory/src/generated-answers.ts:216-219` |
| [`WorkState`](#interface-WorkState) | type | ×0 | ×0 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `packages/agent-factory/src/generated-answers.ts:188` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:59-66` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | type | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `packages/agent-factory/src/generated-answers.ts:105-108` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | type | ×0 | ×0 | The full gates on the landed commit. | `packages/agent-factory/src/generated-answers.ts:111-120` |
| [`WorkspaceLandFailure`](#interface-WorkspaceLandFailure) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:75-80` |
| [`WorkspaceLanded`](#interface-WorkspaceLanded) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:68-73` |
| [`WorkspaceReviewRunning`](#interface-WorkspaceReviewRunning) | type | ×0 | ×0 |  | `packages/agent-factory/src/generated-answers.ts:82-86` |

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `packages/agent-factory/src/generated-answers.ts:123-160` · type · ×9 files · ×26 uses

```ts
export type WorkspaceView
```

The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`.

<a id="interface-WorkNode"></a>

**`WorkNode`** · `packages/agent-factory/src/generated-answers.ts:221-245` · type · ×6 files · ×20 uses

```ts
export type WorkNode
```

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `packages/agent-factory/src/generated-answers.ts:163-166` · type · ×4 files · ×5 uses

```ts
export type WorkspacesListAnswer
```

The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s.

<a id="interface-WorkCause"></a>

**`WorkCause`** · `packages/agent-factory/src/generated-answers.ts:200` · type · ×3 files · ×6 uses

```ts
export type WorkCause
```

Why a node waits or is stuck. The set grows: for a cause a reader does not know, and for `other`, `why` says it.
dependency: it waits for what goes on by itself. dependency_stuck: something it waits for is stuck or blocked.
dependency_lost: something it waits for was cancelled, deleted or is gone; named before a stuck one, that before any other.
gate_proof, cores, work_folder: what `waitingFor` names. start_pending: nothing holds it back, its start is still to come.
runner_ended: its process died. child_stuck: waves or tasks under it stand still.
child_cancelled: no wave of the plan is open, and a specification has only cancelled ones.
architect_failed: the plan's architect failed or was cut off too often. repository_missing: the folder of a repository still to land is gone.
rejected: the wave's fix tasks are used up without an approval. The others name why a wave or task is blocked.

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `packages/agent-factory/src/generated-answers.ts:247-249` · type · ×3 files · ×3 uses

```ts
export type WorkGraph
```

<a id="interface-WorkLink"></a>

**`WorkLink`** · `packages/agent-factory/src/generated-answers.ts:206-210` · type · ×3 files · ×8 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `packages/agent-factory/src/generated-answers.ts:55` · type · ×3 files · ×5 uses

```ts
export type WorkspaceState
```

<a id="interface-Severity"></a>

**`Severity`** · `packages/agent-factory/src/generated-answers.ts:6` · type · ×2 files · ×5 uses

```ts
export type Severity
```

critical: breaks the task or the build. high: a real bug or a missed requirement. Only these reject. medium: everything else; stored, it never rejects

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `packages/agent-factory/src/generated-answers.ts:169-175` · type · ×2 files · ×4 uses

```ts
export type WorkspaceSync
```

The answer of `workspaces.sync`.

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/generated-answers.ts:3` · constant · ×1 files · ×2 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

<a id="interface-EarlierFinding"></a>

**`EarlierFinding`** · `packages/agent-factory/src/generated-answers.ts:27-34` · type · ×1 files · ×1 uses

```ts
export type EarlierFinding
```

<a id="interface-Finding"></a>

**`Finding`** · `packages/agent-factory/src/generated-answers.ts:9-25` · type · ×1 files · ×1 uses

```ts
export type Finding
```

A review finding as the factory holds it.

<a id="interface-FindingRuling"></a>

**`FindingRuling`** · `packages/agent-factory/src/generated-answers.ts:36-43` · type · ×1 files · ×1 uses

```ts
export type FindingRuling
```

<a id="interface-Reads"></a>

**`Reads`** · `packages/agent-factory/src/generated-answers.ts:53` · type · ×1 files · ×2 uses

```ts
export type Reads
```

What the receiver should know beside what it changes: the map views it starts with. Each path once, none blank; a path that does not exist yet is accepted and counts as new

<a id="interface-WorkAction"></a>

**`WorkAction`** · `packages/agent-factory/src/generated-answers.ts:213` · type · ×1 files · ×1 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

<a id="interface-WorkspaceActionName"></a>

**`WorkspaceActionName`** · `packages/agent-factory/src/generated-answers.ts:57` · type · ×1 files · ×2 uses

```ts
export type WorkspaceActionName
```

<a id="interface-WorkspaceReviewDone"></a>

**`WorkspaceReviewDone`** · `packages/agent-factory/src/generated-answers.ts:88-102` · type · ×1 files · ×1 uses

```ts
export type WorkspaceReviewDone
```

<a id="interface-ReadEntry"></a>

**`ReadEntry`** · `packages/agent-factory/src/generated-answers.ts:45-50` · type · ×0 files · ×0 uses

```ts
export type ReadEntry
```

<a id="interface-WorkKind"></a>

**`WorkKind`** · `packages/agent-factory/src/generated-answers.ts:177` · type · ×0 files · ×0 uses

```ts
export type WorkKind
```

<a id="interface-WorkProgress"></a>

**`WorkProgress`** · `packages/agent-factory/src/generated-answers.ts:216-219` · type · ×0 files · ×0 uses

```ts
export type WorkProgress
```

Parts finished of parts known.

<a id="interface-WorkState"></a>

**`WorkState`** · `packages/agent-factory/src/generated-answers.ts:188` · type · ×0 files · ×0 uses

```ts
export type WorkState
```

draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there. Also a started
wave whose tasks are done and which only its links keep from its review and merge.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled, deleted or stuck).

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `packages/agent-factory/src/generated-answers.ts:59-66` · type · ×0 files · ×0 uses

```ts
export type WorkspaceConflict
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `packages/agent-factory/src/generated-answers.ts:105-108` · type · ×0 files · ×0 uses

```ts
export type WorkspaceFixTask
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `packages/agent-factory/src/generated-answers.ts:111-120` · type · ×0 files · ×0 uses

```ts
export type WorkspaceFullRun
```

The full gates on the landed commit.

<a id="interface-WorkspaceLandFailure"></a>

**`WorkspaceLandFailure`** · `packages/agent-factory/src/generated-answers.ts:75-80` · type · ×0 files · ×0 uses

```ts
export type WorkspaceLandFailure
```

<a id="interface-WorkspaceLanded"></a>

**`WorkspaceLanded`** · `packages/agent-factory/src/generated-answers.ts:68-73` · type · ×0 files · ×0 uses

```ts
export type WorkspaceLanded
```

<a id="interface-WorkspaceReviewRunning"></a>

**`WorkspaceReviewRunning`** · `packages/agent-factory/src/generated-answers.ts:82-86` · type · ×0 files · ×0 uses

```ts
export type WorkspaceReviewRunning
```
