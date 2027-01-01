# `src/frontend/lib/factory-answers/generated-answers.ts`

Generated copy of the factory's published types and limits that are derived from its schemas.

These are the published factory types that have a schema in the factory, so they are generated from it rather than written by hand. answers.ts builds on them and re-exports the types to the frontend.

Consumes:
- packages/agent-factory/src/generated-answers.ts, itself generated from answer-schemas.ts, copied by scripts/sync-factory-answers.sh

Provides:
- Types of review findings, what a later review says of earlier ones and an orchestrator's rulings on them
- The type of `reads`: the map views a receiver of work starts with, each a path with an optional full view
- Types of the workspaces.get, workspaces.list and workspaces.sync answers (a workspace is a long-lived branch and folder for an outside agent)
- Types of the work graph: plans, waves and tasks with their state, cause of waiting and dependency links
- The longest commit title the factory takes, as a runtime constant

Invariants:
- Never edit by hand: change the factory's answer-schemas.ts and rerun the sync script

Facts:
- Only critical and high findings reject; medium ones are stored
- The set of causes why a work node waits or is stuck grows: a reader falls back to the node's `why` text for an unknown one
- A workspace's `releasesAt` is always null and `lastActiveAt` equals `createdAt`; both stay because removing a path raises the answer's version, which an older client refuses

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imported by

- [`src/frontend/lib/factory-answers/answers.ts`](answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkGraph`](#interface-WorkGraph) | type | ×13 | ×19 |  | `src/frontend/lib/factory-answers/generated-answers.ts:248-250` |
| [`WorkNode`](#interface-WorkNode) | type | ×11 | ×57 |  | `src/frontend/lib/factory-answers/generated-answers.ts:222-246` |
| [`WorkspaceView`](#interface-WorkspaceView) | type | ×2 | ×2 | The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. | `src/frontend/lib/factory-answers/generated-answers.ts:124-161` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×2 |  | `src/frontend/lib/factory-answers/generated-answers.ts:4` |
| [`EarlierFinding`](#interface-EarlierFinding) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/generated-answers.ts:28-35` |
| [`Finding`](#interface-Finding) | type | ×1 | ×1 | A review finding as the factory holds it. | `src/frontend/lib/factory-answers/generated-answers.ts:10-26` |
| [`FindingRuling`](#interface-FindingRuling) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/generated-answers.ts:37-44` |
| [`Reads`](#interface-Reads) | type | ×1 | ×2 | What the receiver should know beside what it changes: the map views it starts with. Each path once, none blank; a path… | `src/frontend/lib/factory-answers/generated-answers.ts:54` |
| [`Severity`](#interface-Severity) | type | ×1 | ×4 | critical: breaks the task or the build. high: a real bug or a missed requirement. Only these reject. medium: everything… | `src/frontend/lib/factory-answers/generated-answers.ts:7` |
| [`WorkAction`](#interface-WorkAction) | type | ×1 | ×2 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `src/frontend/lib/factory-answers/generated-answers.ts:214` |
| [`WorkKind`](#interface-WorkKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/generated-answers.ts:178` |
| [`WorkLink`](#interface-WorkLink) | type | ×1 | ×1 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `src/frontend/lib/factory-answers/generated-answers.ts:207-211` |
| [`WorkState`](#interface-WorkState) | type | ×1 | ×6 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `src/frontend/lib/factory-answers/generated-answers.ts:189` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | type | ×1 | ×1 | The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. | `src/frontend/lib/factory-answers/generated-answers.ts:164-167` |
| [`ReadEntry`](#interface-ReadEntry) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:46-51` |
| [`WorkCause`](#interface-WorkCause) | type | ×0 | ×0 | Why a node waits or is stuck. The set grows: for a cause a reader does not know, and for `other`, `why` says it.… | `src/frontend/lib/factory-answers/generated-answers.ts:201` |
| [`WorkProgress`](#interface-WorkProgress) | type | ×0 | ×0 | Parts finished of parts known. | `src/frontend/lib/factory-answers/generated-answers.ts:217-220` |
| [`WorkspaceActionName`](#interface-WorkspaceActionName) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:58` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:60-67` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | type | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/frontend/lib/factory-answers/generated-answers.ts:106-109` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | type | ×0 | ×0 | The full gates on the landed commit. | `src/frontend/lib/factory-answers/generated-answers.ts:112-121` |
| [`WorkspaceLandFailure`](#interface-WorkspaceLandFailure) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:76-81` |
| [`WorkspaceLanded`](#interface-WorkspaceLanded) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:69-74` |
| [`WorkspaceReviewDone`](#interface-WorkspaceReviewDone) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:89-103` |
| [`WorkspaceReviewRunning`](#interface-WorkspaceReviewRunning) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:83-87` |
| [`WorkspaceState`](#interface-WorkspaceState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/generated-answers.ts:56` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | type | ×0 | ×0 | The answer of `workspaces.sync`. | `src/frontend/lib/factory-answers/generated-answers.ts:170-176` |

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `src/frontend/lib/factory-answers/generated-answers.ts:248-250` · type · ×13 files · ×19 uses

```ts
export type WorkGraph
```

<a id="interface-WorkNode"></a>

**`WorkNode`** · `src/frontend/lib/factory-answers/generated-answers.ts:222-246` · type · ×11 files · ×57 uses

```ts
export type WorkNode
```

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `src/frontend/lib/factory-answers/generated-answers.ts:124-161` · type · ×2 files · ×2 uses

```ts
export type WorkspaceView
```

The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`.

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `src/frontend/lib/factory-answers/generated-answers.ts:4` · constant · ×1 files · ×2 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

<a id="interface-EarlierFinding"></a>

**`EarlierFinding`** · `src/frontend/lib/factory-answers/generated-answers.ts:28-35` · type · ×1 files · ×1 uses

```ts
export type EarlierFinding
```

<a id="interface-Finding"></a>

**`Finding`** · `src/frontend/lib/factory-answers/generated-answers.ts:10-26` · type · ×1 files · ×1 uses

```ts
export type Finding
```

A review finding as the factory holds it.

<a id="interface-FindingRuling"></a>

**`FindingRuling`** · `src/frontend/lib/factory-answers/generated-answers.ts:37-44` · type · ×1 files · ×1 uses

```ts
export type FindingRuling
```

<a id="interface-Reads"></a>

**`Reads`** · `src/frontend/lib/factory-answers/generated-answers.ts:54` · type · ×1 files · ×2 uses

```ts
export type Reads
```

What the receiver should know beside what it changes: the map views it starts with. Each path once, none blank; a path that does not exist yet is accepted and counts as new

<a id="interface-Severity"></a>

**`Severity`** · `src/frontend/lib/factory-answers/generated-answers.ts:7` · type · ×1 files · ×4 uses

```ts
export type Severity
```

critical: breaks the task or the build. high: a real bug or a missed requirement. Only these reject. medium: everything else; stored, it never rejects

<a id="interface-WorkAction"></a>

**`WorkAction`** · `src/frontend/lib/factory-answers/generated-answers.ts:214` · type · ×1 files · ×2 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

<a id="interface-WorkKind"></a>

**`WorkKind`** · `src/frontend/lib/factory-answers/generated-answers.ts:178` · type · ×1 files · ×1 uses

```ts
export type WorkKind
```

<a id="interface-WorkLink"></a>

**`WorkLink`** · `src/frontend/lib/factory-answers/generated-answers.ts:207-211` · type · ×1 files · ×1 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

<a id="interface-WorkState"></a>

**`WorkState`** · `src/frontend/lib/factory-answers/generated-answers.ts:189` · type · ×1 files · ×6 uses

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

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `src/frontend/lib/factory-answers/generated-answers.ts:164-167` · type · ×1 files · ×1 uses

```ts
export type WorkspacesListAnswer
```

The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s.

<a id="interface-ReadEntry"></a>

**`ReadEntry`** · `src/frontend/lib/factory-answers/generated-answers.ts:46-51` · type · ×0 files · ×0 uses

```ts
export type ReadEntry
```

<a id="interface-WorkCause"></a>

**`WorkCause`** · `src/frontend/lib/factory-answers/generated-answers.ts:201` · type · ×0 files · ×0 uses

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

<a id="interface-WorkProgress"></a>

**`WorkProgress`** · `src/frontend/lib/factory-answers/generated-answers.ts:217-220` · type · ×0 files · ×0 uses

```ts
export type WorkProgress
```

Parts finished of parts known.

<a id="interface-WorkspaceActionName"></a>

**`WorkspaceActionName`** · `src/frontend/lib/factory-answers/generated-answers.ts:58` · type · ×0 files · ×0 uses

```ts
export type WorkspaceActionName
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/frontend/lib/factory-answers/generated-answers.ts:60-67` · type · ×0 files · ×0 uses

```ts
export type WorkspaceConflict
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/frontend/lib/factory-answers/generated-answers.ts:106-109` · type · ×0 files · ×0 uses

```ts
export type WorkspaceFixTask
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/frontend/lib/factory-answers/generated-answers.ts:112-121` · type · ×0 files · ×0 uses

```ts
export type WorkspaceFullRun
```

The full gates on the landed commit.

<a id="interface-WorkspaceLandFailure"></a>

**`WorkspaceLandFailure`** · `src/frontend/lib/factory-answers/generated-answers.ts:76-81` · type · ×0 files · ×0 uses

```ts
export type WorkspaceLandFailure
```

<a id="interface-WorkspaceLanded"></a>

**`WorkspaceLanded`** · `src/frontend/lib/factory-answers/generated-answers.ts:69-74` · type · ×0 files · ×0 uses

```ts
export type WorkspaceLanded
```

<a id="interface-WorkspaceReviewDone"></a>

**`WorkspaceReviewDone`** · `src/frontend/lib/factory-answers/generated-answers.ts:89-103` · type · ×0 files · ×0 uses

```ts
export type WorkspaceReviewDone
```

<a id="interface-WorkspaceReviewRunning"></a>

**`WorkspaceReviewRunning`** · `src/frontend/lib/factory-answers/generated-answers.ts:83-87` · type · ×0 files · ×0 uses

```ts
export type WorkspaceReviewRunning
```

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/frontend/lib/factory-answers/generated-answers.ts:56` · type · ×0 files · ×0 uses

```ts
export type WorkspaceState
```

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `src/frontend/lib/factory-answers/generated-answers.ts:170-176` · type · ×0 files · ×0 uses

```ts
export type WorkspaceSync
```

The answer of `workspaces.sync`.
