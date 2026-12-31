# `packages/agent-factory/src/plan/brainstorm.ts`

Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications and points.

The brainstorm is where a user and the supervising agent work out what to build before any code is written; all sessions of a repository share it. Approved plans and their specifications are read from here to start work, a plan's record holds the commit message its landing uses, and what reviewers noted during that work comes back as point records; a feedback log only holds old records, as agents now report findings. It also remembers which brainstorm a session has open.

Consumes:
- memory-store's log primitive for storage, field checks and role schemas
- The repository's primary checkout path: the store is named from its last path part
- From the caller of `approvingBrainstorm`, the branch a plan approved now lands on: a session's workspace is out of this directory's reach
- The pure rules of links between goals (`wave-graph/goal-links.ts`), which judge a specification's `after`
- The check of a plan's commit message (`task/commitmsg.ts`)

Provides:
- The record fields and what the user and supervisor roles may do with them; their help texts come from the field descriptions
- The parameter schema of a write's `data`, which names the plan record's yes/no choices by value and leaves other fields open, and the user's write operations
- The plan record's commit message (`commit_title`, `commit_body`), written by the architect's hand-over or the supervisor, also once the plan started, the last write holding; a message no commit may carry is refused
- Links that name live records at the time they are written
- The owning sessions of each record
- Refusals of a wrong value format that name the field and show one valid call
- One lock per brainstorm across processes that keeps a plan's start apart from writes of approvals and names
- A new plan name takes the plan's specifications with it, whichever role's edit writes it, unless a started plan has the old name too
- The target branch of a plan, stored by the same write that approves it, when the brainstorm was opened for approving
- The plan stores a plan record names, those it was stopped with, and whether it has started
- Refusal of a write that sets a specification's `after` or `plan_name`, or renames a plan, when the links would be faulty in the state the whole write ends in
- Every brainstorm opened on this machine, for a caller that knows a session but no repository

Invariants:
- `from` is the only link of origin between records; whether a question is answered is derived from it and not stored
- No role schema shows or writes `sessions`
- No role can write `factory_plans`, `stopped_plans`, `target` or a plan's `after`; `after` is held by old records only and links nothing
- A write of a plan's commit message leaves both title and body filled or both empty
- A plan record is never both parked (set aside by the owner) and approved, and a started plan is not parked
- The name of a started plan never changes, nor is its approval withdrawn except by the write that stops it: its stores and waves are found by its name
- A stopped plan is not renamed, and its next approval stores no new target
- No edit renames a plan to the name of a started plan, whose specifications it would join
- Links of goals are checked under the log's own lock against the items the write is applied to, so two writes at once cannot close a loop
- A plan's new name and its specifications' move happen inside one hold of the plan records lock, so no start sees the plan without them
- An approval of a plan that has started leaves its `target` as it is
- A specification stored without `after` reads without it: only then are its links taken from `from`, so a filled-in default would drop the links of older goals
- The plan-records lock is not reentrant and is never waited for while holding a wave's log lock

State:
- One JSONL log per record kind in `<memory store root>/<repo dir>/brainstorm/run/`
- The lock file `plan-records.lock` beside the logs
- One mark per session in `<factory home>/brainstorm-sessions/`, overwritten when the session opens another brainstorm
- Opened brainstorms are cached in the process per repository and origin, except those of `approvingBrainstorm`
- One empty file per opened brainstorm in `<factory home>/brainstorms/`, named by the URI-encoded repository path, since a store's name does not tell the whole path

Facts:
- The `data` schema states `additionalProperties: true` outright: the frontend's params check reads a schema with `properties` and no such key as closed
- Plan names are not unique, as an add may repeat one: specifications belong to every plan record of their name
- The plan records lock waits without limit and is not reentrant: a holder that adds a plan or writes `approved` or `plan_name` hangs
- A rename is written to the plan log under the specification log's lock, after the moved links were judged; a process killed between the two writes leaves the specifications under the old name
- The move also takes specifications owned by other sessions
- Purging a plan record takes no lock and is not judged here
- Links are checked on write only: purging a record leaves dangling ids in others
- A plan record older than the field `parked` has none; test for `parked === "yes"`
- A plan record older than the commit fields has neither, which reads as no message
- A record without `sessions` has no owner until a session's edit adopts it
- A record written without a session inherits the sessions of the records it links to
- A plan record older than the field `target` has none; `""` also means none is stored
- An approval written through `openBrainstorm` stores no target
- A link to a purged goal is a fault only when that goal's `after` or `plan_name` is written, so such a goal cannot be moved, nor its plan renamed, until the link is removed; its other fields still edit
- A brainstorm that only an older release opened has no file in `brainstorms/`: it is listed only while a session mark names it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/notify/architect-report.ts`](../notify/architect-report.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](architecture-result.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](graph-apply.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](plan-test-kit.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](report-finding.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](run-kinds.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](work-graph.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Brainstorm`](#interface-Brainstorm) | type | ×15 | ×66 |  | `packages/agent-factory/src/plan/brainstorm.ts:397-412` |
| [`requireBrainstorm`](#interface-requireBrainstorm) | function | ×13 | ×15 | The brainstorm of `repo`; `not_found` when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:513-516` |
| [`findBrainstorm`](#interface-findBrainstorm) | function | ×12 | ×15 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:508-510` |
| [`storesOfPlan`](#interface-storesOfPlan) | constant | ×9 | ×20 | The plan stores the plan record names, one per repository; none before its start was claimed. | `packages/agent-factory/src/plan/brainstorm.ts:132` |
| [`openBrainstorm`](#interface-openBrainstorm) | function | ×7 | ×9 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:500-505` |
| [`brainstormSession`](#interface-brainstormSession) | function | ×6 | ×8 | The brainstorm `origin` opened, null for an ordinary session. | `packages/agent-factory/src/plan/brainstorm.ts:539-547` |
| [`lookBrainstorm`](#interface-lookBrainstorm) | function | ×6 | ×7 | Every log of the brainstorm as the user sees it. | `packages/agent-factory/src/plan/brainstorm.ts:572-576` |
| [`sessionsOf`](#interface-sessionsOf) | function | ×6 | ×8 | The sessions a record's values name; none for a record older than the field. | `packages/agent-factory/src/plan/brainstorm.ts:94-96` |
| [`withPlanRecordsLock`](#interface-withPlanRecordsLock) | function | ×4 | ×6 | Runs `run` while no other process starts a plan of `repo`'s brainstorm, writes a plan's approval or name, or gives one… | `packages/agent-factory/src/plan/brainstorm.ts:450-452` |
| [`landingCommitOf`](#interface-landingCommitOf) | function | ×3 | ×4 | The message of the commit that lands the plan; null while nobody wrote one. | `packages/agent-factory/src/plan/brainstorm.ts:141-146` |
| [`stoppedStores`](#interface-stoppedStores) | constant | ×3 | ×3 | The stores a stopped plan (`plans.stop`) takes up again once approved. | `packages/agent-factory/src/plan/brainstorm.ts:138` |
| [`markBrainstormSession`](#interface-markBrainstormSession) | function | ×2 | ×2 | Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call… | `packages/agent-factory/src/plan/brainstorm.ts:530-536` |
| [`openedBrainstorms`](#interface-openedBrainstorms) | function | ×2 | ×2 | Every brainstorm opened on this machine that still has its store. One opened last by an older release, which kept no… | `packages/agent-factory/src/plan/brainstorm.ts:550-556` |
| [`recordDataSchema`](#interface-recordDataSchema) | function | ×2 | ×2 | The schema of a write's `data`: the plan record's choices named by value, every other field left to its log. | `packages/agent-factory/src/plan/brainstorm.ts:418-427` |
| [`sessionBrainstormLook`](#interface-sessionBrainstormLook) | function | ×2 | ×2 | The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). | `packages/agent-factory/src/plan/brainstorm.ts:579-584` |
| [`BrainstormRoleName`](#interface-BrainstormRoleName) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:254` |
| [`PointKind`](#interface-PointKind) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:227` |
| [`USER_OPS`](#interface-USER_OPS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:415` |
| [`approvingBrainstorm`](#interface-approvingBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo` as the session `origin` writes it, an approval storing `approvalTarget`'s branch with the plan. | `packages/agent-factory/src/plan/brainstorm.ts:466-468` |
| [`brainstormOf`](#interface-brainstormOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:456-463` |
| [`fromParam`](#interface-fromParam) | function | ×1 | ×1 | The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task… | `packages/agent-factory/src/plan/brainstorm.ts:587-599` |
| [`ApprovalTarget`](#interface-ApprovalTarget) | type | ×0 | ×0 | The branch a plan approved now lands on; `""` leaves it to the plan's start. | `packages/agent-factory/src/plan/brainstorm.ts:332` |
| [`BrainstormMark`](#interface-BrainstormMark) | type | ×0 | ×0 | `seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored. | `packages/agent-factory/src/plan/brainstorm.ts:519` |
| [`POINT_KINDS`](#interface-POINT_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:226` |
| [`brainstormStore`](#interface-brainstormStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:438-440` |
| [`isStartedPlan`](#interface-isStartedPlan) | constant | ×0 | ×0 | Whether the plan record names a plan store: its start was claimed. | `packages/agent-factory/src/plan/brainstorm.ts:135` |
| [`itemsByPriority`](#interface-itemsByPriority) | function | ×0 | ×0 | The log's live items, highest priority first (stable, so equal priorities keep add order). | `packages/agent-factory/src/plan/brainstorm.ts:559-565` |

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:397-412` · type · ×15 files · ×66 uses

```ts
export type Brainstorm
```

<a id="interface-requireBrainstorm"></a>

**`requireBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:513-516` · function · ×13 files · ×15 uses

```ts
export function requireBrainstorm(repo: string): Brainstorm
```

The brainstorm of `repo`; `not_found` when it has no brainstorm store.

<a id="interface-findBrainstorm"></a>

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:508-510` · function · ×12 files · ×15 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

<a id="interface-storesOfPlan"></a>

**`storesOfPlan`** · `packages/agent-factory/src/plan/brainstorm.ts:132` · constant · ×9 files · ×20 uses

```ts
export const storesOfPlan
```

The plan stores the plan record names, one per repository; none before its start was claimed.

<a id="interface-openBrainstorm"></a>

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:500-505` · function · ×7 files · ×9 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

<a id="interface-brainstormSession"></a>

**`brainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:539-547` · function · ×6 files · ×8 uses

```ts
export function brainstormSession(origin: string): BrainstormMark | null
```

The brainstorm `origin` opened, null for an ordinary session.

<a id="interface-lookBrainstorm"></a>

**`lookBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:572-576` · function · ×6 files · ×7 uses

```ts
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook>
```

Every log of the brainstorm as the user sees it.

<a id="interface-sessionsOf"></a>

**`sessionsOf`** · `packages/agent-factory/src/plan/brainstorm.ts:94-96` · function · ×6 files · ×8 uses

```ts
export function sessionsOf(values: Record<string, unknown> | undefined): string[]
```

The sessions a record's values name; none for a record older than the field.

<a id="interface-withPlanRecordsLock"></a>

**`withPlanRecordsLock`** · `packages/agent-factory/src/plan/brainstorm.ts:450-452` · function · ×4 files · ×6 uses

```ts
export function withPlanRecordsLock<T>(repo: string, run: () => Promise<T>, signal?: AbortSignal): Promise<T>
```

Runs `run` while no other process starts a plan of `repo`'s brainstorm, writes a plan's approval or name, or gives one
of its goals a wave or the start of one.
- Not reentrant; never waited for while holding a wave's log lock
- An aborted `signal` ends the wait with `busy`

<a id="interface-landingCommitOf"></a>

**`landingCommitOf`** · `packages/agent-factory/src/plan/brainstorm.ts:141-146` · function · ×3 files · ×4 uses

```ts
export function landingCommitOf(plan: Record<string, unknown> | undefined): LandingCommit | null
```

The message of the commit that lands the plan; null while nobody wrote one.

<a id="interface-stoppedStores"></a>

**`stoppedStores`** · `packages/agent-factory/src/plan/brainstorm.ts:138` · constant · ×3 files · ×3 uses

```ts
export const stoppedStores
```

The stores a stopped plan (`plans.stop`) takes up again once approved.

<a id="interface-markBrainstormSession"></a>

**`markBrainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:530-536` · function · ×2 files · ×2 uses

```ts
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }>
```

Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last.

<a id="interface-openedBrainstorms"></a>

**`openedBrainstorms`** · `packages/agent-factory/src/plan/brainstorm.ts:550-556` · function · ×2 files · ×2 uses

```ts
export async function openedBrainstorms(): Promise<Brainstorm[]>
```

Every brainstorm opened on this machine that still has its store. One opened last by an older release, which kept no record of it, is found through the session marks.

<a id="interface-recordDataSchema"></a>

**`recordDataSchema`** · `packages/agent-factory/src/plan/brainstorm.ts:418-427` · function · ×2 files · ×2 uses

```ts
export function recordDataSchema(description: string)
```

The schema of a write's `data`: the plan record's choices named by value, every other field left to its log.

<a id="interface-sessionBrainstormLook"></a>

**`sessionBrainstormLook`** · `packages/agent-factory/src/plan/brainstorm.ts:579-584` · function · ×2 files · ×2 uses

```ts
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null>
```

The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one).

<a id="interface-BrainstormRoleName"></a>

**`BrainstormRoleName`** · `packages/agent-factory/src/plan/brainstorm.ts:254` · type · ×1 files · ×1 uses

```ts
export type BrainstormRoleName
```

<a id="interface-PointKind"></a>

**`PointKind`** · `packages/agent-factory/src/plan/brainstorm.ts:227` · type · ×1 files · ×1 uses

```ts
export type PointKind
```

<a id="interface-USER_OPS"></a>

**`USER_OPS`** · `packages/agent-factory/src/plan/brainstorm.ts:415` · constant · ×1 files · ×1 uses

```ts
export const USER_OPS: ("add" | "edit" | "purge")[]
```

<a id="interface-approvingBrainstorm"></a>

**`approvingBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:466-468` · function · ×1 files · ×1 uses

```ts
export function approvingBrainstorm(repo: string, origin: string, approvalTarget: ApprovalTarget): Brainstorm
```

The brainstorm of `repo` as the session `origin` writes it, an approval storing `approvalTarget`'s branch with the plan.

<a id="interface-brainstormOf"></a>

**`brainstormOf`** · `packages/agent-factory/src/plan/brainstorm.ts:456-463` · function · ×1 files · ×1 uses

```ts
export function brainstormOf(repo: string, origin: string | null): Brainstorm
```

<a id="interface-fromParam"></a>

**`fromParam`** · `packages/agent-factory/src/plan/brainstorm.ts:587-599` · function · ×1 files · ×1 uses

```ts
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined>
```

The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty.

<a id="interface-ApprovalTarget"></a>

**`ApprovalTarget`** · `packages/agent-factory/src/plan/brainstorm.ts:332` · type · ×0 files · ×0 uses

```ts
export type ApprovalTarget
```

The branch a plan approved now lands on; `""` leaves it to the plan's start.

<a id="interface-BrainstormMark"></a>

**`BrainstormMark`** · `packages/agent-factory/src/plan/brainstorm.ts:519` · type · ×0 files · ×0 uses

```ts
export type BrainstormMark
```

`seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored.

<a id="interface-POINT_KINDS"></a>

**`POINT_KINDS`** · `packages/agent-factory/src/plan/brainstorm.ts:226` · constant · ×0 files · ×0 uses

```ts
export const POINT_KINDS
```

<a id="interface-brainstormStore"></a>

**`brainstormStore`** · `packages/agent-factory/src/plan/brainstorm.ts:438-440` · function · ×0 files · ×0 uses

```ts
export function brainstormStore(repo: string): string
```

<a id="interface-isStartedPlan"></a>

**`isStartedPlan`** · `packages/agent-factory/src/plan/brainstorm.ts:135` · constant · ×0 files · ×0 uses

```ts
export const isStartedPlan
```

Whether the plan record names a plan store: its start was claimed.

<a id="interface-itemsByPriority"></a>

**`itemsByPriority`** · `packages/agent-factory/src/plan/brainstorm.ts:559-565` · function · ×0 files · ×0 uses

```ts
export async function itemsByPriority<F extends Fields>(log: Log<F>): Promise<Item<F>[]>
```

The log's live items, highest priority first (stable, so equal priorities keep add order).
