# `packages/agent-factory/src/plan/brainstorm.ts`

Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications and points.

The brainstorm is where a user and the supervising agent work out what to build before any code is written; all sessions of a repository share it. Approved plans and their specifications are read from here to start work, and what reviewers noted during that work comes back as point records; a feedback log only holds old records, as agents now report findings. It also remembers which brainstorm a session has open.

Consumes:
- memory-store's log primitive for storage, field checks and role schemas
- The repository's primary checkout path: the store is named from its last path part
- The rules for a plan's written links to other plans

Provides:
- The record fields and what the user and supervisor roles may do with them; their help texts come from the field descriptions
- Links that name live records at the time they are written
- The owning sessions of each record, on which the refusal of another session's edits rests
- Refusals of a wrong value format that name the field and show one valid call
- One lock per brainstorm across processes that keeps a plan's start apart from writes of plan links, approvals and names
- A new plan name takes the plan's specifications with it, whichever role's edit writes it, unless a started plan has the old name too

Invariants:
- `from` is the only link of origin between records; whether a question is answered is derived from it and not stored
- No role schema shows or writes `sessions`
- `factory_plans` is written by the approval only
- A plan record is never both parked (set aside by the owner) and approved, and a started plan is not parked
- The links and the name of a plan that names a store never change again, nor is its approval withdrawn: its stores and waves are found by its name
- No edit renames a plan to the name of a started plan, whose specifications it would join
- Plan links are checked under the log's own lock against the items the write is applied to, so two writes at once cannot close a loop
- A plan's new name and its specifications' move happen inside one hold of the plan records lock, so no start sees the plan without them
- Renaming one plan record never moves the specifications of a started plan of the same name

State:
- One JSONL log per record kind in `<memory store root>/<repo dir>/brainstorm/run/`
- The lock file `plan-records.lock` beside the logs
- One mark per session in `<factory home>/brainstorm-sessions/`, overwritten when the session opens another brainstorm
- Opened brainstorms are cached in the process per repository and origin

Facts:
- Plan names are not unique, as an add may repeat one: specifications belong to every plan record of their name
- The plan records lock is not reentrant and waits without limit: a holder that adds a plan or writes `after`, `approved` or `plan_name` hangs
- The specifications move in one `appendWith` after the plan edit, so a concurrent specification edit makes nothing stale; a process killed between the two appends leaves them under the old name
- The move also takes specifications owned by other sessions
- Purging a plan record takes no lock and is not judged here: `plan-approval.ts` refuses it for a plan still being built
- A stale edit is refused as such before the plan links are judged
- Links are checked on write only: purging a record leaves dangling ids in others
- A plan record older than the field `after` has none; read links through `planLinksOf`
- A plan record older than the field `parked` has none; test for `parked === "yes"`
- A record without `sessions` has no owner until a session's edit adopts it
- A record written without a session inherits the sessions of the records it links to
- A specification that names another one of the same plan in `from` makes its wave wait for that one's

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-links.ts`](plan-links.ts.md)

## Imported by

- [`packages/agent-factory/scripts/import-feedback.ts`](../../scripts/import-feedback.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Brainstorm`](#interface-Brainstorm) | type | ×10 | ×27 |  | `packages/agent-factory/src/plan/brainstorm.ts:322-337` |
| [`findBrainstorm`](#interface-findBrainstorm) | function | ×8 | ×8 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:401-403` |
| [`brainstormSession`](#interface-brainstormSession) | function | ×5 | ×6 | The brainstorm `origin` opened, null for an ordinary session. | `packages/agent-factory/src/plan/brainstorm.ts:430-438` |
| [`lookBrainstorm`](#interface-lookBrainstorm) | function | ×5 | ×5 | Every log of the brainstorm as the user sees it. | `packages/agent-factory/src/plan/brainstorm.ts:454-458` |
| [`openBrainstorm`](#interface-openBrainstorm) | function | ×4 | ×5 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:395-398` |
| [`sessionsOf`](#interface-sessionsOf) | function | ×4 | ×5 | The sessions a record's values name; none for a record older than the field. | `packages/agent-factory/src/plan/brainstorm.ts:81-83` |
| [`requireBrainstorm`](#interface-requireBrainstorm) | function | ×3 | ×3 | The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:406-409` |
| [`markBrainstormSession`](#interface-markBrainstormSession) | function | ×2 | ×2 | Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call… | `packages/agent-factory/src/plan/brainstorm.ts:421-427` |
| [`sessionBrainstormLook`](#interface-sessionBrainstormLook) | function | ×2 | ×2 | The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). | `packages/agent-factory/src/plan/brainstorm.ts:461-466` |
| [`BrainstormRoleName`](#interface-BrainstormRoleName) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:206` |
| [`PointKind`](#interface-PointKind) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:179` |
| [`brainstormOf`](#interface-brainstormOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:364-392` |
| [`fromParam`](#interface-fromParam) | function | ×1 | ×1 | The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task… | `packages/agent-factory/src/plan/brainstorm.ts:469-481` |
| [`withPlanRecordsLock`](#interface-withPlanRecordsLock) | function | ×1 | ×2 | Runs `run` while no other process starts a plan of `repo`'s brainstorm or writes a plan's links, approval or name; not… | `packages/agent-factory/src/plan/brainstorm.ts:358-360` |
| [`BrainstormMark`](#interface-BrainstormMark) | type | ×0 | ×0 | `seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored. | `packages/agent-factory/src/plan/brainstorm.ts:412` |
| [`POINT_KINDS`](#interface-POINT_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:178` |
| [`brainstormStore`](#interface-brainstormStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:351-353` |
| [`itemsByPriority`](#interface-itemsByPriority) | function | ×0 | ×0 | The log's live items, highest priority first (stable, so equal priorities keep add order). | `packages/agent-factory/src/plan/brainstorm.ts:441-447` |

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:322-337` · type · ×10 files · ×27 uses

```ts
export type Brainstorm
```

<a id="interface-findBrainstorm"></a>

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:401-403` · function · ×8 files · ×8 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

<a id="interface-brainstormSession"></a>

**`brainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:430-438` · function · ×5 files · ×6 uses

```ts
export function brainstormSession(origin: string): BrainstormMark | null
```

The brainstorm `origin` opened, null for an ordinary session.

<a id="interface-lookBrainstorm"></a>

**`lookBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:454-458` · function · ×5 files · ×5 uses

```ts
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook>
```

Every log of the brainstorm as the user sees it.

<a id="interface-openBrainstorm"></a>

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:395-398` · function · ×4 files · ×5 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

<a id="interface-sessionsOf"></a>

**`sessionsOf`** · `packages/agent-factory/src/plan/brainstorm.ts:81-83` · function · ×4 files · ×5 uses

```ts
export function sessionsOf(values: Record<string, unknown> | undefined): string[]
```

The sessions a record's values name; none for a record older than the field.

<a id="interface-requireBrainstorm"></a>

**`requireBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:406-409` · function · ×3 files · ×3 uses

```ts
export function requireBrainstorm(repo: string, origin?: string): Brainstorm
```

The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store.

<a id="interface-markBrainstormSession"></a>

**`markBrainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:421-427` · function · ×2 files · ×2 uses

```ts
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }>
```

Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last.

<a id="interface-sessionBrainstormLook"></a>

**`sessionBrainstormLook`** · `packages/agent-factory/src/plan/brainstorm.ts:461-466` · function · ×2 files · ×2 uses

```ts
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null>
```

The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one).

<a id="interface-BrainstormRoleName"></a>

**`BrainstormRoleName`** · `packages/agent-factory/src/plan/brainstorm.ts:206` · type · ×1 files · ×1 uses

```ts
export type BrainstormRoleName
```

<a id="interface-PointKind"></a>

**`PointKind`** · `packages/agent-factory/src/plan/brainstorm.ts:179` · type · ×1 files · ×1 uses

```ts
export type PointKind
```

<a id="interface-brainstormOf"></a>

**`brainstormOf`** · `packages/agent-factory/src/plan/brainstorm.ts:364-392` · function · ×1 files · ×1 uses

```ts
export function brainstormOf(repo: string, origin: string | null): Brainstorm
```

<a id="interface-fromParam"></a>

**`fromParam`** · `packages/agent-factory/src/plan/brainstorm.ts:469-481` · function · ×1 files · ×1 uses

```ts
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined>
```

The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty.

<a id="interface-withPlanRecordsLock"></a>

**`withPlanRecordsLock`** · `packages/agent-factory/src/plan/brainstorm.ts:358-360` · function · ×1 files · ×2 uses

```ts
export function withPlanRecordsLock<T>(repo: string, run: () => Promise<T>): Promise<T>
```

Runs `run` while no other process starts a plan of `repo`'s brainstorm or writes a plan's links, approval or name; not reentrant.

<a id="interface-BrainstormMark"></a>

**`BrainstormMark`** · `packages/agent-factory/src/plan/brainstorm.ts:412` · type · ×0 files · ×0 uses

```ts
export type BrainstormMark
```

`seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored.

<a id="interface-POINT_KINDS"></a>

**`POINT_KINDS`** · `packages/agent-factory/src/plan/brainstorm.ts:178` · constant · ×0 files · ×0 uses

```ts
export const POINT_KINDS
```

<a id="interface-brainstormStore"></a>

**`brainstormStore`** · `packages/agent-factory/src/plan/brainstorm.ts:351-353` · function · ×0 files · ×0 uses

```ts
export function brainstormStore(repo: string): string
```

<a id="interface-itemsByPriority"></a>

**`itemsByPriority`** · `packages/agent-factory/src/plan/brainstorm.ts:441-447` · function · ×0 files · ×0 uses

```ts
export async function itemsByPriority<F extends Fields>(log: Log<F>): Promise<Item<F>[]>
```

The log's live items, highest priority first (stable, so equal priorities keep add order).
