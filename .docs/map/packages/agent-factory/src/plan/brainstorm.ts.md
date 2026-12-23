# `packages/agent-factory/src/plan/brainstorm.ts`

The repository's brainstorm: one store `<repo dir>/brainstorm` of seven Logs (idea, question, decision, plan,…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Brainstorm`](#interface-Brainstorm) | type | ×6 | ×15 |  | `packages/agent-factory/src/plan/brainstorm.ts:236-251` |
| [`findBrainstorm`](#interface-findBrainstorm) | function | ×3 | ×3 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:310-312` |
| [`openBrainstorm`](#interface-openBrainstorm) | function | ×3 | ×5 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:304-307` |
| [`brainstormSession`](#interface-brainstormSession) | function | ×2 | ×4 | The brainstorm `origin` opened, null for an ordinary session. | `packages/agent-factory/src/plan/brainstorm.ts:339-347` |
| [`lookBrainstorm`](#interface-lookBrainstorm) | function | ×2 | ×2 | Every log of the brainstorm as the user sees it. | `packages/agent-factory/src/plan/brainstorm.ts:363-367` |
| [`markBrainstormSession`](#interface-markBrainstormSession) | function | ×2 | ×2 | Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call… | `packages/agent-factory/src/plan/brainstorm.ts:330-336` |
| [`requireBrainstorm`](#interface-requireBrainstorm) | function | ×2 | ×2 | The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:315-318` |
| [`sessionsOf`](#interface-sessionsOf) | function | ×2 | ×3 | The sessions a record's values name; none for a record older than the field. | `packages/agent-factory/src/plan/brainstorm.ts:74-76` |
| [`BrainstormRoleName`](#interface-BrainstormRoleName) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:170` |
| [`PointKind`](#interface-PointKind) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:143` |
| [`brainstormOf`](#interface-brainstormOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:273-301` |
| [`fromParam`](#interface-fromParam) | function | ×1 | ×1 | The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task… | `packages/agent-factory/src/plan/brainstorm.ts:378-390` |
| [`sessionBrainstormLook`](#interface-sessionBrainstormLook) | function | ×1 | ×1 | The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). | `packages/agent-factory/src/plan/brainstorm.ts:370-375` |
| [`BrainstormMark`](#interface-BrainstormMark) | type | ×0 | ×0 | `seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored. | `packages/agent-factory/src/plan/brainstorm.ts:321` |
| [`POINT_KINDS`](#interface-POINT_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:142` |
| [`brainstormStore`](#interface-brainstormStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm.ts:265-267` |
| [`itemsByPriority`](#interface-itemsByPriority) | function | ×0 | ×0 | The log's live items, highest priority first (stable, so equal priorities keep add order). | `packages/agent-factory/src/plan/brainstorm.ts:350-356` |

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:236-251` · type · ×6 files · ×15 uses

```ts
export type Brainstorm
```

<a id="interface-findBrainstorm"></a>

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:310-312` · function · ×3 files · ×3 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

<a id="interface-openBrainstorm"></a>

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:304-307` · function · ×3 files · ×5 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

<a id="interface-brainstormSession"></a>

**`brainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:339-347` · function · ×2 files · ×4 uses

```ts
export function brainstormSession(origin: string): BrainstormMark | null
```

The brainstorm `origin` opened, null for an ordinary session.

<a id="interface-lookBrainstorm"></a>

**`lookBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:363-367` · function · ×2 files · ×2 uses

```ts
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook>
```

Every log of the brainstorm as the user sees it.

<a id="interface-markBrainstormSession"></a>

**`markBrainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:330-336` · function · ×2 files · ×2 uses

```ts
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }>
```

Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last.

<a id="interface-requireBrainstorm"></a>

**`requireBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:315-318` · function · ×2 files · ×2 uses

```ts
export function requireBrainstorm(repo: string, origin?: string): Brainstorm
```

The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store.

<a id="interface-sessionsOf"></a>

**`sessionsOf`** · `packages/agent-factory/src/plan/brainstorm.ts:74-76` · function · ×2 files · ×3 uses

```ts
export function sessionsOf(values: Record<string, unknown> | undefined): string[]
```

The sessions a record's values name; none for a record older than the field.

<a id="interface-BrainstormRoleName"></a>

**`BrainstormRoleName`** · `packages/agent-factory/src/plan/brainstorm.ts:170` · type · ×1 files · ×1 uses

```ts
export type BrainstormRoleName
```

<a id="interface-PointKind"></a>

**`PointKind`** · `packages/agent-factory/src/plan/brainstorm.ts:143` · type · ×1 files · ×1 uses

```ts
export type PointKind
```

<a id="interface-brainstormOf"></a>

**`brainstormOf`** · `packages/agent-factory/src/plan/brainstorm.ts:273-301` · function · ×1 files · ×1 uses

```ts
export function brainstormOf(repo: string, origin: string | null): Brainstorm
```

<a id="interface-fromParam"></a>

**`fromParam`** · `packages/agent-factory/src/plan/brainstorm.ts:378-390` · function · ×1 files · ×1 uses

```ts
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined>
```

The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty.

<a id="interface-sessionBrainstormLook"></a>

**`sessionBrainstormLook`** · `packages/agent-factory/src/plan/brainstorm.ts:370-375` · function · ×1 files · ×1 uses

```ts
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null>
```

The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one).

<a id="interface-BrainstormMark"></a>

**`BrainstormMark`** · `packages/agent-factory/src/plan/brainstorm.ts:321` · type · ×0 files · ×0 uses

```ts
export type BrainstormMark
```

`seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored.

<a id="interface-POINT_KINDS"></a>

**`POINT_KINDS`** · `packages/agent-factory/src/plan/brainstorm.ts:142` · constant · ×0 files · ×0 uses

```ts
export const POINT_KINDS
```

<a id="interface-brainstormStore"></a>

**`brainstormStore`** · `packages/agent-factory/src/plan/brainstorm.ts:265-267` · function · ×0 files · ×0 uses

```ts
export function brainstormStore(repo: string): string
```

<a id="interface-itemsByPriority"></a>

**`itemsByPriority`** · `packages/agent-factory/src/plan/brainstorm.ts:350-356` · function · ×0 files · ×0 uses

```ts
export async function itemsByPriority<F extends Fields>(log: Log<F>): Promise<Item<F>[]>
```

The log's live items, highest priority first (stable, so equal priorities keep add order).
