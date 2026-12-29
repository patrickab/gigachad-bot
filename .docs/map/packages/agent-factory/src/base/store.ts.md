# `packages/agent-factory/src/base/store.ts`

The factory's access to memory stores, where plans, briefs and their facts are kept.

It wraps the memory-store library so that a failed write becomes a factory error that names what failed, and a missing entry a plain empty answer.

Consumes:
- The memory-store library, called in-process
- `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`

Provides:
- Writes that throw naming each failed operation
- The facts of a memory, empty when the store or path is missing, and a directory's listing of subdirectories and entries, null when it does not exist

Invariants:
- A missing store or path counts as not there when facts are read or a store is listed, an undeclared directory only in a listing
- A corrupt memory is an error when its facts are read
- No heavy imports: the task runner and the scout's Pi process load this file

Facts:
- Operations that succeeded stay applied when others in the same call fail

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`memoryStoreRoot`](#interface-memoryStoreRoot) | function | ×11 | ×15 | Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. | `packages/agent-factory/src/base/store.ts:19-21` |
| [`create`](#interface-create) | function | ×2 | ×2 | Creates `store` when missing and declares `dirs` in it; idempotent. | `packages/agent-factory/src/base/store.ts:41-43` |
| [`facts`](#interface-facts) | function | ×2 | ×4 | The facts of the memory `path`, newest first; none when it does not exist. | `packages/agent-factory/src/base/store.ts:46-54` |
| [`ls`](#interface-ls) | function | ×2 | ×4 | The listing of `dir` (the store's root when omitted): its subdirectories, its memories then documents; null when it… | `packages/agent-factory/src/base/store.ts:57-66` |
| [`apply`](#interface-apply) | function | ×1 | ×1 | Applies `ops` to `store`; ops that succeed stay applied when others fail. | `packages/agent-factory/src/base/store.ts:33-38` |

<a id="interface-memoryStoreRoot"></a>

**`memoryStoreRoot`** · `packages/agent-factory/src/base/store.ts:19-21` · function · ×11 files · ×15 uses

```ts
export function memoryStoreRoot(): string
```

Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`.

<a id="interface-create"></a>

**`create`** · `packages/agent-factory/src/base/store.ts:41-43` · function · ×2 files · ×2 uses

```ts
export async function create(store: string, dirs: readonly string[]): Promise<void>
```

Creates `store` when missing and declares `dirs` in it; idempotent.

<a id="interface-facts"></a>

**`facts`** · `packages/agent-factory/src/base/store.ts:46-54` · function · ×2 files · ×4 uses

```ts
export async function facts(store: string, path: string): Promise<{ id: string; text: string }[]>
```

The facts of the memory `path`, newest first; none when it does not exist.

<a id="interface-ls"></a>

**`ls`** · `packages/agent-factory/src/base/store.ts:57-66` · function · ×2 files · ×4 uses

```ts
export async function ls(store: string, dir?: string): Promise<{ dirs: string[]; facts: string[] } | null>
```

The listing of `dir` (the store's root when omitted): its subdirectories, its memories then documents; null when it does not exist.

<a id="interface-apply"></a>

**`apply`** · `packages/agent-factory/src/base/store.ts:33-38` · function · ×1 files · ×1 uses

```ts
export async function apply(store: string, ops: unknown[]): Promise<MemoryOpResult[]>
```

Applies `ops` to `store`; ops that succeed stay applied when others fail.
