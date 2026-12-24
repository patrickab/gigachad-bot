# `src/frontend/lib/client/state/threadLists.ts`

Shares the catalogue of agent engines and their models with all views, and starts or forks agent threads.

A harness is an agent program such as Pi; the catalogue feeds the model pickers and tells which optional controls a thread can offer. React components reach it through the hooks in `features/threads/threadLists.ts`. Despite the file's name, the lists of threads are kept elsewhere, in `sessionRows.ts`.

Consumes:
- The harness, create and fork routes

Provides:
- The harnesses with their models and capabilities, as one shared copy
- New and forked threads whose first view shows their model at once

Invariants:
- Coding threads are created and forked at a checkpoint through here: this seeds the new thread's live summary, which a bare route call does not; side questions and workbench chats start through other routes and are not seeded

Facts:
- Creating or forking does not touch the session lists: a new thread shows there once its `threads_changed` frame arrives

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createThread`](#interface-createThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:14-18` |
| [`forkListedThread`](#interface-forkListedThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:21-25` |
| [`harnessesResource`](#interface-harnessesResource) | constant | ×1 | ×2 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |

<a id="interface-createThread"></a>

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-forkListedThread"></a>

**`forkListedThread`** · `src/frontend/lib/client/state/threadLists.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

<a id="interface-harnessesResource"></a>

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×1 files · ×2 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.
