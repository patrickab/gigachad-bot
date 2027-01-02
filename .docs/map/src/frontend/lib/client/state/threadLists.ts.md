# `src/frontend/lib/client/state/threadLists.ts`

Holds the shared lists around agent threads (engines, secret requests, decisions) and starts new threads.

A harness is an agent program such as Pi; its catalogue feeds the model pickers and tells which optional controls a thread can offer. The other shared lists are the secrets a thread is asking for and the decisions agents took for the owner in a session. Despite the file's name, the lists of threads are kept elsewhere, in `sessionRows.ts`.

Consumes:
- The harness, thread secrets, decisions and thread creation routes

Provides:
- The harnesses with their models and capabilities, as one shared copy
- The open secret requests per thread and the decisions per session, each one shared copy
- New threads whose first view shows their model at once

Invariants:
- Coding threads are created through here: this seeds the new thread's live summary, which a bare route call does not; side questions and workbench chats start through other routes and are not seeded

Facts:
- The lists do not follow changes by themselves: the views that hear of a change read them again
- Creating a thread does not touch the session lists: it shows there once its `threads_changed` frame arrives

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../domain/decisions.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createThread`](#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:20-24` |
| [`harnessesResource`](#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |
| [`decidedResource`](#interface-decidedResource) | constant | ×1 | ×1 | The decisions taken for the owner by the session they were taken in, newest first. | `src/frontend/lib/client/state/threadLists.ts:17` |
| [`threadSecretsResource`](#interface-threadSecretsResource) | constant | ×1 | ×1 | The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`. | `src/frontend/lib/client/state/threadLists.ts:14` |

<a id="interface-createThread"></a>

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:20-24` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-harnessesResource"></a>

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

<a id="interface-decidedResource"></a>

**`decidedResource`** · `src/frontend/lib/client/state/threadLists.ts:17` · constant · ×1 files · ×1 uses

```ts
export const decidedResource
```

The decisions taken for the owner by the session they were taken in, newest first.

<a id="interface-threadSecretsResource"></a>

**`threadSecretsResource`** · `src/frontend/lib/client/state/threadLists.ts:14` · constant · ×1 files · ×1 uses

```ts
export const threadSecretsResource
```

The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`.
