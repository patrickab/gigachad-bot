# `genai-host/src/memory/routes.ts`

HTTP routes of the app's Memory window: browse, read and edit the user's long-term memory topics.

The memory itself, with all its rules and shapes, belongs to the memory-store package. This file only maps HTTP requests and errors onto it, so a person in the window and an agent with the memory tools work on the same store.

Consumes:
- memory-store's user memory functions, which validate the edits themselves

Provides:
- GET /memory/tree, GET /memory/topic and POST /memory/edit; no answer for any other path
- Known memory errors as {code, message} with a fitting status, 409 for every conflict or busy store

Invariants:
- Edits made here are recorded with the actor `user`
- Production passes no storage root, so the library's default store is used; only tests pass one

Facts:
- The routes check no token themselves: server.ts mounts them behind genai-host's full token
- An error that is no memory error is rethrown for the server to answer

## Directory

- [`genai-host/src/memory/`](../memory.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleMemory`](#interface-handleMemory) | function | ×1 | ×1 | The answer to a `/memory/*` request, `undefined` for any other path. | `genai-host/src/memory/routes.ts:54-64` |

<a id="interface-handleMemory"></a>

**`handleMemory`** · `genai-host/src/memory/routes.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined>
```

The answer to a `/memory/*` request, `undefined` for any other path.
