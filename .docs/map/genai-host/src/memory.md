# `genai-host/src/memory`

HTTP access for the app's Memory window, where the user browses and edits what the assistant remembers about them.

The memory itself, with its rules and storage, belongs to the memory-store package; this directory only translates web requests and errors to it. The user in the window and agents with the memory tools therefore work on the same store, and edits made here are recorded as the user's own.

## Boundaries

- No memory rule or validation lives here: that belongs to the memory-store package
- The routes check no token themselves, so the server must mount them behind genai-host's full token

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`routes.ts`](memory/routes.ts.md) | HTTP routes of the app's Memory window: browse, read and edit the user's long-term memory topics. |

## Imports from

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleMemory`](memory/routes.ts.md#interface-handleMemory) | function | ×1 | ×1 | The answer to a `/memory/*` request, `undefined` for any other path. | `genai-host/src/memory/routes.ts:54-64` |

**`handleMemory`** · `genai-host/src/memory/routes.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined>
```

The answer to a `/memory/*` request, `undefined` for any other path.
