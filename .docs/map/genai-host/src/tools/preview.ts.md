# `genai-host/src/tools/preview.ts`

The agent tool that opens a file of the thread's working directory in the user's file panel.

The agent uses it to show an image, PDF, page or text file it made. It publishes only the path to the thread; the frontend's tab then follows the file on disk, so later edits show without another call.

Consumes:
- The session's workspace and the publishing of UI-only parts to its thread

Provides:
- A UI-only part with title and absolute path, which the frontend turns into a tab

Invariants:
- Only regular files inside the working directory are shown, checked after symlinks are resolved

Facts:
- A session the engine knows but the backend has no thread for still gets a success answer: its part is dropped by the host. A session the engine does not know, as a terminal Pi's, is refused for lack of a working directory
- The file's content is not sent and no size limit applies here

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`previewTools`](#interface-previewTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/preview.ts:20-51` |

<a id="interface-previewTools"></a>

**`previewTools`** · `genai-host/src/tools/preview.ts:20-51` · constant · ×1 files · ×1 uses

```ts
export const previewTools: ToolFactory
```
