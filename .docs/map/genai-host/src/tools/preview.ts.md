# `genai-host/src/tools/preview.ts`

The agent tool that opens a file of the thread's working directory in the user's file panel.

The agent uses it to show an image, PDF, page or text file it made. The frontend's tab then follows the file on disk, so later edits show without another call.

Consumes:
- The session's workspace and the publishing of UI-only parts to its thread

Provides:
- A UI-only part `{title, file}`, whose file is the resolved absolute path that the frontend's ThreadWidgets.tsx shows and follows
- The check that a path is a regular file inside the working directory, exported for other tools

Invariants:
- Only regular files inside the working directory are shown, checked after symlinks are resolved

Facts:
- The file's content is not sent and no size limit applies here
- It shows files only, not a running app or a URL

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`previewTools`](#interface-previewTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/preview.ts:28-54` |
| [`workspaceFile`](#interface-workspaceFile) | function | ×1 | ×1 | The real path of `file`, or a refusal when it is no file inside the working directory once symlinks are resolved. | `genai-host/src/tools/preview.ts:12-21` |

<a id="interface-previewTools"></a>

**`previewTools`** · `genai-host/src/tools/preview.ts:28-54` · constant · ×1 files · ×1 uses

```ts
export const previewTools: ToolFactory
```

<a id="interface-workspaceFile"></a>

**`workspaceFile`** · `genai-host/src/tools/preview.ts:12-21` · function · ×1 files · ×1 uses

```ts
export async function workspaceFile(deps: ToolDeps, session: SessionId, file: string): Promise<{ path: string } | ToolResult>
```

The real path of `file`, or a refusal when it is no file inside the working directory once symlinks are resolved.
