# `src/frontend/features/conversation/tools/DiffView.tsx`

Draws what an opened tool call shows: a file change, a file's text, a shell command or terminal output.

Consumes:
- Parsed unified patches, or a tool result's details holding a `patch` or `diff` text
- Syntax highlighting from the chat-ui package and the terminal text reader of this folder

Provides:
- A line-by-line diff view with removed and added lines tinted
- Long output and file text clipped to 24 lines from one end, the rest one click away

Facts:
- Text shown at its end follows appended lines only while the reader stays at the end
- Code over 200,000 characters stays uncoloured
- The whole output must be present in the browser: clipping only limits what is drawn
- A diff takes `details.patch` before `details.diff`

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/terminalText.ts`](terminalText.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](../../../packages/chat-ui/src/useHighlightedHtml.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](ToolRowFrame.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../pi/findings/FindingPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PairedResult`](#interface-PairedResult) | function | ×3 | ×4 | A tool's text output; `isError`: all of it is the error message. | `src/frontend/features/conversation/tools/DiffView.tsx:163-175` |
| [`ShellCommand`](#interface-ShellCommand) | function | ×2 | ×2 |  | `src/frontend/features/conversation/tools/DiffView.tsx:131-139` |
| [`DiffView`](#interface-DiffView) | function | ×1 | ×2 | `path` names the file when the diff does not. | `src/frontend/features/conversation/tools/DiffView.tsx:97-108` |
| [`FileText`](#interface-FileText) | function | ×1 | ×2 |  | `src/frontend/features/conversation/tools/DiffView.tsx:81-94` |
| [`getResultDiff`](#interface-getResultDiff) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/DiffView.tsx:12-17` |

<a id="interface-PairedResult"></a>

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:163-175` · function · ×3 files · ×4 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message.

<a id="interface-ShellCommand"></a>

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:131-139` · function · ×2 files · ×2 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

<a id="interface-DiffView"></a>

**`DiffView`** · `src/frontend/features/conversation/tools/DiffView.tsx:97-108` · function · ×1 files · ×2 uses

```tsx
export function DiffView({ files, path }: { files: readonly PatchFile[]; path: string | null })
```

`path` names the file when the diff does not.

<a id="interface-FileText"></a>

**`FileText`** · `src/frontend/features/conversation/tools/DiffView.tsx:81-94` · function · ×1 files · ×2 uses

```tsx
export function FileText({ text, path, firstLine = 1, keep }: { text: string; path: string | null; firstLine?: number; keep: "start" | "end" })
```

<a id="interface-getResultDiff"></a>

**`getResultDiff`** · `src/frontend/features/conversation/tools/DiffView.tsx:12-17` · function · ×1 files · ×1 uses

```tsx
export function getResultDiff(details: unknown): string | null
```
