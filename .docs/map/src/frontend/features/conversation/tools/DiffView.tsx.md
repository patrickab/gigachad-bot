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
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../pi/findings/FindingPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PairedResult`](#interface-PairedResult) | function | ×3 | ×4 | A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first. | `src/frontend/features/conversation/tools/DiffView.tsx:170-182` |
| [`ShellCommand`](#interface-ShellCommand) | function | ×2 | ×2 | A shell command behind its prompt, in full. | `src/frontend/features/conversation/tools/DiffView.tsx:137-145` |
| [`DiffView`](#interface-DiffView) | function | ×1 | ×2 | A file change, line by line: removed and added lines tinted, gaps between its parts marked. `path` names the file when… | `src/frontend/features/conversation/tools/DiffView.tsx:102-113` |
| [`FileText`](#interface-FileText) | function | ×1 | ×2 | A file's text with line numbers and syntax colours. | `src/frontend/features/conversation/tools/DiffView.tsx:86-99` |
| [`getResultDiff`](#interface-getResultDiff) | function | ×1 | ×1 | Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff). | `src/frontend/features/conversation/tools/DiffView.tsx:15-20` |

<a id="interface-PairedResult"></a>

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:170-182` · function · ×3 files · ×4 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first.

<a id="interface-ShellCommand"></a>

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:137-145` · function · ×2 files · ×2 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

A shell command behind its prompt, in full.

<a id="interface-DiffView"></a>

**`DiffView`** · `src/frontend/features/conversation/tools/DiffView.tsx:102-113` · function · ×1 files · ×2 uses

```tsx
export function DiffView({ files, path }: { files: readonly PatchFile[]; path: string | null })
```

A file change, line by line: removed and added lines tinted, gaps between its parts marked. `path` names the file when the diff does not.

<a id="interface-FileText"></a>

**`FileText`** · `src/frontend/features/conversation/tools/DiffView.tsx:86-99` · function · ×1 files · ×2 uses

```tsx
export function FileText({ text, path, firstLine = 1, keep }: { text: string; path: string | null; firstLine?: number; keep: "start" | "end" })
```

A file's text with line numbers and syntax colours.

<a id="interface-getResultDiff"></a>

**`getResultDiff`** · `src/frontend/features/conversation/tools/DiffView.tsx:15-20` · function · ×1 files · ×1 uses

```tsx
export function getResultDiff(details: unknown): string | null
```

Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff).
