# `src/frontend/features/conversation/tools/DiffView.tsx`

Shows a tool's result in its expanded row: a side-by-side diff for file changes, plain text otherwise.

Consumes:
- Tool result details carrying either a unified patch or the display diff of Pi, the agent engine
- The diff parsers of the same folder

Provides:
- Picks the diff text of a result: the patch field first, then the diff field
- Falls back to coloured raw lines when neither diff format parses
- Plain output that says "(no output)" when empty and turns red when the tool failed

Facts:
- Hunk separator rows are dropped in the side-by-side view, so a gap shows only as a jump in line numbers
- File headers appear only when the diff covers more than one file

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PairedResult`](#interface-PairedResult) | function | ×2 | ×2 | A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first. | `src/frontend/features/conversation/tools/DiffView.tsx:170-182` |
| [`DiffView`](#interface-DiffView) | function | ×1 | ×2 | A file change, line by line: removed and added lines tinted, gaps between its parts marked. `path` names the file when… | `src/frontend/features/conversation/tools/DiffView.tsx:102-113` |
| [`FileText`](#interface-FileText) | function | ×1 | ×2 | A file's text with line numbers and syntax colours. | `src/frontend/features/conversation/tools/DiffView.tsx:86-99` |
| [`ShellCommand`](#interface-ShellCommand) | function | ×1 | ×1 | A shell command behind its prompt, in full. | `src/frontend/features/conversation/tools/DiffView.tsx:137-145` |
| [`TerminalText`](#interface-TerminalText) | function | ×1 | ×1 | Terminal text in its colours, `start` to `end` of its lines. | `src/frontend/features/conversation/tools/DiffView.tsx:161-167` |
| [`getResultDiff`](#interface-getResultDiff) | function | ×1 | ×1 | Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff). | `src/frontend/features/conversation/tools/DiffView.tsx:15-20` |

<a id="interface-PairedResult"></a>

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:170-182` · function · ×2 files · ×2 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first.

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

<a id="interface-ShellCommand"></a>

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:137-145` · function · ×1 files · ×1 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

A shell command behind its prompt, in full.

<a id="interface-TerminalText"></a>

**`TerminalText`** · `src/frontend/features/conversation/tools/DiffView.tsx:161-167` · function · ×1 files · ×1 uses

```tsx
export function TerminalText({ text, start = 0, end }: { text: string; start?: number; end?: number })
```

Terminal text in its colours, `start` to `end` of its lines.

<a id="interface-getResultDiff"></a>

**`getResultDiff`** · `src/frontend/features/conversation/tools/DiffView.tsx:15-20` · function · ×1 files · ×1 uses

```tsx
export function getResultDiff(details: unknown): string | null
```

Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff).
