# `src/frontend/features/conversation/tools/ToolCallRow.tsx`

The default row for one tool call in a conversation: status and preview, expandable to its input and output.

The desktop chat and agent thread transcript show tool calls this way unless the tool has a renderer of its own, and such renderers can reuse this row. Expanded, it also lists the calls a tool made while it ran, for example those of a codemode script.

Consumes:
- A tool call and its run in Pi's protocol shapes; the chat adapts its own calls to them
- The state and nesting depth of nested calls from the threads domain code

Provides:
- Status of a call: running, done, failed or not run (no result and not streaming)
- A clickable preview that opens a workspace file through the caller or a web page in a new tab
- The last five output lines under a collapsed row while the tool runs
- Highlighted code in place of the command line and full input, when the caller passes it

Invariants:
- The row is memoized by a hand-written comparison: a new prop, or a newly shown field of the call, must be compared there
- The run, the stages and the nested calls are compared by identity: an update must arrive as a new object, and stable content must keep its object

State:
- The user's open or closed choice, which overrides the default, and whether the full input is shown

Facts:
- Only edit tools start open, all others start collapsed
- A diff shows only for a finished call that did not fail and whose result carries `details`, in place of the text output
- The agent thread transcript passes the patch of a file change as `details.diff`, so a finished edit in a thread that carries one shows its diff
- Images in a result are not shown here; the thread transcript shows them outside the fold. An otherwise empty output shows nothing instead of "(no output)" when the result holds image blocks, which neither the chat nor the thread transcript passes
- A running call without output says "Running…", because "(no output)" would claim it had finished
- A file preview opens only when the caller passes a file opener; URL schemes other than http(s) are never clickable
- Arguments are compared shallowly because streaming re-parses them on every frame

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/patch.ts`](patch.ts.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](CodemodeTool.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolCallRow`](#interface-ToolCallRow) | constant | ×3 | ×3 | One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:194-308` |

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:194-308` · constant · ×3 files · ×3 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows input, output and nested calls.
