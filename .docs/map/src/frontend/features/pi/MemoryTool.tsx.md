# `src/frontend/features/pi/MemoryTool.tsx`

Shows an agent's reads and changes of its long-term memory as readable rows in the transcript

Agents keep notes about their work through memory tools. This file replaces the raw call with a one-line summary, lists each changed entry, and keeps the result behind a disclosure.

Consumes:
- The memory domain helper that turns a call's name and arguments into a summary and operation lines
- The row frame shared by all tool rows
- The result disclosure and details box of the factory tool's renderer

Provides:
- The transcript rendering of the tools `list_memories`, `read_memories` and `apply_memory_ops`, under their plain names and as tools of an MCP server named `memory`
- The list of memory operations as a component of its own

Invariants:
- A tool is found by its exact wire name, so another server name or tool name falls back to the default row

Facts:
- gigachad's own user memory tools (`memory_tree`, `memory_read`, `memory_remember`, `memory_edit` of the server `gigachad`) are not among the registered names and show as default rows
- The renderers register as a side effect of importing the module
- A call the domain helper cannot read is left to the next renderer
- The result of a read is rendered as Markdown; every other result, and any error, is plain text

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](../conversation/tools/RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](../conversation/tools/ToolRowFrame.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/domain/memoryTool.ts`](../../lib/domain/memoryTool.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryOpLines`](#interface-MemoryOpLines) | function | ×0 | ×0 | An `apply_memory_ops` call's ops, one line each: marker, id or path, text. | `src/frontend/features/pi/MemoryTool.tsx:14-26` |

<a id="interface-MemoryOpLines"></a>

**`MemoryOpLines`** · `src/frontend/features/pi/MemoryTool.tsx:14-26` · function · ×0 files · ×0 uses

```tsx
export function MemoryOpLines({ ops }: { ops: MemoryOpLine[] })
```

An `apply_memory_ops` call's ops, one line each: marker, id or path, text.
