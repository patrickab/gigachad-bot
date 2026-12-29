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

- [`src/frontend/features/conversation/tools/RowFigures.tsx`](../conversation/tools/RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](../conversation/tools/ToolRowFrame.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
