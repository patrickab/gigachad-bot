# `src/frontend/features/pi/MemoryTool.tsx`

Shows an agent's calls to the user memory tools as one-line transcript rows with their changes.

The user memory holds what the assistant remembers about the user. The row says what was read, saved or changed, and opened it lists the saved or changed facts and the result.

Consumes:
- The arguments of gigachad's `memory_tree`, `memory_read`, `memory_remember` and `memory_edit` tools
- The shared tool row frame, the tool-renderer registry and the factory row's details box and result

Provides:
- The transcript rendering of those four tools

Invariants:
- A tool is found by its exact wire name `mcp__gigachad__<tool>`; renaming a tool or the server falls back to the default row

Facts:
- The renderers register as a side effect of importing the module
- Arguments it cannot read leave the call to the next renderer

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
