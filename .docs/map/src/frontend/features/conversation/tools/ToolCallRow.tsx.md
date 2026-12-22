# `src/frontend/features/conversation/tools/ToolCallRow.tsx`

Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr). The default tool row of the Pi…

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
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
| [`ToolCallRow`](#interface-ToolCallRow) | constant | ×3 | ×3 | One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` |

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` · constant · ×3 files · ×3 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and nested calls.
