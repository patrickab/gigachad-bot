# `src/frontend/features/conversation/tools/ToolCallRow.tsx`

Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr).

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolCallRow`](#interface-ToolCallRow) | constant | ×2 | ×2 | One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input and output. | `src/frontend/features/conversation/tools/ToolCallRow.tsx:83-209` |

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:83-209` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input and output.
