# `src/frontend/features/conversation/tools/RowFigures.tsx`

Shows the result size and run time at the end of a tool call's row.

Consumes:
- The run's result text, or the full length a shortened result reports, for the token estimate
- The run's start time or duration

Provides:
- The same two cells in every kind of tool row, also when empty, so the columns align

Facts:
- The size is an estimate from the character count; a shortened result counts its full length, not the text kept
- Runs under one second show no duration

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](ToolRowFrame.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RowFigures`](#interface-RowFigures) | function | ×3 | ×3 | Both cells stand in every row, also empty, so the figures of all rows align | `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` |

<a id="interface-RowFigures"></a>

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` · function · ×3 files · ×3 uses

```tsx
export function RowFigures({ run }: { run: ToolRun | undefined })
```

Both cells stand in every row, also empty, so the figures of all rows align
