# `src/frontend/features/conversation/tools/RowFigures.tsx`

The figures at the end of a tool row, the same two columns in every kind of row: the result's size, the run time.

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../pi/MemoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RowFigures`](#interface-RowFigures) | function | ×3 | ×3 | Both cells stand in every row, also empty, so the figures of all rows align. `resultText`: null before a result. | `src/frontend/features/conversation/tools/RowFigures.tsx:12-24` |

<a id="interface-RowFigures"></a>

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:12-24` · function · ×3 files · ×3 uses

```tsx
export function RowFigures({ run, resultText }: { run: ToolRun | undefined; resultText: string | null })
```

Both cells stand in every row, also empty, so the figures of all rows align. `resultText`: null before a result.
