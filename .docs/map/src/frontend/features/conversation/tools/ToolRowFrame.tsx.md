# `src/frontend/features/conversation/tools/ToolRowFrame.tsx`

The shared collapsible frame of a tool call's row, and the one place that reads a run's result text.

Consumes:
- A tool run in Pi's protocol shape and the row's preview, name and figures from the caller

Provides:
- The state indicator, header and collapsing details used by the default tool row and by the factory and memory rows
- The text of a run's result: its text blocks joined, null before there is a result

Facts:
- Details are mounted only while the row is open
- A row without a controlled `open` starts closed and keeps the choice itself

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/RowFigures.tsx`](RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../pi/MemoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRowFrame`](#interface-ToolRowFrame) | function | ×3 | ×6 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` |
| [`runResultText`](#interface-runResultText) | function | ×3 | ×5 | The text blocks of a run's result joined, null before it has one; a long one shortened (`WholeOutput` reads the rest). | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` |

<a id="interface-ToolRowFrame"></a>

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` · function · ×3 files · ×6 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

<a id="interface-runResultText"></a>

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` · function · ×3 files · ×5 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The text blocks of a run's result joined, null before it has one; a long one shortened (`WholeOutput` reads the rest).
