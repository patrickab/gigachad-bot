# `src/frontend/features/conversation/tools/ToolRowFrame.tsx`

The shared collapsible frame of a tool call's row, with the text and collapsed view of a run's result.

Consumes:
- A tool run in Pi's protocol shape and the row's preview, name and figures from the caller

Provides:
- The state indicator, header and collapsing details used by the default tool row and by the factory and memory rows
- The text of a run's result: its text blocks joined, null before there is a result
- The padded details area and the collapsed "Result" section that the factory and memory rows share

Facts:
- Details are mounted only while the row is open
- A row without a controlled `open` starts closed and keeps the choice itself
- The collapsed result shows nothing while the run is still running
- A shortened result is handed on as such, so the whole output can be fetched

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/content/WholeOutput.tsx`](../../../components/content/WholeOutput.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRowFrame`](#interface-ToolRowFrame) | function | ×3 | ×6 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:57-121` |
| [`runResultText`](#interface-runResultText) | function | ×3 | ×4 | The result's text, null before there is one; a long one is shortened. | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:15-18` |
| [`ResultDisclosure`](#interface-ResultDisclosure) | function | ×2 | ×2 | A finished run's result, collapsed. | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:25-35` |
| [`RowDetails`](#interface-RowDetails) | function | ×2 | ×4 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:20-22` |

<a id="interface-ToolRowFrame"></a>

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:57-121` · function · ×3 files · ×6 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

<a id="interface-runResultText"></a>

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:15-18` · function · ×3 files · ×4 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The result's text, null before there is one; a long one is shortened.

<a id="interface-ResultDisclosure"></a>

**`ResultDisclosure`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:25-35` · function · ×2 files · ×2 uses

```tsx
export function ResultDisclosure({ run }: { run: ToolRun | undefined })
```

A finished run's result, collapsed.

<a id="interface-RowDetails"></a>

**`RowDetails`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:20-22` · function · ×2 files · ×4 uses

```tsx
export function RowDetails({ children }: { children: ReactNode })
```
