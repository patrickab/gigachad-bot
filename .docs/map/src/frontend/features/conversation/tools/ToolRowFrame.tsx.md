# `src/frontend/features/conversation/tools/ToolRowFrame.tsx`

The frame of one tool call's row, shared by the default row (`ToolCallRow.tsx`) and features' own rows (factory,…

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../pi/MemoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRowFrame`](#interface-ToolRowFrame) | function | ×3 | ×6 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` |
| [`runResultText`](#interface-runResultText) | function | ×3 | ×6 | The text blocks of a run's result joined, null before it has one. | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` |

<a id="interface-ToolRowFrame"></a>

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` · function · ×3 files · ×6 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

<a id="interface-runResultText"></a>

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` · function · ×3 files · ×6 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The text blocks of a run's result joined, null before it has one.
