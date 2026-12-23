# `src/frontend/features/pi/FactoryTool.tsx`

A `factory` tool call in a Pi transcript: its verb and params, then its result as a card, a rendered answer or text.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](../conversation/tools/format.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](../conversation/tools/tools.css.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ActivityRow`](#interface-ActivityRow) | function | ×1 | ×2 | The default tool row's header (`tools/ToolCallRow.tsx`) with a custom summary and details; collapsed at first. | `src/frontend/features/pi/FactoryTool.tsx:36-76` |
| [`ResultDisclosure`](#interface-ResultDisclosure) | function | ×1 | ×1 | The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it. | `src/frontend/features/pi/FactoryTool.tsx:79-88` |
| [`resultText`](#interface-resultText) | function | ×0 | ×0 | The text blocks of a run's result joined, null before it has one. | `src/frontend/features/pi/FactoryTool.tsx:20-23` |

<a id="interface-ActivityRow"></a>

**`ActivityRow`** · `src/frontend/features/pi/FactoryTool.tsx:36-76` · function · ×1 files · ×2 uses

```tsx
export function ActivityRow({ run, icon: Icon, tool, summary, status, children }: ActivityRowProps)
```

The default tool row's header (`tools/ToolCallRow.tsx`) with a custom summary and details; collapsed at first.

<a id="interface-ResultDisclosure"></a>

**`ResultDisclosure`** · `src/frontend/features/pi/FactoryTool.tsx:79-88` · function · ×1 files · ×1 uses

```tsx
export function ResultDisclosure({ run, render }: { run: ToolRun | undefined; render?: (text: string) => ReactNode })
```

The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it.

<a id="interface-resultText"></a>

**`resultText`** · `src/frontend/features/pi/FactoryTool.tsx:20-23` · function · ×0 files · ×0 uses

```tsx
export function resultText(run: ToolRun | undefined): string | null
```

The text blocks of a run's result joined, null before it has one.
