# `src/frontend/features/pi/FactoryTool.tsx`

Shows an agent's calls to the agent factory in the transcript, and supplies the collapsible row other tools reuse

Agents start and steer background coding work through one `factory` tool. This file turns such a call into a readable line (what was asked, of which wave or task) with parameters and result behind it, instead of raw JSON. A settled result that carries a structured card is drawn as that card, other results show the row.

Consumes:
- The tool call's `action` string plus free parameters, and the run's text blocks and `details.card`
- The tool-renderer registry, in which the last word on how a call looks can be passed on with `next()`
- The styles and result view of the default conversation tool rows

Provides:
- The transcript rendering of `factory` tool calls, except those it leaves to the next renderer
- A collapsed activity row and result disclosure that match the default tool row, reused by the memory tool

Invariants:
- The row's markup and `pi-activity-*` classes follow the default tool row, so both look alike in one transcript
- A card replaces the row only once the run has finished without an error

Facts:
- Calls served by the factory's tool server carry no card, since that server answers with text only
- The renderer registers as a side effect of importing the module: without the import, factory calls fall back to the default row
- An action missing from the verb table shows its raw name, so old transcripts keep rendering
- Arguments without an action, or with tasks lacking a key or title, are left to the next renderer
- A wave task without a model shows as `big`
- A finished row shows the first line of the result at its right; the duration appears only when there is none

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](../conversation/tools/RowFigures.tsx.md)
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
| [`ActivityRow`](#interface-ActivityRow) | function | ×1 | ×2 | The default tool row's header (`tools/ToolCallRow.tsx`) with a custom summary and details; collapsed at first. | `src/frontend/features/pi/FactoryTool.tsx:37-75` |
| [`ResultDisclosure`](#interface-ResultDisclosure) | function | ×1 | ×1 | The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it. | `src/frontend/features/pi/FactoryTool.tsx:78-87` |
| [`resultText`](#interface-resultText) | function | ×0 | ×0 | The text blocks of a run's result joined, null before it has one. | `src/frontend/features/pi/FactoryTool.tsx:21-24` |

<a id="interface-ActivityRow"></a>

**`ActivityRow`** · `src/frontend/features/pi/FactoryTool.tsx:37-75` · function · ×1 files · ×2 uses

```tsx
export function ActivityRow({ run, icon: Icon, tool, summary, status, children }: ActivityRowProps)
```

The default tool row's header (`tools/ToolCallRow.tsx`) with a custom summary and details; collapsed at first.

<a id="interface-ResultDisclosure"></a>

**`ResultDisclosure`** · `src/frontend/features/pi/FactoryTool.tsx:78-87` · function · ×1 files · ×1 uses

```tsx
export function ResultDisclosure({ run, render }: { run: ToolRun | undefined; render?: (text: string) => ReactNode })
```

The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it.

<a id="interface-resultText"></a>

**`resultText`** · `src/frontend/features/pi/FactoryTool.tsx:21-24` · function · ×0 files · ×0 uses

```tsx
export function resultText(run: ToolRun | undefined): string | null
```

The text blocks of a run's result joined, null before it has one.
