# `src/frontend/features/pi/FactoryTool.tsx`

Shows an agent's calls to the agent factory in the transcript as readable rows or cards.

Agents start and steer background coding work through one `factory` tool. This file turns such a call into a readable line (what was asked, of which wave or task) with parameters and result behind it, instead of raw JSON. A settled result that carries a structured card is drawn as that card, other results show the row.

Consumes:
- The tool call's `action` string plus free parameters, and the run's text blocks and `details.card`
- The tool-renderer registry, in which the last word on how a call looks can be passed on with `next()`
- The row frame shared by all tool rows

Provides:
- The transcript rendering of `factory` tool calls, except those it leaves to the next renderer
- A result disclosure and a padded details box, reused by the memory tool

Invariants:
- A card replaces the row only once the run has finished without an error

Facts:
- Calls served by the factory's tool server carry no card, since that server answers with text only
- The renderer registers as a side effect of importing the module: without the import, factory calls fall back to the default row
- An action missing from the verb table shows its raw name, so old transcripts keep rendering
- Arguments without an action, or with tasks lacking a key or title, are left to the next renderer
- A wave task without a model shows as `big`
- A finished row shows the first line of the result at its right; the result size and duration show only when there is none
- The details' padding sits on an inner box, because padding on the collapsing panel would not animate to zero height

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/WholeOutput.tsx`](../../components/content/WholeOutput.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](../conversation/tools/RowFigures.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](../conversation/tools/ToolRowFrame.tsx.md)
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
| [`ResultDisclosure`](#interface-ResultDisclosure) | function | ×1 | ×1 | The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it. | `src/frontend/features/pi/FactoryTool.tsx:27-38` |
| [`RowDetails`](#interface-RowDetails) | function | ×1 | ×2 | The details of a factory or memory row, spaced inside the frame's panel. | `src/frontend/features/pi/FactoryTool.tsx:22-24` |

<a id="interface-ResultDisclosure"></a>

**`ResultDisclosure`** · `src/frontend/features/pi/FactoryTool.tsx:27-38` · function · ×1 files · ×1 uses

```tsx
export function ResultDisclosure({ run, render }: { run: ToolRun | undefined; render?: (text: string) => ReactNode })
```

The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it.

<a id="interface-RowDetails"></a>

**`RowDetails`** · `src/frontend/features/pi/FactoryTool.tsx:22-24` · function · ×1 files · ×2 uses

```tsx
export function RowDetails({ children }: { children: ReactNode })
```

The details of a factory or memory row, spaced inside the frame's panel.
