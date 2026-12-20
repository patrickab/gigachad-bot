# `src/frontend/features/conversation/tools/ProcessDetails.tsx`

Ported from kahme247/ompweb components/ChatWindow-transcript-group-row.tsx (MIT, Copyright (c) 2026 agegr).

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProcessDetails`](#interface-ProcessDetails) | function | ×1 | ×2 | Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds… | `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` |
| [`ProcessSummary`](#interface-ProcessSummary) | function | ×1 | ×1 | One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` |

<a id="interface-ProcessDetails"></a>

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; children: () => ReactNode }): JSX.Element
```

Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds it open.

<a id="interface-ProcessSummary"></a>

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn.
