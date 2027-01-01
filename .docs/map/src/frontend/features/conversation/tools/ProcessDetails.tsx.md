# `src/frontend/features/conversation/tools/ProcessDetails.tsx`

The folded "Process details" line that hides an agent turn's reasoning and non-read tool calls behind their counts.

The agent thread transcript uses it to keep the answer in view while the steps that led to it stay one click away. A collapsed turn shows the counts alone, without a toggle.

Consumes:
- Message and tool call counts from the caller

Provides:
- Content that is rendered only while the fold is open, through a render function
- A way for the caller to hold the fold open

State:
- Whether the user opened the fold, local to the component

Facts:
- While held open by the caller, clicks still flip the user's own state, which shows once the hold ends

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
| [`ProcessDetails`](#interface-ProcessDetails) | function | ×1 | ×2 | `children` renders only while expanded, `folded` below the toggle only while not; `forceOpen` holds it open. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-53` |
| [`ProcessSummary`](#interface-ProcessSummary) | function | ×1 | ×1 | A collapsed turn's counts alone, with nothing to open. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` |

<a id="interface-ProcessDetails"></a>

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-53` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, folded, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; folded?: ReactNode; children: () => ReactNode }): JSX.Element
```

`children` renders only while expanded, `folded` below the toggle only while not; `forceOpen` holds it open.

<a id="interface-ProcessSummary"></a>

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

A collapsed turn's counts alone, with nothing to open.
