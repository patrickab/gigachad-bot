# `src/frontend/features/conversation/tools/DiffView.tsx`

Ported from kahme247/ompweb components/MessageView-diff-view.tsx (MIT, Copyright (c) 2026 agegr).

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/patch.ts`](patch.ts.md)
- [`src/frontend/features/conversation/tools/tools.css`](tools.css.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/tools/DiffView.tsx`](../../pi/tools/DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PairedResult`](#interface-PairedResult) | function | ×2 | ×2 | Plain tool output text, red when the tool failed. | `src/frontend/features/conversation/tools/DiffView.tsx:81-87` |
| [`PairedDiffResult`](#interface-PairedDiffResult) | function | ×1 | ×1 | Side-by-side view of a diff, falling back to coloured patch lines when the text does not parse. | `src/frontend/features/conversation/tools/DiffView.tsx:20-47` |
| [`getResultDiff`](#interface-getResultDiff) | function | ×1 | ×1 | Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff). | `src/frontend/features/conversation/tools/DiffView.tsx:10-15` |

<a id="interface-PairedResult"></a>

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:81-87` · function · ×2 files · ×2 uses

```tsx
export function PairedResult({ text, isEmpty, isError }: { text: string; isEmpty: boolean; isError: boolean })
```

Plain tool output text, red when the tool failed.

<a id="interface-PairedDiffResult"></a>

**`PairedDiffResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:20-47` · function · ×1 files · ×1 uses

```tsx
export function PairedDiffResult({ text }: { text: string })
```

Side-by-side view of a diff, falling back to coloured patch lines when the text does not parse.

<a id="interface-getResultDiff"></a>

**`getResultDiff`** · `src/frontend/features/conversation/tools/DiffView.tsx:10-15` · function · ×1 files · ×1 uses

```tsx
export function getResultDiff(details: unknown): string | null
```

Diff text a tool result carries: `details.patch` (unified) first, else `details.diff` (unified or Pi's display diff).
