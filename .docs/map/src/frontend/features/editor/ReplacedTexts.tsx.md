# `src/frontend/features/editor/ReplacedTexts.tsx`

Messages with the user's text that another writer's change to the same lines replaced, to copy it from. They outlive…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../../app/_components/App.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](useMarkdownDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReplacedTexts`](#interface-ReplacedTexts) | function | ×1 | ×1 | All open messages, rendered once for the whole app. | `src/frontend/features/editor/ReplacedTexts.tsx:40-48` |
| [`offerReplacedText`](#interface-offerReplacedText) | function | ×1 | ×2 | Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed… | `src/frontend/features/editor/ReplacedTexts.tsx:30-35` |
| [`linesReplacedBy`](#interface-linesReplacedBy) | function | ×0 | ×0 | The lines of `mine` from the first to the last one that differs from `theirs`. | `src/frontend/features/editor/ReplacedTexts.tsx:19-27` |

<a id="interface-ReplacedTexts"></a>

**`ReplacedTexts`** · `src/frontend/features/editor/ReplacedTexts.tsx:40-48` · function · ×1 files · ×1 uses

```tsx
export function ReplacedTexts()
```

All open messages, rendered once for the whole app.

<a id="interface-offerReplacedText"></a>

**`offerReplacedText`** · `src/frontend/features/editor/ReplacedTexts.tsx:30-35` · function · ×1 files · ×2 uses

```tsx
export function offerReplacedText(path: string, mine: string, theirs: string): boolean
```

Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed lines.

<a id="interface-linesReplacedBy"></a>

**`linesReplacedBy`** · `src/frontend/features/editor/ReplacedTexts.tsx:19-27` · function · ×0 files · ×0 uses

```tsx
export function linesReplacedBy(theirs: string, mine: string): string
```

The lines of `mine` from the first to the last one that differs from `theirs`.
