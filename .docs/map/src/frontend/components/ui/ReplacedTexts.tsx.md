# `src/frontend/components/ui/ReplacedTexts.tsx`

Messages with the user's text that a file does not hold, to copy it from: another writer changed the same lines, or a…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../../app/_components/App.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](../../features/editor/useMarkdownDocument.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReplacedTexts`](#interface-ReplacedTexts) | function | ×1 | ×1 | All open messages, rendered once for the whole app. | `src/frontend/components/ui/ReplacedTexts.tsx:52-60` |
| [`offerLostText`](#interface-offerLostText) | function | ×1 | ×2 | Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone. | `src/frontend/components/ui/ReplacedTexts.tsx:26-28` |
| [`offerReplacedText`](#interface-offerReplacedText) | function | ×1 | ×2 | Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed… | `src/frontend/components/ui/ReplacedTexts.tsx:42-47` |
| [`linesReplacedBy`](#interface-linesReplacedBy) | function | ×0 | ×0 | The lines of `mine` from the first to the last one that differs from `theirs`. | `src/frontend/components/ui/ReplacedTexts.tsx:31-39` |

<a id="interface-ReplacedTexts"></a>

**`ReplacedTexts`** · `src/frontend/components/ui/ReplacedTexts.tsx:52-60` · function · ×1 files · ×1 uses

```tsx
export function ReplacedTexts()
```

All open messages, rendered once for the whole app.

<a id="interface-offerLostText"></a>

**`offerLostText`** · `src/frontend/components/ui/ReplacedTexts.tsx:26-28` · function · ×1 files · ×2 uses

```tsx
export function offerLostText(path: string, text: string, reason: LossReason): void
```

Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone.

<a id="interface-offerReplacedText"></a>

**`offerReplacedText`** · `src/frontend/components/ui/ReplacedTexts.tsx:42-47` · function · ×1 files · ×2 uses

```tsx
export function offerReplacedText(path: string, mine: string, theirs: string): boolean
```

Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed lines.

<a id="interface-linesReplacedBy"></a>

**`linesReplacedBy`** · `src/frontend/components/ui/ReplacedTexts.tsx:31-39` · function · ×0 files · ×0 uses

```tsx
export function linesReplacedBy(theirs: string, mine: string): string
```

The lines of `mine` from the first to the last one that differs from `theirs`.
