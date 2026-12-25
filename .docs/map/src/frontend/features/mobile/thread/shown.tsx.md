# `src/frontend/features/mobile/thread/shown.tsx`

Opens what a phone agent session shows (widget, file, app preview) above the chat, through the page address.

Consumes:
- The `show` parameter of the thread page's address

Provides:
- The transcript card of a widget or file, disabled in a read-only transcript
- Opening adds a history entry, so the back gesture closes the view and a reload keeps it

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/features/mobile/screenTrail.ts`](../screenTrail.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](transcriptParts.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenShownContext`](#interface-OpenShownContext) | constant | ×1 | ×2 | Opens a shown widget or file; null for a transcript that is only read. | `src/frontend/features/mobile/thread/shown.tsx:44` |
| [`Shown`](#interface-Shown) | type | ×1 | ×1 |  | `src/frontend/features/mobile/thread/shown.tsx:14` |
| [`ShownCard`](#interface-ShownCard) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/shown.tsx:48-62` |
| [`useShown`](#interface-useShown) | function | ×1 | ×1 | What the thread's address shows above the chat, and how to open and close it. | `src/frontend/features/mobile/thread/shown.tsx:25-41` |

<a id="interface-OpenShownContext"></a>

**`OpenShownContext`** · `src/frontend/features/mobile/thread/shown.tsx:44` · constant · ×1 files · ×2 uses

```tsx
export const OpenShownContext
```

Opens a shown widget or file; null for a transcript that is only read.

<a id="interface-Shown"></a>

**`Shown`** · `src/frontend/features/mobile/thread/shown.tsx:14` · type · ×1 files · ×1 uses

```tsx
export type Shown
```

<a id="interface-ShownCard"></a>

**`ShownCard`** · `src/frontend/features/mobile/thread/shown.tsx:48-62` · function · ×1 files · ×2 uses

```tsx
export function ShownCard({ kind, id, title }: { kind: "widget" | "file"; id: string; title: string })
```

<a id="interface-useShown"></a>

**`useShown`** · `src/frontend/features/mobile/thread/shown.tsx:25-41` · function · ×1 files · ×1 uses

```tsx
export function useShown(): { shown: Shown | null; open: (shown: Shown) => void; close: () => void }
```

What the thread's address shows above the chat, and how to open and close it.
