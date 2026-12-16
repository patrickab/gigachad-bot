# `src/frontend/features/pi/BtwPanel.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BtwTab`](#interface-BtwTab) | function | ×1 | ×1 | The `/btw` conversation as a tab of the tab's file panel, present while a thread exists. | `src/frontend/features/pi/BtwPanel.tsx:61-71` |
| [`BtwActions`](#interface-BtwActions) | interface | ×0 | ×0 |  | `src/frontend/features/pi/BtwPanel.tsx:14-18` |
| [`BtwPanel`](#interface-BtwPanel) | function | ×0 | ×0 | The `/btw` side questions: the newest thread (question, streaming answer, follow-ups, a follow-up input, Stop while it… | `src/frontend/features/pi/BtwPanel.tsx:77-121` |

<a id="interface-BtwTab"></a>

**`BtwTab`** · `src/frontend/features/pi/BtwPanel.tsx:61-71` · function · ×1 files · ×1 uses

```tsx
export function BtwTab({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks })
```

The `/btw` conversation as a tab of the tab's file panel, present while a thread exists.

- A new question shows the tab, its close dismisses the newest thread like the panel's own close

<a id="interface-BtwActions"></a>

**`BtwActions`** · `src/frontend/features/pi/BtwPanel.tsx:14-18` · interface · ×0 files · ×0 uses

```tsx
export interface BtwActions
```

<a id="interface-BtwPanel"></a>

**`BtwPanel`** · `src/frontend/features/pi/BtwPanel.tsx:77-121` · function · ×0 files · ×0 uses

```tsx
export function BtwPanel({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks })
```

The `/btw` side questions: the newest thread (question, streaming answer, follow-ups, a follow-up input,
Stop while it streams, close to dismiss it), older ones collapsed. A thin client of the `btw` extension's state.
