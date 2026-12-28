# `src/frontend/features/pi/BtwPanel.tsx`

File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed.

A `/btw` question is asked beside a thread and answered in a fork of it. This view draws those forks and hands follow-up, cancel and dismiss back to the caller.

Consumes:
- The thread's side-question forks, oldest first; the last one is treated as current
- Why earlier side questions could not be read, or null

Provides:
- A pinned file panel tab that exists only while there is a side question or a read error, revealed by each new question
- The tab's id, for callers that address the tab

Invariants:
- The follow-up input is disabled while the current question streams
- Closing the tab, its close button and Escape in the input all dismiss the current side question, not just hide it

State:
- The follow-up draft, reset when another side question becomes current

Facts:
- Closing the tab also dismisses the read error; the close button and Escape do not
- An earlier side question whose first answer failed shows no error in the collapsed list; only its follow-ups' errors show there

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BTW_TAB_ID`](#interface-BTW_TAB_ID) | constant | ×1 | ×1 |  | `src/frontend/features/pi/BtwPanel.tsx:13` |
| [`BtwActions`](#interface-BtwActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/BtwPanel.tsx:15-20` |
| [`BtwTab`](#interface-BtwTab) | function | ×1 | ×1 | The panel as a tab, there while it has something to show. Closing it dismisses the read error and the newest side… | `src/frontend/features/pi/BtwPanel.tsx:67-82` |
| [`BtwPanel`](#interface-BtwPanel) | function | ×0 | ×0 |  | `src/frontend/features/pi/BtwPanel.tsx:84-130` |

<a id="interface-BTW_TAB_ID"></a>

**`BTW_TAB_ID`** · `src/frontend/features/pi/BtwPanel.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const BTW_TAB_ID
```

<a id="interface-BtwActions"></a>

**`BtwActions`** · `src/frontend/features/pi/BtwPanel.tsx:15-20` · interface · ×1 files · ×1 uses

```tsx
export interface BtwActions
```

<a id="interface-BtwTab"></a>

**`BtwTab`** · `src/frontend/features/pi/BtwPanel.tsx:67-82` · function · ×1 files · ×1 uses

```tsx
export function BtwTab(props: BtwProps)
```

The panel as a tab, there while it has something to show. Closing it dismisses the read error and the newest side question.

<a id="interface-BtwPanel"></a>

**`BtwPanel`** · `src/frontend/features/pi/BtwPanel.tsx:84-130` · function · ×0 files · ×0 uses

```tsx
export function BtwPanel({ threads, readError, actions, fileLinks }: BtwProps)
```
