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
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BtwActions`](#interface-BtwActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/BtwPanel.tsx:19-23` |
| [`BtwTab`](#interface-BtwTab) | function | ×1 | ×1 | The `/btw` conversation as a tab of the tab's file panel, present while a thread exists. | `src/frontend/features/pi/BtwPanel.tsx:67-77` |
| [`BtwPanel`](#interface-BtwPanel) | function | ×0 | ×0 | The `/btw` side questions: the newest thread (question, streaming answer, follow-ups, a follow-up input, Stop while it… | `src/frontend/features/pi/BtwPanel.tsx:84-128` |

<a id="interface-BtwActions"></a>

**`BtwActions`** · `src/frontend/features/pi/BtwPanel.tsx:19-23` · interface · ×1 files · ×1 uses

```tsx
export interface BtwActions
```

<a id="interface-BtwTab"></a>

**`BtwTab`** · `src/frontend/features/pi/BtwPanel.tsx:67-77` · function · ×1 files · ×1 uses

```tsx
export function BtwTab({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks })
```

The `/btw` conversation as a tab of the tab's file panel, present while a thread exists.

- Questions read back after a reload show it too, so whoever asks a new one uncovers the panel
- A new question shows the tab, its close dismisses the newest thread like the panel's own close

<a id="interface-BtwPanel"></a>

**`BtwPanel`** · `src/frontend/features/pi/BtwPanel.tsx:84-128` · function · ×0 files · ×0 uses

```tsx
export function BtwPanel({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks })
```

The `/btw` side questions: the newest thread (question, streaming answer, follow-ups, a follow-up input,
Stop while it streams, close to dismiss it), older ones collapsed. Draws what `btw.ts` reads from a thread's
side-question forks; `actions` act on them.
