# `src/frontend/features/pi/factoryView.tsx`

Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card

Factory events reach an agent as text and a person as a card. This file draws an event in either form, lets Alt+V flip a whole tab, and adds the actions of an event: jump to what a decision answers, and answer an orchestrator's question in place.

Consumes:
- The checked factory card and the event's text
- The transcript's context: how to open a file, how to scroll to a notice, and which notices it holds
- The factory call `waves.message`, which delivers an answer to a wave's orchestrator
- The shared factory reads, to read the shown wave lists again after an answer

Provides:
- The rendering of one factory event for notices and tool results
- The per-tab switch between cards and agent text
- A subscribable set of notice keys, so an event re-renders only when its own answered notice comes or goes
- A sent answer updates the shown wave lists at once, without the rest after a factory notice

Invariants:
- The context value provided by the transcript must stay stable: every factory event of the tab reads it
- The link to an answered notice is offered only while that notice is in the transcript

State:
- The tab's switch is kept in sessionStorage per tab id; without storage it holds for the page only
- A card's own flip and a sent answer are component state and are gone after a reload

Facts:
- Alt+V is ignored when the key event comes from an element that takes every key, such as a terminal or the agent's browser
- A card's flip is relative to the tab's switch, so switching the tab also changes a flipped card
- It imports the card view and the card model from two files whose names differ only in case

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryEvent`](#interface-FactoryEvent) | function | ×2 | ×2 | One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers. | `src/frontend/features/pi/factoryView.tsx:109-138` |
| [`FactoryView`](#interface-FactoryView) | interface | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:24-33` |
| [`FactoryViewProvider`](#interface-FactoryViewProvider) | constant | ×1 | ×2 | Provided by the transcript: keep its value stable, every factory event of the tab reads it. | `src/frontend/features/pi/factoryView.tsx:63` |
| [`createNoticeKeys`](#interface-createNoticeKeys) | function | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:42-56` |
| [`useTabAgentText`](#interface-useTabAgentText) | function | ×1 | ×1 | The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal. | `src/frontend/features/pi/factoryView.tsx:85-98` |
| [`FACTORY_VIEW_STORAGE_KEY`](#interface-FACTORY_VIEW_STORAGE_KEY) | constant | ×0 | ×0 | sessionStorage key prefix of a tab's switch, the tab id follows. | `src/frontend/features/pi/factoryView.tsx:22` |
| [`NoticeKeys`](#interface-NoticeKeys) | interface | ×0 | ×0 | The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes. | `src/frontend/features/pi/factoryView.tsx:36-40` |

<a id="interface-FactoryEvent"></a>

**`FactoryEvent`** · `src/frontend/features/pi/factoryView.tsx:109-138` · function · ×2 files · ×2 uses

```tsx
export function FactoryEvent({ card, text, noticeKey }: FactoryEventProps)
```

One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers.

<a id="interface-FactoryView"></a>

**`FactoryView`** · `src/frontend/features/pi/factoryView.tsx:24-33` · interface · ×1 files · ×1 uses

```tsx
export interface FactoryView
```

<a id="interface-FactoryViewProvider"></a>

**`FactoryViewProvider`** · `src/frontend/features/pi/factoryView.tsx:63` · constant · ×1 files · ×2 uses

```tsx
export const FactoryViewProvider
```

Provided by the transcript: keep its value stable, every factory event of the tab reads it.

<a id="interface-createNoticeKeys"></a>

**`createNoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:42-56` · function · ×1 files · ×1 uses

```tsx
export function createNoticeKeys(): NoticeKeys
```

<a id="interface-useTabAgentText"></a>

**`useTabAgentText`** · `src/frontend/features/pi/factoryView.tsx:85-98` · function · ×1 files · ×1 uses

```tsx
export function useTabAgentText(tabId: string | null, active: boolean): boolean
```

The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal.

<a id="interface-FACTORY_VIEW_STORAGE_KEY"></a>

**`FACTORY_VIEW_STORAGE_KEY`** · `src/frontend/features/pi/factoryView.tsx:22` · constant · ×0 files · ×0 uses

```tsx
export const FACTORY_VIEW_STORAGE_KEY
```

sessionStorage key prefix of a tab's switch, the tab id follows.

<a id="interface-NoticeKeys"></a>

**`NoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:36-40` · interface · ×0 files · ×0 uses

```tsx
export interface NoticeKeys
```

The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes.
