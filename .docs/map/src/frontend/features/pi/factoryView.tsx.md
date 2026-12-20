# `src/frontend/features/pi/factoryView.tsx`

The Pi tab's factory view switch and the factory event cards and notices of a transcript.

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
| [`FactoryEvent`](#interface-FactoryEvent) | function | ×2 | ×2 | One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers. | `src/frontend/features/pi/factoryView.tsx:108-137` |
| [`FactoryView`](#interface-FactoryView) | interface | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:23-32` |
| [`FactoryViewProvider`](#interface-FactoryViewProvider) | constant | ×1 | ×2 | Provided by the transcript: keep its value stable, every factory event of the tab reads it. | `src/frontend/features/pi/factoryView.tsx:62` |
| [`createNoticeKeys`](#interface-createNoticeKeys) | function | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:41-55` |
| [`useTabAgentText`](#interface-useTabAgentText) | function | ×1 | ×1 | The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal. | `src/frontend/features/pi/factoryView.tsx:84-97` |
| [`FACTORY_VIEW_STORAGE_KEY`](#interface-FACTORY_VIEW_STORAGE_KEY) | constant | ×0 | ×0 | sessionStorage key prefix of a tab's switch, the tab id follows. | `src/frontend/features/pi/factoryView.tsx:21` |
| [`NoticeKeys`](#interface-NoticeKeys) | interface | ×0 | ×0 | The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes. | `src/frontend/features/pi/factoryView.tsx:35-39` |

<a id="interface-FactoryEvent"></a>

**`FactoryEvent`** · `src/frontend/features/pi/factoryView.tsx:108-137` · function · ×2 files · ×2 uses

```tsx
export function FactoryEvent({ card, text, noticeKey }: FactoryEventProps)
```

One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers.

<a id="interface-FactoryView"></a>

**`FactoryView`** · `src/frontend/features/pi/factoryView.tsx:23-32` · interface · ×1 files · ×1 uses

```tsx
export interface FactoryView
```

<a id="interface-FactoryViewProvider"></a>

**`FactoryViewProvider`** · `src/frontend/features/pi/factoryView.tsx:62` · constant · ×1 files · ×2 uses

```tsx
export const FactoryViewProvider
```

Provided by the transcript: keep its value stable, every factory event of the tab reads it.

<a id="interface-createNoticeKeys"></a>

**`createNoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:41-55` · function · ×1 files · ×1 uses

```tsx
export function createNoticeKeys(): NoticeKeys
```

<a id="interface-useTabAgentText"></a>

**`useTabAgentText`** · `src/frontend/features/pi/factoryView.tsx:84-97` · function · ×1 files · ×1 uses

```tsx
export function useTabAgentText(tabId: string | null, active: boolean): boolean
```

The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal.

<a id="interface-FACTORY_VIEW_STORAGE_KEY"></a>

**`FACTORY_VIEW_STORAGE_KEY`** · `src/frontend/features/pi/factoryView.tsx:21` · constant · ×0 files · ×0 uses

```tsx
export const FACTORY_VIEW_STORAGE_KEY
```

sessionStorage key prefix of a tab's switch, the tab id follows.

<a id="interface-NoticeKeys"></a>

**`NoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:35-39` · interface · ×0 files · ×0 uses

```tsx
export interface NoticeKeys
```

The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes.
