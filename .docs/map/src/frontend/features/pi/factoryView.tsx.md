# `src/frontend/features/pi/factoryView.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryEvent`](#interface-FactoryEvent) | function | ×2 | ×2 | One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers. | `src/frontend/features/pi/factoryView.tsx:107-136` |
| [`FactoryView`](#interface-FactoryView) | interface | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:22-31` |
| [`FactoryViewProvider`](#interface-FactoryViewProvider) | constant | ×1 | ×2 | Provided by the transcript: keep its value stable, every factory event of the tab reads it. | `src/frontend/features/pi/factoryView.tsx:61` |
| [`createNoticeKeys`](#interface-createNoticeKeys) | function | ×1 | ×1 |  | `src/frontend/features/pi/factoryView.tsx:40-54` |
| [`useTabAgentText`](#interface-useTabAgentText) | function | ×1 | ×1 | The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal. | `src/frontend/features/pi/factoryView.tsx:83-96` |
| [`FACTORY_VIEW_STORAGE_KEY`](#interface-FACTORY_VIEW_STORAGE_KEY) | constant | ×0 | ×0 | sessionStorage key prefix of a tab's switch, the tab id follows. | `src/frontend/features/pi/factoryView.tsx:20` |
| [`NoticeKeys`](#interface-NoticeKeys) | interface | ×0 | ×0 | The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes. | `src/frontend/features/pi/factoryView.tsx:34-38` |

<a id="interface-FactoryEvent"></a>

**`FactoryEvent`** · `src/frontend/features/pi/factoryView.tsx:107-136` · function · ×2 files · ×2 uses

```tsx
export function FactoryEvent({ card, text, noticeKey }: FactoryEventProps)
```

One factory event: its card, or the agent's text; a switch on its row flips it, a decision links to what it answers.

<a id="interface-FactoryView"></a>

**`FactoryView`** · `src/frontend/features/pi/factoryView.tsx:22-31` · interface · ×1 files · ×1 uses

```tsx
export interface FactoryView
```

<a id="interface-FactoryViewProvider"></a>

**`FactoryViewProvider`** · `src/frontend/features/pi/factoryView.tsx:61` · constant · ×1 files · ×2 uses

```tsx
export const FactoryViewProvider
```

Provided by the transcript: keep its value stable, every factory event of the tab reads it.

<a id="interface-createNoticeKeys"></a>

**`createNoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:40-54` · function · ×1 files · ×1 uses

```tsx
export function createNoticeKeys(): NoticeKeys
```

<a id="interface-useTabAgentText"></a>

**`useTabAgentText`** · `src/frontend/features/pi/factoryView.tsx:83-96` · function · ×1 files · ×1 uses

```tsx
export function useTabAgentText(tabId: string | null, active: boolean): boolean
```

The tab's switch: Alt+V toggles it while `active`, from anywhere in the tab but a terminal.

<a id="interface-FACTORY_VIEW_STORAGE_KEY"></a>

**`FACTORY_VIEW_STORAGE_KEY`** · `src/frontend/features/pi/factoryView.tsx:20` · constant · ×0 files · ×0 uses

```tsx
export const FACTORY_VIEW_STORAGE_KEY
```

sessionStorage key prefix of a tab's switch, the tab id follows.

<a id="interface-NoticeKeys"></a>

**`NoticeKeys`** · `src/frontend/features/pi/factoryView.tsx:34-38` · interface · ×0 files · ×0 uses

```tsx
export interface NoticeKeys
```

The keys of a transcript's notices, kept in one object so its events re-render only when theirs comes or goes.
