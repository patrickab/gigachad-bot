# `src/frontend/features/mobile/drafts.ts`

Keeps the unsent message of each phone conversation, with its attached files and the one being sent.

Drafts live outside the screens, so leaving a screen or a late failing send loses nothing.

Consumes:
- Browser storage for the text

Provides:
- One send at a time per draft; a rejected message returns in front of what was typed since

State:
- Drafts in module memory; only their text is also stored on the device, files are lost with the page

Facts:
- A rejected send cancels the running `send` and `new_session` performance records, since no view will paint their steps

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileComposer.tsx`](MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](chat/newChat.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DraftMessage`](#interface-DraftMessage) | interface | ×4 | ×6 |  | `src/frontend/features/mobile/drafts.ts:13-16` |
| [`useDraft`](#interface-useDraft) | function | ×3 | ×4 |  | `src/frontend/features/mobile/drafts.ts:97-100` |
| [`addToDraft`](#interface-addToDraft) | function | ×2 | ×3 | Join `added` to the draft, in front of it or after it. | `src/frontend/features/mobile/drafts.ts:49-54` |
| [`readDraft`](#interface-readDraft) | function | ×2 | ×3 |  | `src/frontend/features/mobile/drafts.ts:33-39` |
| [`submitDraft`](#interface-submitDraft) | function | ×2 | ×2 | Send the draft unless one is on its way. A rejection of `send` puts the message back in front, with the reason. | `src/frontend/features/mobile/drafts.ts:67-82` |
| [`seedDraft`](#interface-seedDraft) | function | ×1 | ×1 | Put a link's `text` into the draft: after what the user typed there, in place of an earlier link's text left as it was. | `src/frontend/features/mobile/drafts.ts:59-64` |
| [`updateDraft`](#interface-updateDraft) | function | ×1 | ×2 |  | `src/frontend/features/mobile/drafts.ts:41-46` |
| [`Draft`](#interface-Draft) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/drafts.ts:18-23` |

<a id="interface-DraftMessage"></a>

**`DraftMessage`** · `src/frontend/features/mobile/drafts.ts:13-16` · interface · ×4 files · ×6 uses

```ts
export interface DraftMessage
```

<a id="interface-useDraft"></a>

**`useDraft`** · `src/frontend/features/mobile/drafts.ts:97-100` · function · ×3 files · ×4 uses

```ts
export function useDraft(key: string): Draft
```

<a id="interface-addToDraft"></a>

**`addToDraft`** · `src/frontend/features/mobile/drafts.ts:49-54` · function · ×2 files · ×3 uses

```ts
export function addToDraft(key: string, added: DraftMessage, place: "front" | "end")
```

Join `added` to the draft, in front of it or after it.

<a id="interface-readDraft"></a>

**`readDraft`** · `src/frontend/features/mobile/drafts.ts:33-39` · function · ×2 files · ×3 uses

```ts
export function readDraft(key: string): Draft
```

<a id="interface-submitDraft"></a>

**`submitDraft`** · `src/frontend/features/mobile/drafts.ts:67-82` · function · ×2 files · ×2 uses

```ts
export async function submitDraft(key: string, send: (message: DraftMessage) => Promise<void>)
```

Send the draft unless one is on its way. A rejection of `send` puts the message back in front, with the reason.

<a id="interface-seedDraft"></a>

**`seedDraft`** · `src/frontend/features/mobile/drafts.ts:59-64` · function · ×1 files · ×1 uses

```ts
export function seedDraft(key: string, text: string)
```

Put a link's `text` into the draft: after what the user typed there, in place of an earlier link's text left as it was.

<a id="interface-updateDraft"></a>

**`updateDraft`** · `src/frontend/features/mobile/drafts.ts:41-46` · function · ×1 files · ×2 uses

```ts
export function updateDraft(key: string, change: Partial<Draft>)
```

<a id="interface-Draft"></a>

**`Draft`** · `src/frontend/features/mobile/drafts.ts:18-23` · interface · ×0 files · ×0 uses

```ts
export interface Draft extends DraftMessage
```
