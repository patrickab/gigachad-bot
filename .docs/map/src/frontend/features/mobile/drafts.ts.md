# `src/frontend/features/mobile/drafts.ts`

Keeps the unsent message of each phone conversation, with its files, model and the one being sent

Drafts live outside the screens, so leaving a screen or a late failing send loses nothing.

Consumes:
- Browser storage for text and model, the text under the phone's draft prefix from the shared draft store module

Provides:
- Sending a draft, one at a time; a rejected message returns in front of what was typed since, with the reason
- Sending a message that was not typed into the draft, such as a new thread's first shell command, with the same sending state and failure handling
- A model and a send-on-open mark for a conversation not yet opened
- The draft key of an agent thread, and forgetting a draft with its stored text and model
- Reading a draft whole, or one part of it so that a screen renders only when that part changes

Invariants:
- A draft still waiting to be sent on open must not be dropped from memory when its last subscriber leaves, or the send is lost
- A selector of one part of a draft must not build a new object on each call

State:
- Drafts in module memory; text and model are also stored on the device, files and the send-on-open mark are lost with the page

Facts:
- Only `submitDraft` refuses while a message is on its way; `submitMessage` does not check and replaces the one on its way
- The desktop's agent panel of a factory task writes the stored text of `task:<id>` too; a draft already held in memory here is not read again
- A rejected send cancels the running `send` and `new_session` performance records, since no view will paint their steps

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/lib/draftStore.ts`](../../lib/draftStore.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileComposer.tsx`](MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](chat/newChat.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DraftMessage`](#interface-DraftMessage) | interface | ×4 | ×6 |  | `src/frontend/features/mobile/drafts.ts:11-14` |
| [`updateDraft`](#interface-updateDraft) | function | ×4 | ×5 |  | `src/frontend/features/mobile/drafts.ts:51-57` |
| [`addToDraft`](#interface-addToDraft) | function | ×3 | ×4 |  | `src/frontend/features/mobile/drafts.ts:64-69` |
| [`readDraft`](#interface-readDraft) | function | ×3 | ×4 |  | `src/frontend/features/mobile/drafts.ts:36-49` |
| [`threadDraftKey`](#interface-threadDraftKey) | constant | ×3 | ×5 |  | `src/frontend/features/mobile/drafts.ts:32` |
| [`submitDraft`](#interface-submitDraft) | function | ×2 | ×2 | Send the draft unless a message is on its way. | `src/frontend/features/mobile/drafts.ts:82-87` |
| [`useDraft`](#interface-useDraft) | function | ×2 | ×2 |  | `src/frontend/features/mobile/drafts.ts:117-119` |
| [`Draft`](#interface-Draft) | interface | ×1 | ×2 |  | `src/frontend/features/mobile/drafts.ts:16-24` |
| [`forgetDraft`](#interface-forgetDraft) | function | ×1 | ×2 | Drop the text, model and files of `key`, on the device too. | `src/frontend/features/mobile/drafts.ts:60-62` |
| [`seedDraft`](#interface-seedDraft) | function | ×1 | ×1 | Put a link's `text` into the draft: after what the user typed there, in place of an earlier link's text left as it was. | `src/frontend/features/mobile/drafts.ts:74-79` |
| [`submitMessage`](#interface-submitMessage) | function | ×1 | ×1 | Send `outgoing` as the message on its way. A rejection of `send` puts it back in front of the draft, with the reason. | `src/frontend/features/mobile/drafts.ts:90-102` |
| [`useDraftPart`](#interface-useDraftPart) | function | ×1 | ×3 | What `select` reads of the draft, rendering only when that changes; it must not build a new object. | `src/frontend/features/mobile/drafts.ts:122-125` |

<a id="interface-DraftMessage"></a>

**`DraftMessage`** · `src/frontend/features/mobile/drafts.ts:11-14` · interface · ×4 files · ×6 uses

```ts
export interface DraftMessage
```

<a id="interface-updateDraft"></a>

**`updateDraft`** · `src/frontend/features/mobile/drafts.ts:51-57` · function · ×4 files · ×5 uses

```ts
export function updateDraft(key: string, change: Partial<Draft>)
```

<a id="interface-addToDraft"></a>

**`addToDraft`** · `src/frontend/features/mobile/drafts.ts:64-69` · function · ×3 files · ×4 uses

```ts
export function addToDraft(key: string, added: DraftMessage, place: "front" | "end")
```

<a id="interface-readDraft"></a>

**`readDraft`** · `src/frontend/features/mobile/drafts.ts:36-49` · function · ×3 files · ×4 uses

```ts
export function readDraft(key: string): Draft
```

<a id="interface-threadDraftKey"></a>

**`threadDraftKey`** · `src/frontend/features/mobile/drafts.ts:32` · constant · ×3 files · ×5 uses

```ts
export const threadDraftKey
```

<a id="interface-submitDraft"></a>

**`submitDraft`** · `src/frontend/features/mobile/drafts.ts:82-87` · function · ×2 files · ×2 uses

```ts
export async function submitDraft(key: string, send: (message: DraftMessage) => Promise<void>)
```

Send the draft unless a message is on its way.

<a id="interface-useDraft"></a>

**`useDraft`** · `src/frontend/features/mobile/drafts.ts:117-119` · function · ×2 files · ×2 uses

```ts
export function useDraft(key: string): Draft
```

<a id="interface-Draft"></a>

**`Draft`** · `src/frontend/features/mobile/drafts.ts:16-24` · interface · ×1 files · ×2 uses

```ts
export interface Draft extends DraftMessage
```

<a id="interface-forgetDraft"></a>

**`forgetDraft`** · `src/frontend/features/mobile/drafts.ts:60-62` · function · ×1 files · ×2 uses

```ts
export function forgetDraft(key: string)
```

Drop the text, model and files of `key`, on the device too.

<a id="interface-seedDraft"></a>

**`seedDraft`** · `src/frontend/features/mobile/drafts.ts:74-79` · function · ×1 files · ×1 uses

```ts
export function seedDraft(key: string, text: string)
```

Put a link's `text` into the draft: after what the user typed there, in place of an earlier link's text left as it was.

<a id="interface-submitMessage"></a>

**`submitMessage`** · `src/frontend/features/mobile/drafts.ts:90-102` · function · ×1 files · ×1 uses

```ts
export async function submitMessage(key: string, outgoing: DraftMessage, send: (message: DraftMessage) => Promise<void>)
```

Send `outgoing` as the message on its way. A rejection of `send` puts it back in front of the draft, with the reason.

<a id="interface-useDraftPart"></a>

**`useDraftPart`** · `src/frontend/features/mobile/drafts.ts:122-125` · function · ×1 files · ×3 uses

```ts
export function useDraftPart<Part>(key: string, select: (draft: Draft) => Part): Part
```

What `select` reads of the draft, rendering only when that changes; it must not build a new object.
