# `src/frontend/features/chat/composer/composerChips.ts`

Stores labeled pieces of text staged for a conversation's next message, such as a selection or large paste.

Any feature can stage text for a conversation without access to its message box: it needs only the conversation's key. The message box shows the staged pieces and appends them to the message on send.

Consumes:
- The same conversation key the unsent text is kept under

Provides:
- Staging, editing and removing text for a conversation from anywhere in the app
- The final message text: the draft followed by each chip's text verbatim
- The rule for when a paste is too large for the draft

Invariants:
- Every write goes through the module's setter, which updates cache, storage and listeners together, except that a message box without a key deletes its cached chips directly on unmount
- A conversation's chips keep the same array until they change, which React's store subscription needs

State:
- A module-level cache, persisted in `localStorage` under `gigachad:chips:<key>`

Facts:
- A chip the browser storage refuses stays in memory for this tab and is still sent
- A message box without a key keeps its chips in memory and drops them on unmount
- Another browser tab's changes are not picked up once a key was read, unlike the draft's

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../ChatContainer.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/TextChip.tsx`](TextChip.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stageChip`](#interface-stageChip) | function | ×3 | ×4 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/chat/composer/composerChips.ts:79-83` |
| [`useComposerChips`](#interface-useComposerChips) | function | ×2 | ×2 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/chat/composer/composerChips.ts:126-143` |
| [`withChips`](#interface-withChips) | function | ×2 | ×2 | `draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped. | `src/frontend/features/chat/composer/composerChips.ts:114-116` |
| [`ComposerChip`](#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/composerChips.ts:22-26` |
| [`clearChips`](#interface-clearChips) | function | ×1 | ×1 | Drop every chip of `conversationKey`, e.g. once they are sent. | `src/frontend/features/chat/composer/composerChips.ts:101-103` |
| [`largePasteChip`](#interface-largePasteChip) | function | ×1 | ×1 | The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line. | `src/frontend/features/chat/composer/composerChips.ts:119-123` |
| [`moveChips`](#interface-moveChips) | function | ×1 | ×1 | Move the chips of `from` behind those of `to`. | `src/frontend/features/chat/composer/composerChips.ts:106-111` |
| [`stagedChips`](#interface-stagedChips) | function | ×1 | ×1 | The chips staged above the composer of `conversationKey`. | `src/frontend/features/chat/composer/composerChips.ts:96-98` |
| [`LARGE_PASTE_CHARS`](#interface-LARGE_PASTE_CHARS) | constant | ×0 | ×0 | A paste longer than this many characters or lines becomes a chip instead of filling the draft. | `src/frontend/features/chat/composer/composerChips.ts:32` |
| [`LARGE_PASTE_LINES`](#interface-LARGE_PASTE_LINES) | constant | ×0 | ×0 |  | `src/frontend/features/chat/composer/composerChips.ts:33` |
| [`removeChip`](#interface-removeChip) | function | ×0 | ×0 | Drop the chip `id` from `conversationKey`. | `src/frontend/features/chat/composer/composerChips.ts:91-93` |
| [`updateChipText`](#interface-updateChipText) | function | ×0 | ×0 | Replace the text of chip `id`, e.g. after the user edited a pasted text. | `src/frontend/features/chat/composer/composerChips.ts:86-88` |

<a id="interface-stageChip"></a>

**`stageChip`** · `src/frontend/features/chat/composer/composerChips.ts:79-83` · function · ×3 files · ×4 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

<a id="interface-useComposerChips"></a>

**`useComposerChips`** · `src/frontend/features/chat/composer/composerChips.ts:126-143` · function · ×2 files · ×2 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.

<a id="interface-withChips"></a>

**`withChips`** · `src/frontend/features/chat/composer/composerChips.ts:114-116` · function · ×2 files · ×2 uses

```ts
export function withChips(draft: string, chips: readonly ComposerChip[]): string
```

`draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped.

<a id="interface-ComposerChip"></a>

**`ComposerChip`** · `src/frontend/features/chat/composer/composerChips.ts:22-26` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

<a id="interface-clearChips"></a>

**`clearChips`** · `src/frontend/features/chat/composer/composerChips.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function clearChips(conversationKey: string): void
```

Drop every chip of `conversationKey`, e.g. once they are sent.

<a id="interface-largePasteChip"></a>

**`largePasteChip`** · `src/frontend/features/chat/composer/composerChips.ts:119-123` · function · ×1 files · ×1 uses

```ts
export function largePasteChip(text: string): { label: string; text: string } | null
```

The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line.

<a id="interface-moveChips"></a>

**`moveChips`** · `src/frontend/features/chat/composer/composerChips.ts:106-111` · function · ×1 files · ×1 uses

```ts
export function moveChips(from: string, to: string): void
```

Move the chips of `from` behind those of `to`.

<a id="interface-stagedChips"></a>

**`stagedChips`** · `src/frontend/features/chat/composer/composerChips.ts:96-98` · function · ×1 files · ×1 uses

```ts
export function stagedChips(conversationKey: string): readonly ComposerChip[]
```

The chips staged above the composer of `conversationKey`.

<a id="interface-LARGE_PASTE_CHARS"></a>

**`LARGE_PASTE_CHARS`** · `src/frontend/features/chat/composer/composerChips.ts:32` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_CHARS
```

A paste longer than this many characters or lines becomes a chip instead of filling the draft.

<a id="interface-LARGE_PASTE_LINES"></a>

**`LARGE_PASTE_LINES`** · `src/frontend/features/chat/composer/composerChips.ts:33` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_LINES
```

<a id="interface-removeChip"></a>

**`removeChip`** · `src/frontend/features/chat/composer/composerChips.ts:91-93` · function · ×0 files · ×0 uses

```ts
export function removeChip(conversationKey: string, id: string): void
```

Drop the chip `id` from `conversationKey`.

<a id="interface-updateChipText"></a>

**`updateChipText`** · `src/frontend/features/chat/composer/composerChips.ts:86-88` · function · ×0 files · ×0 uses

```ts
export function updateChipText(conversationKey: string, id: string, text: string): void
```

Replace the text of chip `id`, e.g. after the user edited a pasted text.
