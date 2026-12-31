# `src/frontend/features/conversation/composer/composerChips.ts`

Holds the labelled texts, such as large pastes, staged above the message box for the next message.

A chip is a piece of text kept apart from the typed draft and appended to it when the message is sent.

Consumes:
- The draft store, per conversation

Provides:
- Text can be staged for a conversation whose message box is not open
- The message is the draft followed by each chip's text verbatim, separated by blank lines
- A paste over 2000 characters or 30 lines becomes a chip
- Chips can be moved to another draft, or put back before those staged since a send

State:
- `localStorage` under `gigachad:chips:<draftKey>`; a null draft key keeps them in memory

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/features/conversation/composer/draftStore.ts`](draftStore.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/TextChip.tsx`](TextChip.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../../pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](../../pi/session-page/sessionLog.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stagedChips`](#interface-stagedChips) | function | ×3 | ×4 |  | `src/frontend/features/conversation/composer/composerChips.ts:45-47` |
| [`ComposerChip`](#interface-ComposerChip) | interface | ×2 | ×4 |  | `src/frontend/features/conversation/composer/composerChips.ts:6-10` |
| [`useComposerChips`](#interface-useComposerChips) | function | ×2 | ×2 | The chips of the composer of `draftKey`, null keeps them in memory only. | `src/frontend/features/conversation/composer/composerChips.ts:74-85` |
| [`withChips`](#interface-withChips) | function | ×2 | ×2 | `draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped. | `src/frontend/features/conversation/composer/composerChips.ts:62-64` |
| [`clearChips`](#interface-clearChips) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:49-51` |
| [`largePasteChip`](#interface-largePasteChip) | function | ×1 | ×1 | The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line. | `src/frontend/features/conversation/composer/composerChips.ts:67-71` |
| [`moveChips`](#interface-moveChips) | function | ×1 | ×1 | Move the chips of `from` behind those of `to`. | `src/frontend/features/conversation/composer/composerChips.ts:54-59` |
| [`stageChip`](#interface-stageChip) | function | ×1 | ×1 | Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. | `src/frontend/features/conversation/composer/composerChips.ts:41-43` |
| [`LARGE_PASTE_CHARS`](#interface-LARGE_PASTE_CHARS) | constant | ×0 | ×0 | A paste longer than this many characters or lines becomes a chip instead of filling the draft. | `src/frontend/features/conversation/composer/composerChips.ts:13` |
| [`LARGE_PASTE_LINES`](#interface-LARGE_PASTE_LINES) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/composer/composerChips.ts:14` |

<a id="interface-stagedChips"></a>

**`stagedChips`** · `src/frontend/features/conversation/composer/composerChips.ts:45-47` · function · ×3 files · ×4 uses

```ts
export function stagedChips(draftKey: string): readonly ComposerChip[]
```

<a id="interface-ComposerChip"></a>

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:6-10` · interface · ×2 files · ×4 uses

```ts
export interface ComposerChip
```

<a id="interface-useComposerChips"></a>

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:74-85` · function · ×2 files · ×2 uses

```ts
export function useComposerChips(draftKey: string | null)
```

The chips of the composer of `draftKey`, null keeps them in memory only.

<a id="interface-withChips"></a>

**`withChips`** · `src/frontend/features/conversation/composer/composerChips.ts:62-64` · function · ×2 files · ×2 uses

```ts
export function withChips(draft: string, chips: readonly ComposerChip[]): string
```

`draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped.

<a id="interface-clearChips"></a>

**`clearChips`** · `src/frontend/features/conversation/composer/composerChips.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function clearChips(draftKey: string): void
```

<a id="interface-largePasteChip"></a>

**`largePasteChip`** · `src/frontend/features/conversation/composer/composerChips.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function largePasteChip(text: string): { label: string; text: string } | null
```

The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line.

<a id="interface-moveChips"></a>

**`moveChips`** · `src/frontend/features/conversation/composer/composerChips.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function moveChips(from: string, to: string): void
```

Move the chips of `from` behind those of `to`.

<a id="interface-stageChip"></a>

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void
```

Stage a chip after those already waiting in the composer of `draftKey`, which need not be open.

<a id="interface-LARGE_PASTE_CHARS"></a>

**`LARGE_PASTE_CHARS`** · `src/frontend/features/conversation/composer/composerChips.ts:13` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_CHARS
```

A paste longer than this many characters or lines becomes a chip instead of filling the draft.

<a id="interface-LARGE_PASTE_LINES"></a>

**`LARGE_PASTE_LINES`** · `src/frontend/features/conversation/composer/composerChips.ts:14` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_LINES
```
