# `src/frontend/features/conversation/composer/composerChips.ts`

Composer chips: labeled text staged above a conversation's draft and appended to its next message, e.g. a file…

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/features/conversation/composer/draftStore.ts`](draftStore.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/TextChip.tsx`](TextChip.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stagedChips`](#interface-stagedChips) | function | ×2 | ×2 |  | `src/frontend/features/conversation/composer/composerChips.ts:46-48` |
| [`withChips`](#interface-withChips) | function | ×2 | ×2 | `draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped. | `src/frontend/features/conversation/composer/composerChips.ts:63-65` |
| [`ComposerChip`](#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:7-11` |
| [`clearChips`](#interface-clearChips) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:50-52` |
| [`largePasteChip`](#interface-largePasteChip) | function | ×1 | ×1 | The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line. | `src/frontend/features/conversation/composer/composerChips.ts:68-72` |
| [`moveChips`](#interface-moveChips) | function | ×1 | ×1 | Move the chips of `from` behind those of `to`. | `src/frontend/features/conversation/composer/composerChips.ts:55-60` |
| [`stageChip`](#interface-stageChip) | function | ×1 | ×1 | Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. | `src/frontend/features/conversation/composer/composerChips.ts:42-44` |
| [`useComposerChips`](#interface-useComposerChips) | function | ×1 | ×1 | The chips of the composer of `draftKey`, null keeps them in memory only. | `src/frontend/features/conversation/composer/composerChips.ts:75-86` |
| [`LARGE_PASTE_CHARS`](#interface-LARGE_PASTE_CHARS) | constant | ×0 | ×0 | A paste longer than this many characters or lines becomes a chip instead of filling the draft. | `src/frontend/features/conversation/composer/composerChips.ts:14` |
| [`LARGE_PASTE_LINES`](#interface-LARGE_PASTE_LINES) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/composer/composerChips.ts:15` |

<a id="interface-stagedChips"></a>

**`stagedChips`** · `src/frontend/features/conversation/composer/composerChips.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function stagedChips(draftKey: string): readonly ComposerChip[]
```

<a id="interface-withChips"></a>

**`withChips`** · `src/frontend/features/conversation/composer/composerChips.ts:63-65` · function · ×2 files · ×2 uses

```ts
export function withChips(draft: string, chips: readonly ComposerChip[]): string
```

`draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped.

<a id="interface-ComposerChip"></a>

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:7-11` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

<a id="interface-clearChips"></a>

**`clearChips`** · `src/frontend/features/conversation/composer/composerChips.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function clearChips(draftKey: string): void
```

<a id="interface-largePasteChip"></a>

**`largePasteChip`** · `src/frontend/features/conversation/composer/composerChips.ts:68-72` · function · ×1 files · ×1 uses

```ts
export function largePasteChip(text: string): { label: string; text: string } | null
```

The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line.

<a id="interface-moveChips"></a>

**`moveChips`** · `src/frontend/features/conversation/composer/composerChips.ts:55-60` · function · ×1 files · ×1 uses

```ts
export function moveChips(from: string, to: string): void
```

Move the chips of `from` behind those of `to`.

<a id="interface-stageChip"></a>

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void
```

Stage a chip after those already waiting in the composer of `draftKey`, which need not be open.

<a id="interface-useComposerChips"></a>

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:75-86` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(draftKey: string | null)
```

The chips of the composer of `draftKey`, null keeps them in memory only.

<a id="interface-LARGE_PASTE_CHARS"></a>

**`LARGE_PASTE_CHARS`** · `src/frontend/features/conversation/composer/composerChips.ts:14` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_CHARS
```

A paste longer than this many characters or lines becomes a chip instead of filling the draft.

<a id="interface-LARGE_PASTE_LINES"></a>

**`LARGE_PASTE_LINES`** · `src/frontend/features/conversation/composer/composerChips.ts:15` · constant · ×0 files · ×0 uses

```ts
export const LARGE_PASTE_LINES
```
