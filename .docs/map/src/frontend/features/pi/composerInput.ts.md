# `src/frontend/features/pi/composerInput.ts`

What a Pi composer send means (prompt, `!` command, `/compact`) and the composer's `/` and `@` suggestions, plus the…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](../chat/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)

## Imported by

- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ComposerAction`](#interface-ComposerAction) | type | ×1 | ×1 | What a Pi composer send means, and the composer's `/` and `@` suggestions. | `src/frontend/features/pi/composerInput.ts:15-18` |
| [`commandNames`](#interface-commandNames) | function | ×1 | ×1 | The names a `/` command token is highlighted for: what `/` offers (builtins, Pi's commands, `skill:&lt;name>`), plus… | `src/frontend/features/pi/composerInput.ts:30-32` |
| [`composerAction`](#interface-composerAction) | function | ×1 | ×1 | The action of a send of `sent` with `chipTexts` staged. | `src/frontend/features/pi/composerInput.ts:43-53` |
| [`piCompletions`](#interface-piCompletions) | function | ×1 | ×1 | The composer's suggestions: Pi's commands for a lone `/word`, else the repo's files after `@`. | `src/frontend/features/pi/composerInput.ts:88-93` |
| [`draftOf`](#interface-draftOf) | function | ×0 | ×0 | The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated). | `src/frontend/features/pi/composerInput.ts:35-40` |
| [`fileCompletions`](#interface-fileCompletions) | function | ×0 | ×0 | `@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7,… | `src/frontend/features/pi/composerInput.ts:75-85` |

<a id="interface-ComposerAction"></a>

**`ComposerAction`** · `src/frontend/features/pi/composerInput.ts:15-18` · type · ×1 files · ×1 uses

```ts
export type ComposerAction
```

What a Pi composer send means, and the composer's `/` and `@` suggestions.

- `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context (F7). Composer chips never join a command
- `/compact [instructions]` compacts the context, steered by the instructions (F8)
- Anything else is a prompt, chips included

<a id="interface-commandNames"></a>

**`commandNames`** · `src/frontend/features/pi/composerInput.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function commandNames(commands: readonly PiCommand[]): string[]
```

The names a `/` command token is highlighted for: what `/` offers (builtins, Pi's commands, `skill:<name>`), plus `reload`.

<a id="interface-composerAction"></a>

**`composerAction`** · `src/frontend/features/pi/composerInput.ts:43-53` · function · ×1 files · ×1 uses

```ts
export function composerAction(sent: string, chipTexts: readonly string[]): ComposerAction
```

The action of a send of `sent` with `chipTexts` staged.

<a id="interface-piCompletions"></a>

**`piCompletions`** · `src/frontend/features/pi/composerInput.ts:88-93` · function · ×1 files · ×1 uses

```ts
export function piCompletions(commands: readonly PiCommand[], files: readonly string[]): CompleteDraft
```

The composer's suggestions: Pi's commands for a lone `/word`, else the repo's files after `@`.

<a id="interface-draftOf"></a>

**`draftOf`** · `src/frontend/features/pi/composerInput.ts:35-40` · function · ×0 files · ×0 uses

```ts
export function draftOf(sent: string, chipTexts: readonly string[]): string
```

The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated).

<a id="interface-fileCompletions"></a>

**`fileCompletions`** · `src/frontend/features/pi/composerInput.ts:75-85` · function · ×0 files · ×0 uses

```ts
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[]
```

`@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7, K6).
