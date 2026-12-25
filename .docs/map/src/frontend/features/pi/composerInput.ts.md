# `src/frontend/features/pi/composerInput.ts`

Decides what a message typed to a Pi agent means and suggests `/` commands and `@` files while typing

The composer sends one string; this file tells whether it is a prompt, a shell command (`!`) or a request to compact the context. It also ranks the suggestions the composer's menu shows.

Consumes:
- The commands the session offers and the user's skill library
- The repository's file paths for `@` suggestions
- The way the chat input joins a draft and its chips: blank-line separated, chips last

Provides:
- The action behind a send
- The completion function of the composer and the command names the draft highlights
- The test for a draft that is still a `/word`, which `/` suggestions complete

Invariants:
- Chips are cut off the sent text before `!` is checked, but only where the text ends with them: with a pasted video its mention follows the chips, and they stay in the shell command
- A skill the session itself offers wins over the library's skill of the same name

Facts:
- `!!` runs a command but keeps its output out of the model's context
- `/compact` is matched on the full sent text, so staged chips end up in its instructions
- `compact` is suggested also without session commands; `reload` is highlighted as a command although the menu does not offer it
- `/` suggestions appear only while the draft is a single word; file suggestions are capped at 50

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](../chat/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)

## Imported by

- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ComposerAction`](#interface-ComposerAction) | type | ×1 | ×3 | What a Pi composer send means, and the composer's `/` and `@` suggestions. | `src/frontend/features/pi/composerInput.ts:16-19` |
| [`commandNames`](#interface-commandNames) | function | ×1 | ×1 | The names a `/` command token is highlighted for: what `/` offers (builtins, Pi's commands, `skill:&lt;name>`), plus… | `src/frontend/features/pi/composerInput.ts:38-40` |
| [`composerAction`](#interface-composerAction) | function | ×1 | ×1 | The action of a send of `sent` with `chipTexts` staged. | `src/frontend/features/pi/composerInput.ts:51-61` |
| [`draftOf`](#interface-draftOf) | function | ×1 | ×1 | The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated). | `src/frontend/features/pi/composerInput.ts:43-48` |
| [`isCommandQuery`](#interface-isCommandQuery) | function | ×1 | ×1 | Whether `text` is a `/word` still being typed, which `/` suggestions complete. | `src/frontend/features/pi/composerInput.ts:96-98` |
| [`piCompletions`](#interface-piCompletions) | function | ×1 | ×1 | The composer's suggestions: Pi's commands for a lone `/word`, else the repo's files after `@`. | `src/frontend/features/pi/composerInput.ts:101-106` |
| [`withSkills`](#interface-withSkills) | function | ×1 | ×1 | `commands` and the user's skill library as `skill:&lt;name>`; a skill the session itself offers stays the session's. | `src/frontend/features/pi/composerInput.ts:31-35` |
| [`fileCompletions`](#interface-fileCompletions) | function | ×0 | ×0 | `@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7,… | `src/frontend/features/pi/composerInput.ts:83-93` |

<a id="interface-ComposerAction"></a>

**`ComposerAction`** · `src/frontend/features/pi/composerInput.ts:16-19` · type · ×1 files · ×3 uses

```ts
export type ComposerAction
```

What a Pi composer send means, and the composer's `/` and `@` suggestions.

- `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context (F7). Composer chips never join a command
- `/compact [instructions]` compacts the context, steered by the instructions (F8)
- Anything else is a prompt, chips included

<a id="interface-commandNames"></a>

**`commandNames`** · `src/frontend/features/pi/composerInput.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function commandNames(commands: readonly PiCommand[]): string[]
```

The names a `/` command token is highlighted for: what `/` offers (builtins, Pi's commands, `skill:<name>`), plus `reload`.

<a id="interface-composerAction"></a>

**`composerAction`** · `src/frontend/features/pi/composerInput.ts:51-61` · function · ×1 files · ×1 uses

```ts
export function composerAction(sent: string, chipTexts: readonly string[]): ComposerAction
```

The action of a send of `sent` with `chipTexts` staged.

<a id="interface-draftOf"></a>

**`draftOf`** · `src/frontend/features/pi/composerInput.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function draftOf(sent: string, chipTexts: readonly string[]): string
```

The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated).

<a id="interface-isCommandQuery"></a>

**`isCommandQuery`** · `src/frontend/features/pi/composerInput.ts:96-98` · function · ×1 files · ×1 uses

```ts
export function isCommandQuery(text: string): boolean
```

Whether `text` is a `/word` still being typed, which `/` suggestions complete.

<a id="interface-piCompletions"></a>

**`piCompletions`** · `src/frontend/features/pi/composerInput.ts:101-106` · function · ×1 files · ×1 uses

```ts
export function piCompletions(commands: readonly PiCommand[], files: readonly string[]): CompleteDraft
```

The composer's suggestions: Pi's commands for a lone `/word`, else the repo's files after `@`.

<a id="interface-withSkills"></a>

**`withSkills`** · `src/frontend/features/pi/composerInput.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function withSkills(commands: readonly PiCommand[], skills: readonly SkillSummary[]): PiCommand[]
```

`commands` and the user's skill library as `skill:<name>`; a skill the session itself offers stays the session's.

<a id="interface-fileCompletions"></a>

**`fileCompletions`** · `src/frontend/features/pi/composerInput.ts:83-93` · function · ×0 files · ×0 uses

```ts
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[]
```

`@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7, K6).
