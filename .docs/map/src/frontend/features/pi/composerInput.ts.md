# `src/frontend/features/pi/composerInput.ts`

Decides what a message typed to a Pi agent means and suggests `/` commands, `$` skills and `@` files while typing

The composer sends one string; this file tells whether it is a prompt, a shell command (`!`) or a request to compact the context. It also ranks, in the browser, the suggestions the composer's menu shows.

Consumes:
- The commands the session offers and the user's skill library
- The session folder's file paths for `@` suggestions, ranked with `lib/fuzzy`
- The way the chat input joins a draft and its chips: blank-line separated, chips last

Provides:
- The action behind a send
- The completion function of the composer and the command names the draft highlights
- The test for a draft that is still a `/word` or `$word`, which command or skill suggestions complete
- The key a session's unsent draft and chips are stored under (`pi:<session key>`)

Invariants:
- Chips are cut off the sent text before `!` is checked, but only where the text ends with them
- A skill the session itself offers wins over the library's skill of the same name

Facts:
- `!!` runs a command but keeps its output out of the model's context
- `/compact` is matched on the full sent text, so staged chips end up in its instructions
- `/` lists commands without skills and `$` lists only skills; both work only while the draft is a single word
- `compact` is suggested also without session commands; `reload` is highlighted as a command although the menu does not offer it
- `@` ranking scores every file on each request and then keeps 50 rows

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piDraftKey`](#interface-piDraftKey) | function | ×7 | ×9 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/pi/composerInput.ts:23-25` |
| [`ComposerAction`](#interface-ComposerAction) | type | ×1 | ×3 | What a Pi composer send means, and the composer's `/` (commands), `$` (skills) and `@` (files) suggestions. | `src/frontend/features/pi/composerInput.ts:17-20` |
| [`commandNames`](#interface-commandNames) | function | ×1 | ×1 | The names a `/` or `$` token is highlighted for: builtins, Pi's commands, skills as `skill:&lt;name>`, plus `reload`. | `src/frontend/features/pi/composerInput.ts:44-46` |
| [`composerAction`](#interface-composerAction) | function | ×1 | ×3 | The action of a send of `sent` with `chipTexts` staged. | `src/frontend/features/pi/composerInput.ts:57-67` |
| [`draftOf`](#interface-draftOf) | function | ×1 | ×3 | The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated). | `src/frontend/features/pi/composerInput.ts:49-54` |
| [`isCommandQuery`](#interface-isCommandQuery) | function | ×1 | ×1 | Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete. | `src/frontend/features/pi/composerInput.ts:103-105` |
| [`piCompletions`](#interface-piCompletions) | function | ×1 | ×1 | The composer's suggestions: Pi's commands for a lone `/word`, skills for a lone `$word`, else the repo's files after… | `src/frontend/features/pi/composerInput.ts:108-113` |
| [`withSkills`](#interface-withSkills) | function | ×1 | ×1 | `commands` and the user's skill library as `skill:&lt;name>`; a skill the session itself offers stays the session's. | `src/frontend/features/pi/composerInput.ts:37-41` |
| [`fileCompletions`](#interface-fileCompletions) | function | ×0 | ×0 | `@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7,… | `src/frontend/features/pi/composerInput.ts:90-100` |

<a id="interface-piDraftKey"></a>

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:23-25` · function · ×7 files · ×9 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

<a id="interface-ComposerAction"></a>

**`ComposerAction`** · `src/frontend/features/pi/composerInput.ts:17-20` · type · ×1 files · ×3 uses

```ts
export type ComposerAction
```

What a Pi composer send means, and the composer's `/` (commands), `$` (skills) and `@` (files) suggestions.

- `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context (F7). Composer chips never join a command
- `/compact [instructions]` compacts the context, steered by the instructions (F8)
- Anything else is a prompt, chips included

<a id="interface-commandNames"></a>

**`commandNames`** · `src/frontend/features/pi/composerInput.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function commandNames(commands: readonly PiCommand[]): string[]
```

The names a `/` or `$` token is highlighted for: builtins, Pi's commands, skills as `skill:<name>`, plus `reload`.

<a id="interface-composerAction"></a>

**`composerAction`** · `src/frontend/features/pi/composerInput.ts:57-67` · function · ×1 files · ×3 uses

```ts
export function composerAction(sent: string, chipTexts: readonly string[]): ComposerAction
```

The action of a send of `sent` with `chipTexts` staged.

<a id="interface-draftOf"></a>

**`draftOf`** · `src/frontend/features/pi/composerInput.ts:49-54` · function · ×1 files · ×3 uses

```ts
export function draftOf(sent: string, chipTexts: readonly string[]): string
```

The typed draft of `sent` (what `ChatInput` sends: the draft, then each chip's text, blank-line separated).

<a id="interface-isCommandQuery"></a>

**`isCommandQuery`** · `src/frontend/features/pi/composerInput.ts:103-105` · function · ×1 files · ×1 uses

```ts
export function isCommandQuery(text: string): boolean
```

Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete.

<a id="interface-piCompletions"></a>

**`piCompletions`** · `src/frontend/features/pi/composerInput.ts:108-113` · function · ×1 files · ×1 uses

```ts
export function piCompletions(commands: readonly PiCommand[], files: readonly string[]): CompleteDraft
```

The composer's suggestions: Pi's commands for a lone `/word`, skills for a lone `$word`, else the repo's files after `@`.

<a id="interface-withSkills"></a>

**`withSkills`** · `src/frontend/features/pi/composerInput.ts:37-41` · function · ×1 files · ×1 uses

```ts
export function withSkills(commands: readonly PiCommand[], skills: readonly SkillSummary[]): PiCommand[]
```

`commands` and the user's skill library as `skill:<name>`; a skill the session itself offers stays the session's.

<a id="interface-fileCompletions"></a>

**`fileCompletions`** · `src/frontend/features/pi/composerInput.ts:90-100` · function · ×0 files · ×0 uses

```ts
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[]
```

`@path` suggestions for the `@` word ending at `caret`, `files` (repo-relative paths) ranked by fuzzy path score (M7, K6).
