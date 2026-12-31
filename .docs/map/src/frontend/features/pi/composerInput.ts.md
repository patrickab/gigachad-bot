# `src/frontend/features/pi/composerInput.ts`

Decides what a message typed to a Pi agent means and suggests `/` commands, `$` skills and `@` files while typing

The composer sends one message; this file tells whether it is a prompt, a shell command (`!`) or a request to compact the context. It also ranks, in the browser, the suggestions the composer's menu shows.

Consumes:
- The typed text apart from the full message, which adds the staged texts
- The commands the session offers and the user's skill library
- The session folder's file paths for `@` suggestions, ranked with `lib/fuzzy`

Provides:
- The action behind a send
- The completion function of the composer and the command names the draft highlights
- The test for a draft that is still a `/word` or `$word`, which command or skill suggestions complete
- The key a session's unsent draft and chips are stored under (`pi:<session key>`)

Invariants:
- Only typed text is checked for `!`: staged texts never reach the shell
- A skill the session itself offers wins over the library's skill of the same name

Facts:
- `!!` runs a command but keeps its output out of the model's context
- `/compact` is matched on the full message, so staged texts end up in its instructions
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
- [`src/frontend/features/pi/projectThread.ts`](projectThread.ts.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piDraftKey`](#interface-piDraftKey) | function | ×9 | ×11 | The composer's draft key of session `sessionKey`. | `src/frontend/features/pi/composerInput.ts:15-17` |
| [`newThreadSessionKey`](#interface-newThreadSessionKey) | function | ×4 | ×6 |  | `src/frontend/features/pi/composerInput.ts:99-101` |
| [`ComposerAction`](#interface-ComposerAction) | type | ×1 | ×3 | `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]`… | `src/frontend/features/pi/composerInput.ts:9-12` |
| [`commandNames`](#interface-commandNames) | function | ×1 | ×1 | The names a `/` or `$` token is highlighted for, skills as `skill:&lt;name>`. | `src/frontend/features/pi/composerInput.ts:36-38` |
| [`composerAction`](#interface-composerAction) | function | ×1 | ×1 | The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell. | `src/frontend/features/pi/composerInput.ts:41-51` |
| [`isCommandQuery`](#interface-isCommandQuery) | function | ×1 | ×1 | Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete. | `src/frontend/features/pi/composerInput.ts:87-89` |
| [`piCompletions`](#interface-piCompletions) | function | ×1 | ×1 | Suggests commands for a lone `/word`, skills for a lone `$word`, else files after `@`. | `src/frontend/features/pi/composerInput.ts:92-97` |
| [`withSkills`](#interface-withSkills) | function | ×1 | ×1 | `commands` and the user's skill library as `skill:&lt;name>`; a skill the session itself offers stays the session's. | `src/frontend/features/pi/composerInput.ts:29-33` |
| [`fileCompletions`](#interface-fileCompletions) | function | ×0 | ×0 | The `files` for the `@` word ending at `caret`, best match first. | `src/frontend/features/pi/composerInput.ts:74-84` |

<a id="interface-piDraftKey"></a>

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:15-17` · function · ×9 files · ×11 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The composer's draft key of session `sessionKey`.

<a id="interface-newThreadSessionKey"></a>

**`newThreadSessionKey`** · `src/frontend/features/pi/composerInput.ts:99-101` · function · ×4 files · ×6 uses

```ts
export function newThreadSessionKey(repo: string): string
```

<a id="interface-ComposerAction"></a>

**`ComposerAction`** · `src/frontend/features/pi/composerInput.ts:9-12` · type · ×1 files · ×3 uses

```ts
export type ComposerAction
```

`!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]` compacts it, anything else is a prompt.

<a id="interface-commandNames"></a>

**`commandNames`** · `src/frontend/features/pi/composerInput.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function commandNames(commands: readonly PiCommand[]): string[]
```

The names a `/` or `$` token is highlighted for, skills as `skill:<name>`.

<a id="interface-composerAction"></a>

**`composerAction`** · `src/frontend/features/pi/composerInput.ts:41-51` · function · ×1 files · ×1 uses

```ts
export function composerAction(typed: string, message: string): ComposerAction
```

The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell.

<a id="interface-isCommandQuery"></a>

**`isCommandQuery`** · `src/frontend/features/pi/composerInput.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function isCommandQuery(text: string): boolean
```

Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete.

<a id="interface-piCompletions"></a>

**`piCompletions`** · `src/frontend/features/pi/composerInput.ts:92-97` · function · ×1 files · ×1 uses

```ts
export function piCompletions(commands: readonly PiCommand[], files: readonly string[]): CompleteDraft
```

Suggests commands for a lone `/word`, skills for a lone `$word`, else files after `@`.

<a id="interface-withSkills"></a>

**`withSkills`** · `src/frontend/features/pi/composerInput.ts:29-33` · function · ×1 files · ×1 uses

```ts
export function withSkills(commands: readonly PiCommand[], skills: readonly SkillSummary[]): PiCommand[]
```

`commands` and the user's skill library as `skill:<name>`; a skill the session itself offers stays the session's.

<a id="interface-fileCompletions"></a>

**`fileCompletions`** · `src/frontend/features/pi/composerInput.ts:74-84` · function · ×0 files · ×0 uses

```ts
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[]
```

The `files` for the `@` word ending at `caret`, best match first.
