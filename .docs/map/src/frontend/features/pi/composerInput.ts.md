# `src/frontend/features/pi/composerInput.ts`

Suggests `/` commands, `$` skills and `@` files while a message to an agent is typed, and names its draft keys

It ranks, in the browser, the suggestions the composer's menu shows. What a sent message means (prompt, shell command or compaction) is decided in `features/threads`, not here.

Consumes:
- The commands the session offers and the user's skill library
- The session folder's file paths for `@` suggestions, ranked with `lib/fuzzy`

Provides:
- The completion function of the composer and the command names the draft highlights
- The test for a draft that is still a `/word` or `$word`, which command or skill suggestions complete
- The key a session's unsent draft is stored under (`pi:<session key>`) and the session key of a not yet started thread (`new:<repo>`)

Invariants:
- A skill the session itself offers wins over the library's skill of the same name

Facts:
- `/` lists commands without skills and `$` lists only skills; both work only while the draft is a single word
- `compact` is suggested also without session commands; `reload` is highlighted as a command although the menu does not offer it
- `@` ranking scores every file on each request with a query and keeps 50 rows

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../conversation/composer/CompletionMenu.tsx.md)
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
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piDraftKey`](#interface-piDraftKey) | function | ×8 | ×10 | The composer's draft key of session `sessionKey`. | `src/frontend/features/pi/composerInput.ts:8-10` |
| [`newThreadSessionKey`](#interface-newThreadSessionKey) | function | ×4 | ×6 |  | `src/frontend/features/pi/composerInput.ts:79-81` |
| [`commandNames`](#interface-commandNames) | function | ×1 | ×1 | The names a `/` or `$` token is highlighted for, skills as `skill:&lt;name>`. | `src/frontend/features/pi/composerInput.ts:29-31` |
| [`isCommandQuery`](#interface-isCommandQuery) | function | ×1 | ×1 | Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete. | `src/frontend/features/pi/composerInput.ts:67-69` |
| [`piCompletions`](#interface-piCompletions) | function | ×1 | ×1 | Suggests commands for a lone `/word`, skills for a lone `$word`, else files after `@`. | `src/frontend/features/pi/composerInput.ts:72-77` |
| [`withSkills`](#interface-withSkills) | function | ×1 | ×1 | `commands` and the user's skill library as `skill:&lt;name>`; a skill the session itself offers stays the session's. | `src/frontend/features/pi/composerInput.ts:22-26` |
| [`fileCompletions`](#interface-fileCompletions) | function | ×0 | ×0 | The `files` for the `@` word ending at `caret`, best match first. | `src/frontend/features/pi/composerInput.ts:54-64` |

<a id="interface-piDraftKey"></a>

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:8-10` · function · ×8 files · ×10 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The composer's draft key of session `sessionKey`.

<a id="interface-newThreadSessionKey"></a>

**`newThreadSessionKey`** · `src/frontend/features/pi/composerInput.ts:79-81` · function · ×4 files · ×6 uses

```ts
export function newThreadSessionKey(repo: string): string
```

<a id="interface-commandNames"></a>

**`commandNames`** · `src/frontend/features/pi/composerInput.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function commandNames(commands: readonly ThreadCommand[]): string[]
```

The names a `/` or `$` token is highlighted for, skills as `skill:<name>`.

<a id="interface-isCommandQuery"></a>

**`isCommandQuery`** · `src/frontend/features/pi/composerInput.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function isCommandQuery(text: string): boolean
```

Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete.

<a id="interface-piCompletions"></a>

**`piCompletions`** · `src/frontend/features/pi/composerInput.ts:72-77` · function · ×1 files · ×1 uses

```ts
export function piCompletions(commands: readonly ThreadCommand[], files: readonly string[]): CompleteDraft
```

Suggests commands for a lone `/word`, skills for a lone `$word`, else files after `@`.

<a id="interface-withSkills"></a>

**`withSkills`** · `src/frontend/features/pi/composerInput.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function withSkills(commands: readonly ThreadCommand[], skills: readonly SkillSummary[]): ThreadCommand[]
```

`commands` and the user's skill library as `skill:<name>`; a skill the session itself offers stays the session's.

<a id="interface-fileCompletions"></a>

**`fileCompletions`** · `src/frontend/features/pi/composerInput.ts:54-64` · function · ×0 files · ×0 uses

```ts
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[]
```

The `files` for the `@` word ending at `caret`, best match first.
