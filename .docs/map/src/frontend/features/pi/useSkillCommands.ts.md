# `src/frontend/features/pi/useSkillCommands.ts`

Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library.

Skills are reusable instructions a user can call by name. The backend expands a skill call when the message is sent, so the commands are offered also before the session's own commands are known.

Consumes:
- The user's skill library from the backend
- The running session's own commands, and whether they are still loading

Provides:
- Completions for `/`, `$` and `@`, and the list of known command names
- The note under `/` suggestions that the session's commands are loading

Facts:
- While the library is unread, or when reading it fails, the composer works without skills and shows no error

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSkillCommands`](#interface-useSkillCommands) | function | ×1 | ×1 | What `/`, `$` and `@` offer in a composer: `sessionCommands` with the skill library, and `files`. Without a library… | `src/frontend/features/pi/useSkillCommands.ts:24-34` |
| [`ComposerCommands`](#interface-ComposerCommands) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useSkillCommands.ts:16-21` |

<a id="interface-useSkillCommands"></a>

**`useSkillCommands`** · `src/frontend/features/pi/useSkillCommands.ts:24-34` · function · ×1 files · ×1 uses

```ts
export function useSkillCommands(sessionCommands: readonly PiCommand[], files: readonly string[], areSessionCommandsLoading: boolean): ComposerCommands
```

What `/`, `$` and `@` offer in a composer: `sessionCommands` with the skill library, and `files`. Without a library until it is read, or when that fails.

<a id="interface-ComposerCommands"></a>

**`ComposerCommands`** · `src/frontend/features/pi/useSkillCommands.ts:16-21` · interface · ×0 files · ×0 uses

```ts
export interface ComposerCommands
```
