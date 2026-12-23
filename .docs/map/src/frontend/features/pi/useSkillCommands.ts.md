# `src/frontend/features/pi/useSkillCommands.ts`

The user's skill library as the composer's `/skill:<name>` commands, next to what the session itself offers. The…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](../chat/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSkillCommands`](#interface-useSkillCommands) | function | ×2 | ×2 | What `/` and `@` offer in a composer: `sessionCommands` (null before a session exists: no builtins either) with the… | `src/frontend/features/pi/useSkillCommands.ts:23-30` |
| [`ComposerCommands`](#interface-ComposerCommands) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useSkillCommands.ts:15-18` |

<a id="interface-useSkillCommands"></a>

**`useSkillCommands`** · `src/frontend/features/pi/useSkillCommands.ts:23-30` · function · ×2 files · ×2 uses

```ts
export function useSkillCommands(sessionCommands: readonly PiCommand[] | null, files: readonly string[], enabled = true): ComposerCommands
```

What `/` and `@` offer in a composer: `sessionCommands` (null before a session exists: no builtins either) with the skill library, and `files`. Without a library until it is read, or when that fails.

<a id="interface-ComposerCommands"></a>

**`ComposerCommands`** · `src/frontend/features/pi/useSkillCommands.ts:15-18` · interface · ×0 files · ×0 uses

```ts
export interface ComposerCommands
```
