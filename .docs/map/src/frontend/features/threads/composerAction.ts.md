# `src/frontend/features/threads/composerAction.ts`

What a message typed to an agent thread means (prompt, shell command, `/compact`), and why a view refuses a command.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`imageRefusal`](#interface-imageRefusal) | function | ×4 | ×4 | Why a send with images was refused; `what` names the command that has no place for them. | `src/frontend/features/threads/composerAction.ts:27-29` |
| [`actionName`](#interface-actionName) | function | ×3 | ×3 | What a refusal calls `action`. | `src/frontend/features/threads/composerAction.ts:32-34` |
| [`composerAction`](#interface-composerAction) | function | ×3 | ×3 | The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell. | `src/frontend/features/threads/composerAction.ts:14-24` |
| [`SHELL_REFUSAL`](#interface-SHELL_REFUSAL) | constant | ×2 | ×2 |  | `src/frontend/features/threads/composerAction.ts:11` |
| [`CommandAction`](#interface-CommandAction) | type | ×1 | ×1 |  | `src/frontend/features/threads/composerAction.ts:9` |
| [`ComposerAction`](#interface-ComposerAction) | type | ×1 | ×3 | `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]`… | `src/frontend/features/threads/composerAction.ts:4-7` |

<a id="interface-imageRefusal"></a>

**`imageRefusal`** · `src/frontend/features/threads/composerAction.ts:27-29` · function · ×4 files · ×4 uses

```ts
export function imageRefusal(what: string): string
```

Why a send with images was refused; `what` names the command that has no place for them.

<a id="interface-actionName"></a>

**`actionName`** · `src/frontend/features/threads/composerAction.ts:32-34` · function · ×3 files · ×3 uses

```ts
export function actionName(action: CommandAction): string
```

What a refusal calls `action`.

<a id="interface-composerAction"></a>

**`composerAction`** · `src/frontend/features/threads/composerAction.ts:14-24` · function · ×3 files · ×3 uses

```ts
export function composerAction(typed: string, message: string): ComposerAction
```

The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell.

<a id="interface-SHELL_REFUSAL"></a>

**`SHELL_REFUSAL`** · `src/frontend/features/threads/composerAction.ts:11` · constant · ×2 files · ×2 uses

```ts
export const SHELL_REFUSAL
```

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/frontend/features/threads/composerAction.ts:9` · type · ×1 files · ×1 uses

```ts
export type CommandAction
```

<a id="interface-ComposerAction"></a>

**`ComposerAction`** · `src/frontend/features/threads/composerAction.ts:4-7` · type · ×1 files · ×3 uses

```ts
export type ComposerAction
```

`!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]` compacts it, anything else is a prompt.
