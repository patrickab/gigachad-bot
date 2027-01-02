# `src/frontend/features/mobile/new`

The phone screen that starts a new agent session, chat or factory task with its first message.

It is the page at `/m/new`, and a text or project to start with can be handed to it. A login without host access is offered no choice of kind and can begin a chat only. For a session it creates the thread and then sends the message, or runs it there when it is a typed `!cmd` shell command or `/compact`, choosing the model by the same rules as the desktop's start view (`src/frontend/features/threads/threadStart.tsx`). A shell command's session opens while the command still runs, with the command shown in its message field as being sent, and a failed command returns to that field with the reason. After a failed send the next one uses the same thread if the setup is unchanged, and an unchanged prompt reaches it only once. For a chat it saves the chat, whose own screen sends the message, and for a factory task it launches the task with its images.

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`NewSession.tsx`](new/NewSession.tsx.md) | The phone screen that starts a new agent session, chat or factory task and sends its first message. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/sign-in/`](../sign-in.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
- [`src/frontend/lib/platform/`](../../lib/platform.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/m/new/`](../../app/m/new.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewSession`](new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:71-104` |

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:71-104` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```
