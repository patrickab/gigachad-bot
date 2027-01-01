# `src/frontend/features/mobile/new`

The phone screen that starts a new agent session, chat or factory task with its first message.

It is the page at `/m/new`, and a text or project to start with can be handed to it. For a session it creates the thread and then sends the message, reusing the thread when only the send failed; for a chat it saves the chat, whose own screen sends the message; for a factory task it launches the task with its images.

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`NewSession.tsx`](new/NewSession.tsx.md) | The phone screen that starts a new agent session, chat or factory task and sends its first message |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/pi/`](../pi.md)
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
| [`NewSession`](new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:67-98` |

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:67-98` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```
