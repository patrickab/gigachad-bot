# `src/frontend/features/mobile/new/NewSession.tsx`

The phone screen that starts a new agent session, chat or factory task and sends its first message

Consumes:
- The thread API, agents, folders, branches, default model and model catalogue reads
- A text or project handed over by the address or another host
- The factory's check of commit titles, from the published answers module

Provides:
- For a session: thread creation followed by the first message, reusing a created thread when only the send failed
- For a chat: a saved chat whose first message its screen sends
- For a factory task: the task launched with its images

Invariants:
- An agent session is sent a model only when it is the user's pick or last model and neither project nor agent sets its own; the backend's default is shown but not sent
- The factory task title is checked against the factory's commit title rule (form, length, control characters, factory IDs) before an image is uploaded

Facts:
- The thread is created under the trace of `new_session`; `handOutTrace` then gives the first message that of `send`

## Directory

- [`src/frontend/features/mobile/new/`](../new.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/requestImages.tsx`](../../factory/requestImages.tsx.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](../chat/newChat.ts.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](../screenTrail.ts.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/pi/piModels.ts`](../../pi/piModels.ts.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../../threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../../threads/useThreadBranches.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/hostHandoff.ts`](../../../lib/hostHandoff.ts.md)
- [`src/frontend/lib/models.ts`](../../../lib/models.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../../lib/platform/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/m/new/page.tsx`](../../../app/m/new/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewSession`](#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:63-94` |

<a id="interface-NewSession"></a>

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:63-94` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```
