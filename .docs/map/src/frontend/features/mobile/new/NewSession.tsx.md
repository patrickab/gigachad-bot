# `src/frontend/features/mobile/new/NewSession.tsx`

The phone screen that starts a new agent session, chat or factory task and sends its first message.

Consumes:
- The thread API, agents, folders, branches, folder defaults and model catalogue reads
- The start rules shared with the desktop (`threadStart`): which model to send and show, the thread to create, its announcement
- The shared reading of a typed message (`composerAction`): prompt, `!cmd` / `!!cmd` shell command or `/compact`
- The user's `launch_model` and `last_model` settings
- A text or project handed over by the address or another host
- The factory's check of commit titles, from the published answers module
- Whether the backend config denies this login host access

Provides:
- For a session: thread creation followed by the first message, reusing the created thread after a failed send while the setup is unchanged
- A typed shell command or `/compact` runs in the new thread instead of reaching the agent as a prompt
- A shell command is not awaited: its session opens while it runs, the thread's field showing it as being sent, and a failure puts the typed message and the reason into that thread's draft
- An unchanged prompt sent again to the same thread carries the same key, so the engine takes it only once
- While a session's message is typed, the announcement of the thread about to be started, so the backend prepares it
- For a chat: a saved chat whose first message its screen sends
- For a factory task: the task launched with its images
- A login without host access can begin a chat only: the kind picker is hidden and the kind the address asks for is ignored

Invariants:
- A picked model or the `launch_model` setting is sent even where the project or the agent sets a model; the last used model only where neither does; the backend's default is shown but not sent
- The announced and the created thread come from the same function, so that the prepared one fits the one started
- The factory task title is checked against the factory's commit title rule (form, length, control characters, factory IDs) before an image is uploaded

State:
- The created thread and the key of the last prompt sent, in refs: both are lost when the screen is left

Facts:
- A session is announced only once the box holds text, a folder is chosen, its branches were read and the model is settled
- A send before the reads are done reads what it needs first; the folder's defaults are needed only where the last used model would be sent, and a failed read of them then starts nothing; a failed read of the branches does not
- A shell command or `/compact` with attached files is refused before a thread is created; neither carries a once-only key, unlike a prompt
- `/compact` is awaited: if it fails, the user stays on this screen with the reason
- The screen reads only parts of the draft, so that typing does not render it on every keystroke
- The thread is created under the trace of `new_session`; `handOutTrace` then gives a first prompt that of `send`, while a command cancels the `send` measurement, as no message will be painted

## Directory

- [`src/frontend/features/mobile/new/`](../new.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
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
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/threads/composerAction.ts`](../../threads/composerAction.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../../threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadStart.tsx`](../../threads/threadStart.tsx.md)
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
| [`NewSession`](#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:71-104` |

<a id="interface-NewSession"></a>

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:71-104` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```
