# `src/frontend/features/threads/threadStart.tsx`

Starting an agent session from the desktop's or the phone's start view: the thread to create, and its announcement to…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnnouncedThread`](#interface-AnnouncedThread) | function | ×2 | ×2 | Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing. A component… | `src/frontend/features/threads/threadStart.tsx:26-35` |
| [`newThreadOf`](#interface-newThreadOf) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:18-20` |

<a id="interface-AnnouncedThread"></a>

**`AnnouncedThread`** · `src/frontend/features/threads/threadStart.tsx:26-35` · function · ×2 files · ×2 uses

```tsx
export function AnnouncedThread({ thread }: { thread: NewThread | null })
```

Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
A component of its own, so that a switch of tabs does not render the start view.

<a id="interface-newThreadOf"></a>

**`newThreadOf`** · `src/frontend/features/threads/threadStart.tsx:18-20` · function · ×2 files · ×2 uses

```tsx
export function newThreadOf({ cwd, agent, model, branch }: ThreadStart): NewThread
```
