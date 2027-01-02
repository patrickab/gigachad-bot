# `src/frontend/features/threads/threadStart.tsx`

Starting an agent session from the desktop's or the phone's start view: the model it starts on, the thread to create,…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/threads/piModels.ts`](piModels.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnnouncedThread`](#interface-AnnouncedThread) | function | ×2 | ×2 | Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing. A component… | `src/frontend/features/threads/threadStart.tsx:86-95` |
| [`modelCandidates`](#interface-modelCandidates) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:45-51` |
| [`modelToSend`](#interface-modelToSend) | function | ×2 | ×2 | The model to send, null to leave it to the backend. Before the defaults are read a picked agent counts as setting its… | `src/frontend/features/threads/threadStart.tsx:59-62` |
| [`modelToShow`](#interface-modelToShow) | function | ×2 | ×2 | The model the session will run on, null while that is unknown. | `src/frontend/features/threads/threadStart.tsx:65-68` |
| [`needsDefaults`](#interface-needsDefaults) | function | ×2 | ×4 | Whether the model to send is open until the defaults are read: they tell if the project or the agent sets one. | `src/frontend/features/threads/threadStart.tsx:54-56` |
| [`newThreadOf`](#interface-newThreadOf) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:78-80` |
| [`ModelCandidates`](#interface-ModelCandidates) | interface | ×1 | ×1 |  | `src/frontend/features/threads/threadStart.tsx:23-28` |
| [`launchModelIn`](#interface-launchModelIn) | function | ×1 | ×1 | The stored model for new sessions, null when its harness is no longer offered. | `src/frontend/features/threads/threadStart.tsx:31-34` |

<a id="interface-AnnouncedThread"></a>

**`AnnouncedThread`** · `src/frontend/features/threads/threadStart.tsx:86-95` · function · ×2 files · ×2 uses

```tsx
export function AnnouncedThread({ thread }: { thread: NewThread | null })
```

Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
A component of its own, so that a switch of tabs does not render the start view.

<a id="interface-modelCandidates"></a>

**`modelCandidates`** · `src/frontend/features/threads/threadStart.tsx:45-51` · function · ×2 files · ×2 uses

```tsx
export function modelCandidates(harnesses: Harness[], { picked, launchModel, chat, lastModel }: ModelSources): ModelCandidates
```

<a id="interface-modelToSend"></a>

**`modelToSend`** · `src/frontend/features/threads/threadStart.tsx:59-62` · function · ×2 files · ×2 uses

```tsx
export function modelToSend({ chosen, lastUsed }: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null
```

The model to send, null to leave it to the backend. Before the defaults are read a picked agent counts as setting its own.

<a id="interface-modelToShow"></a>

**`modelToShow`** · `src/frontend/features/threads/threadStart.tsx:65-68` · function · ×2 files · ×2 uses

```tsx
export function modelToShow(candidates: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null
```

The model the session will run on, null while that is unknown.

<a id="interface-needsDefaults"></a>

**`needsDefaults`** · `src/frontend/features/threads/threadStart.tsx:54-56` · function · ×2 files · ×4 uses

```tsx
export function needsDefaults({ chosen, lastUsed }: ModelCandidates): boolean
```

Whether the model to send is open until the defaults are read: they tell if the project or the agent sets one.

<a id="interface-newThreadOf"></a>

**`newThreadOf`** · `src/frontend/features/threads/threadStart.tsx:78-80` · function · ×2 files · ×2 uses

```tsx
export function newThreadOf({ cwd, agent, model, branch }: ThreadStart): NewThread
```

<a id="interface-ModelCandidates"></a>

**`ModelCandidates`** · `src/frontend/features/threads/threadStart.tsx:23-28` · interface · ×1 files · ×1 uses

```tsx
export interface ModelCandidates
```

<a id="interface-launchModelIn"></a>

**`launchModelIn`** · `src/frontend/features/threads/threadStart.tsx:31-34` · function · ×1 files · ×1 uses

```tsx
export function launchModelIn(harnesses: Harness[], stored: UserSettings["launch_model"]): ModelRef | null
```

The stored model for new sessions, null when its harness is no longer offered.
