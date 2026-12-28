# `src/frontend/features/threads/WorkspaceProgress.tsx`

Shows how far a workspace's merge or full run is: the share done, the time left and the list of checks.

Consumes:
- `gate_progress` of the thread's workspace, written by the factory

Provides:
- The share, time left and labels of a run, and the gate list component

Facts:
- It reads the factory's and merge queue's status texts for steps between gates, among them `queued for merge, N ahead`: a changed text shows raw and no longer withholds the time left
- A gate's share comes from its tests, else from its usual time, capped below full until it ends

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TimeLeft`](#interface-TimeLeft) | function | ×2 | ×2 | The time left, kept current; nothing while unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:123-126` |
| [`overallShare`](#interface-overallShare) | function | ×2 | ×2 | The share done of all gates, 0 to 1. Each weighs its usual time, or all the same while one is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:41-47` |
| [`GateList`](#interface-GateList) | function | ×1 | ×2 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:92-120` |
| [`GateProgress`](#interface-GateProgress) | type | ×1 | ×1 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:8` |
| [`clockLabel`](#interface-clockLabel) | function | ×1 | ×1 | `3:07`, from an hour on `1:02:07`. | `src/frontend/features/threads/WorkspaceProgress.tsx:84-90` |
| [`progressLabel`](#interface-progressLabel) | function | ×1 | ×2 | What runs now in a few words: the tests, the gate's place, or the step between two gates. | `src/frontend/features/threads/WorkspaceProgress.tsx:74-81` |
| [`timeLeftMs`](#interface-timeLeftMs) | function | ×1 | ×1 | The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` |
| [`timeLeftLabel`](#interface-timeLeftLabel) | function | ×0 | ×0 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:57-59` |

<a id="interface-TimeLeft"></a>

**`TimeLeft`** · `src/frontend/features/threads/WorkspaceProgress.tsx:123-126` · function · ×2 files · ×2 uses

```tsx
export function TimeLeft({ progress }: { progress: GateProgress })
```

The time left, kept current; nothing while unknown.

<a id="interface-overallShare"></a>

**`overallShare`** · `src/frontend/features/threads/WorkspaceProgress.tsx:41-47` · function · ×2 files · ×2 uses

```tsx
export function overallShare(progress: GateProgress, now: number): number
```

The share done of all gates, 0 to 1. Each weighs its usual time, or all the same while one is unknown.

<a id="interface-GateList"></a>

**`GateList`** · `src/frontend/features/threads/WorkspaceProgress.tsx:92-120` · function · ×1 files · ×2 uses

```tsx
export function GateList({ label, progress }: { label: string; progress: GateProgress })
```

<a id="interface-GateProgress"></a>

**`GateProgress`** · `src/frontend/features/threads/WorkspaceProgress.tsx:8` · type · ×1 files · ×1 uses

```tsx
export type GateProgress
```

<a id="interface-clockLabel"></a>

**`clockLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:84-90` · function · ×1 files · ×1 uses

```tsx
export function clockLabel(durationMs: number): string
```

`3:07`, from an hour on `1:02:07`.

<a id="interface-progressLabel"></a>

**`progressLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:74-81` · function · ×1 files · ×2 uses

```tsx
export function progressLabel(progress: GateProgress): string
```

What runs now in a few words: the tests, the gate's place, or the step between two gates.

<a id="interface-timeLeftMs"></a>

**`timeLeftMs`** · `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` · function · ×1 files · ×1 uses

```tsx
export function timeLeftMs(progress: GateProgress, now: number): number | null
```

The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown.

<a id="interface-timeLeftLabel"></a>

**`timeLeftLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:57-59` · function · ×0 files · ×0 uses

```tsx
export function timeLeftLabel(leftMs: number): string
```
