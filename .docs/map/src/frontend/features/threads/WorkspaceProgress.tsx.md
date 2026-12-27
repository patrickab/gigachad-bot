# `src/frontend/features/threads/WorkspaceProgress.tsx`

How far the gates of a workspace's merge or full run are, for desktop and phone: the share and time left, a circle that…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LoadingCircle`](#interface-LoadingCircle) | function | ×3 | ×3 | A circle that fills clockwise from the top with the gates of a merge, empty before the first; `className` sizes and… | `src/frontend/features/threads/WorkspaceProgress.tsx:132-145` |
| [`TimeLeft`](#interface-TimeLeft) | function | ×2 | ×2 | The time left of `progress`, kept current; nothing while unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:148-151` |
| [`GateList`](#interface-GateList) | function | ×1 | ×2 | One line per gate: what a finished one took, how far the running one is. | `src/frontend/features/threads/WorkspaceProgress.tsx:97-125` |
| [`clockLabel`](#interface-clockLabel) | function | ×1 | ×1 | `3:07`, and `1:02:07` from an hour on. | `src/frontend/features/threads/WorkspaceProgress.tsx:88-94` |
| [`progressLabel`](#interface-progressLabel) | function | ×1 | ×2 | What runs now in a few words: the tests, the gate's place, or the step between two gates. | `src/frontend/features/threads/WorkspaceProgress.tsx:78-85` |
| [`timeLeftMs`](#interface-timeLeftMs) | function | ×1 | ×1 | The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:53-58` |
| [`GateProgress`](#interface-GateProgress) | type | ×0 | ×0 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:11` |
| [`overallShare`](#interface-overallShare) | function | ×0 | ×0 | All gates' share of 0 to 1. | `src/frontend/features/threads/WorkspaceProgress.tsx:44-50` |
| [`timeLeftLabel`](#interface-timeLeftLabel) | function | ×0 | ×0 | `~3 min`; the last minute says so, as its seconds are a guess. | `src/frontend/features/threads/WorkspaceProgress.tsx:61-63` |

<a id="interface-LoadingCircle"></a>

**`LoadingCircle`** · `src/frontend/features/threads/WorkspaceProgress.tsx:132-145` · function · ×3 files · ×3 uses

```tsx
export function LoadingCircle({ progress, className }: { progress: GateProgress | null; className?: string })
```

A circle that fills clockwise from the top with the gates of a merge, empty before the first; `className` sizes and places it. Decoration: text beside it tells the state.

<a id="interface-TimeLeft"></a>

**`TimeLeft`** · `src/frontend/features/threads/WorkspaceProgress.tsx:148-151` · function · ×2 files · ×2 uses

```tsx
export function TimeLeft({ progress }: { progress: GateProgress })
```

The time left of `progress`, kept current; nothing while unknown.

<a id="interface-GateList"></a>

**`GateList`** · `src/frontend/features/threads/WorkspaceProgress.tsx:97-125` · function · ×1 files · ×2 uses

```tsx
export function GateList({ label, progress }: { label: string; progress: GateProgress })
```

One line per gate: what a finished one took, how far the running one is.

<a id="interface-clockLabel"></a>

**`clockLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:88-94` · function · ×1 files · ×1 uses

```tsx
export function clockLabel(durationMs: number): string
```

`3:07`, and `1:02:07` from an hour on.

<a id="interface-progressLabel"></a>

**`progressLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:78-85` · function · ×1 files · ×2 uses

```tsx
export function progressLabel(progress: GateProgress): string
```

What runs now in a few words: the tests, the gate's place, or the step between two gates.

<a id="interface-timeLeftMs"></a>

**`timeLeftMs`** · `src/frontend/features/threads/WorkspaceProgress.tsx:53-58` · function · ×1 files · ×1 uses

```tsx
export function timeLeftMs(progress: GateProgress, now: number): number | null
```

The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown.

<a id="interface-GateProgress"></a>

**`GateProgress`** · `src/frontend/features/threads/WorkspaceProgress.tsx:11` · type · ×0 files · ×0 uses

```tsx
export type GateProgress
```

<a id="interface-overallShare"></a>

**`overallShare`** · `src/frontend/features/threads/WorkspaceProgress.tsx:44-50` · function · ×0 files · ×0 uses

```tsx
export function overallShare(progress: GateProgress, now: number): number
```

All gates' share of 0 to 1.

<a id="interface-timeLeftLabel"></a>

**`timeLeftLabel`** · `src/frontend/features/threads/WorkspaceProgress.tsx:61-63` · function · ×0 files · ×0 uses

```tsx
export function timeLeftLabel(leftMs: number): string
```

`~3 min`; the last minute says so, as its seconds are a guess.
