# `src/frontend/features/mobile/factory`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`FactoryHome.tsx`](factory/FactoryHome.tsx.md) | The phone's factory channel (`/m/factory`) of one repository: what waits for the user or the supervisor, what works,… |
| [`FactoryRows.tsx`](factory/FactoryRows.tsx.md) | The rows of the phone's factory: a wave with its progress and a task, each leading to its own screen. Used by the… |
| [`TaskScreen.tsx`](factory/TaskScreen.tsx.md)   | One factory task on the phone (`/m/task`): its session, brief, handoff and changes, with exactly the commands the core… |
| [`WaveScreen.tsx`](factory/WaveScreen.tsx.md)   | One factory wave on the phone (`/m/wave`): its goal, tasks, reviews with their findings and open notes, the commands… |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/review/`](review.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/m/factory/`](../../app/m/factory.md)
- [`src/frontend/app/m/task/`](../../app/m/task.md)
- [`src/frontend/app/m/wave/`](../../app/m/wave.md)
- [`src/frontend/features/mobile/new/`](new.md)
- [`src/frontend/features/mobile/thread/`](thread.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryHome`](factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` |
| [`TaskScreen`](factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` |
| [`WaveRow`](factory/FactoryRows.tsx.md#interface-WaveRow) | function | ×1 | ×2 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:25-42` |
| [`WaveScreen`](factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` |
| [`isWaveFinal`](factory/FactoryRows.tsx.md#interface-isWaveFinal) | constant | ×1 | ×2 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:16` |
| [`useFactoryRepo`](factory/FactoryHome.tsx.md#interface-useFactoryRepo) | function | ×1 | ×1 | The repository in view: the last pick on this device, else the newest session's, else the first; null until known. | `src/frontend/features/mobile/factory/FactoryHome.tsx:52-65` |

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`WaveRow`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:25-42` · function · ×1 files · ×2 uses

```tsx
export function WaveRow({ wave }: { wave: FactoryWaveRow })
```

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`isWaveFinal`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:16` · constant · ×1 files · ×2 uses

```tsx
export const isWaveFinal
```

**`useFactoryRepo`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:52-65` · function · ×1 files · ×1 uses

```tsx
export function useFactoryRepo()
```

The repository in view: the last pick on this device, else the newest session's, else the first; null until known.
