# `src/frontend/features/mobile/factory`

The phone's screens of the agent factory: a repository's overview, and single waves and tasks with their actions.

With these screens the user follows and steers the agent factory's background coding work from the phone. A wave is a group of coding tasks that share one central branch.

The overview at `/m/factory` shows one repository, the last one picked on this device, else the newest session's, else the first (FactoryHome.tsx), and lists what waits for the user or the supervisor and what works. Its rows lead to the wave screen, with goal, tasks, reviews and findings, or to the task screen, with session, brief, handoff and changes. Both screens have a header menu that offers retry and cancel.

## Where to change

- Change which repository the phone's factory shows: `src/frontend/features/mobile/factory/FactoryHome.tsx`
- Change how a wave or task looks in a list: `src/frontend/features/mobile/factory/FactoryRows.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`FactoryHome.tsx`](factory/FactoryHome.tsx.md)         | The phone's factory overview of one repository: what waits, what works, its supervisors and finished work. |
| [`FactoryRows.tsx`](factory/FactoryRows.tsx.md)         | The phone factory's list rows: a wave with its progress and a task, each opening its own page. |
| [`TaskScreen.tsx`](factory/TaskScreen.tsx.md)           | The phone's page of one factory task: session, brief, handoff and changes, with actions and messages. |
| [`WaveScreen.tsx`](factory/WaveScreen.tsx.md)           | The phone's page of one factory wave: goal, tasks and reviews, with actions and a message field. |
| [`retryCancelMenu.tsx`](factory/retryCancelMenu.tsx.md) | The phone's menu to retry or cancel a factory task or wave, as far as the factory accepts it now. |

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
| [`FactoryHome`](factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:51-60` |
| [`TaskScreen`](factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` |
| [`WaveRow`](factory/FactoryRows.tsx.md#interface-WaveRow) | function | ×1 | ×2 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:24-41` |
| [`WaveScreen`](factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` |
| [`isWaveFinal`](factory/FactoryRows.tsx.md#interface-isWaveFinal) | constant | ×1 | ×2 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:15` |
| [`useFactoryRepo`](factory/FactoryHome.tsx.md#interface-useFactoryRepo) | function | ×1 | ×1 | The repository in view: the last pick on this device, else the newest session's, else the first; null until known. | `src/frontend/features/mobile/factory/FactoryHome.tsx:34-49` |

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:51-60` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`WaveRow`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:24-41` · function · ×1 files · ×2 uses

```tsx
export function WaveRow({ wave }: { wave: FactoryWaveRow })
```

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`isWaveFinal`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:15` · constant · ×1 files · ×2 uses

```tsx
export const isWaveFinal
```

**`useFactoryRepo`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:34-49` · function · ×1 files · ×1 uses

```tsx
export function useFactoryRepo()
```

The repository in view: the last pick on this device, else the newest session's, else the first; null until known.
