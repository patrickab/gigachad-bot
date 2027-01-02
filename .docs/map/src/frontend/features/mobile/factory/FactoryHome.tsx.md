# `src/frontend/features/mobile/factory/FactoryHome.tsx`

The phone's factory overview of one repository: what waits, what works, its supervisors and finished work.

A supervisor is an agent session that started factory tasks. The user picks the repository in the header and reaches a new task, a wave (a group of tasks) or a task from here.

Consumes:
- The factory's `repos.list` action and the current and older tasks and waves of a repository
- The agent session list and its repositories, for the default repository and the supervisors
- The watched standing of each supervisor session: its status, including review, merge and factory work

Provides:
- The repository in view as a hook: the last pick on this device, else the newest session's, else the first
- Records when the board is shown, ending the `open_board` interaction

State:
- The picked repository in browser storage (`mobile-factory-repo`)

Facts:
- The default repository stays unknown until the sessions and, if there are any, their repositories are read
- A wave's task gets a row of its own only while it waits; working and finished tasks are listed alone only without a wave
- A wave waits or works by the factory's `attention` flag, unless it is final
- Older finished work is read only once the user asks for more than the finished work at hand (15 are shown at first), so the button stays until that read has told whether there is more
- Supervisors are matched by thread id or harness session id against the tasks' origin

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SessionDot.tsx`](../../../components/ui/SessionDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](FactoryRows.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](../../threads/sessionStandings.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/factory/page.tsx`](../../../app/m/factory/page.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryHome`](#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:53-62` |
| [`useFactoryRepo`](#interface-useFactoryRepo) | function | ×1 | ×1 | The repository in view: the last pick on this device, else the newest session's, else the first; null until known. | `src/frontend/features/mobile/factory/FactoryHome.tsx:36-51` |

<a id="interface-FactoryHome"></a>

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:53-62` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

<a id="interface-useFactoryRepo"></a>

**`useFactoryRepo`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:36-51` · function · ×1 files · ×1 uses

```tsx
export function useFactoryRepo()
```

The repository in view: the last pick on this device, else the newest session's, else the first; null until known.
