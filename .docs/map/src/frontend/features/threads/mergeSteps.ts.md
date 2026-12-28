# `src/frontend/features/threads/mergeSteps.ts`

Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run

Consumes:
- The backend's thread workspace: review rounds, landing, follow-up with its attempt limit, gate progress and full run
- Whether the session's agent works, which tells a fix under way

Provides:
- Steps with state and a few words of outcome, including finding counts by severity
- Why a merge stands still until the user acts

Facts:
- No steps before the first review or merge
- Findings without a severity count as other findings

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/WorkspaceProgress.tsx`](WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceSteps`](#interface-workspaceSteps) | function | ×3 | ×3 | Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited. | `src/frontend/features/threads/mergeSteps.ts:99-118` |
| [`ReviewFinding`](#interface-ReviewFinding) | type | ×1 | ×1 |  | `src/frontend/features/threads/mergeSteps.ts:7` |
| [`ReviewRound`](#interface-ReviewRound) | type | ×1 | ×2 |  | `src/frontend/features/threads/mergeSteps.ts:6` |
| [`RoundStep`](#interface-RoundStep) | interface | ×1 | ×1 |  | `src/frontend/features/threads/mergeSteps.ts:21` |
| [`SEVERITIES`](#interface-SEVERITIES) | constant | ×1 | ×1 |  | `src/frontend/features/threads/mergeSteps.ts:26` |
| [`StepState`](#interface-StepState) | type | ×1 | ×1 | `running` is an agent at work, `merging` gates and the merge itself, `failed` needs the user. | `src/frontend/features/threads/mergeSteps.ts:11` |
| [`WorkspaceStep`](#interface-WorkspaceStep) | type | ×1 | ×2 |  | `src/frontend/features/threads/mergeSteps.ts:23` |
| [`mergeFailure`](#interface-mergeFailure) | function | ×1 | ×1 | Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it. | `src/frontend/features/threads/mergeSteps.ts:87-94` |
| [`OtherStep`](#interface-OtherStep) | interface | ×0 | ×0 |  | `src/frontend/features/threads/mergeSteps.ts:22` |
| [`Severity`](#interface-Severity) | type | ×0 | ×0 |  | `src/frontend/features/threads/mergeSteps.ts:8` |

<a id="interface-workspaceSteps"></a>

**`workspaceSteps`** · `src/frontend/features/threads/mergeSteps.ts:99-118` · function · ×3 files · ×3 uses

```ts
export function workspaceSteps(workspace: ThreadWorkspace, isAgentWorking: boolean): WorkspaceStep[]
```

Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited.

<a id="interface-ReviewFinding"></a>

**`ReviewFinding`** · `src/frontend/features/threads/mergeSteps.ts:7` · type · ×1 files · ×1 uses

```ts
export type ReviewFinding
```

<a id="interface-ReviewRound"></a>

**`ReviewRound`** · `src/frontend/features/threads/mergeSteps.ts:6` · type · ×1 files · ×2 uses

```ts
export type ReviewRound
```

<a id="interface-RoundStep"></a>

**`RoundStep`** · `src/frontend/features/threads/mergeSteps.ts:21` · interface · ×1 files · ×1 uses

```ts
export interface RoundStep extends StepBase
```

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `src/frontend/features/threads/mergeSteps.ts:26` · constant · ×1 files · ×1 uses

```ts
export const SEVERITIES: readonly Severity[]
```

<a id="interface-StepState"></a>

**`StepState`** · `src/frontend/features/threads/mergeSteps.ts:11` · type · ×1 files · ×1 uses

```ts
export type StepState
```

`running` is an agent at work, `merging` gates and the merge itself, `failed` needs the user.

<a id="interface-WorkspaceStep"></a>

**`WorkspaceStep`** · `src/frontend/features/threads/mergeSteps.ts:23` · type · ×1 files · ×2 uses

```ts
export type WorkspaceStep
```

<a id="interface-mergeFailure"></a>

**`mergeFailure`** · `src/frontend/features/threads/mergeSteps.ts:87-94` · function · ×1 files · ×1 uses

```ts
export function mergeFailure({ state, last_land: landing, follow_up: followUp, conflict }: ThreadWorkspace): string | null
```

Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it.

<a id="interface-OtherStep"></a>

**`OtherStep`** · `src/frontend/features/threads/mergeSteps.ts:22` · interface · ×0 files · ×0 uses

```ts
export interface OtherStep extends StepBase
```

<a id="interface-Severity"></a>

**`Severity`** · `src/frontend/features/threads/mergeSteps.ts:8` · type · ×0 files · ×0 uses

```ts
export type Severity
```
