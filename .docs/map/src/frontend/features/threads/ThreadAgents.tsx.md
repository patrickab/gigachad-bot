# `src/frontend/features/threads/ThreadAgents.tsx`

The agents working for a thread, its subagents and its factory agents, as one list: behind a count in the top bar while…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/SessionDot.tsx`](../../components/ui/SessionDot.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/threads/ThreadSubagents.tsx`](ThreadSubagents.tsx.md)
- [`src/frontend/features/threads/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](useThreadWork.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentList`](#interface-AgentList) | function | ×1 | ×1 | Newest first per kind; the finished ones in one fold, which is open once nothing else is listed. | `src/frontend/features/threads/ThreadAgents.tsx:211-246` |
| [`AgentsBehindCost`](#interface-AgentsBehindCost) | function | ×1 | ×2 | The composer's cost (`children`, read out as `label`): a press lists the thread's agents, if it has any. | `src/frontend/features/threads/ThreadAgents.tsx:170-190` |
| [`AgentsPopover`](#interface-AgentsPopover) | function | ×1 | ×2 | How many agents work; a press lists all of the thread's. Nothing while none works, unless the list is open. | `src/frontend/features/threads/ThreadAgents.tsx:144-167` |
| [`FactoryAgents`](#interface-FactoryAgents) | type | ×1 | ×2 | What the list needs of a thread's factory work. | `src/frontend/features/threads/ThreadAgents.tsx:62` |
| [`listedSubagents`](#interface-listedSubagents) | function | ×1 | ×1 |  | `src/frontend/features/threads/ThreadAgents.tsx:66-77` |
| [`ListedAgent`](#interface-ListedAgent) | interface | ×0 | ×0 | An agent as the list shows it, whoever started it. | `src/frontend/features/threads/ThreadAgents.tsx:25-37` |
| [`listedFactoryAgents`](#interface-listedFactoryAgents) | function | ×0 | ×0 | Those at work from `active`, which is read more often, and the others of `recent`. One just ended stays at work until… | `src/frontend/features/threads/ThreadAgents.tsx:80-100` |

<a id="interface-AgentList"></a>

**`AgentList`** · `src/frontend/features/threads/ThreadAgents.tsx:211-246` · function · ×1 files · ×1 uses

```tsx
export function AgentList({ agents, onOpenFactoryAgent }: { agents: readonly ListedAgent[]; onOpenFactoryAgent?: ((id: string) => void) | null })
```

Newest first per kind; the finished ones in one fold, which is open once nothing else is listed.

<a id="interface-AgentsBehindCost"></a>

**`AgentsBehindCost`** · `src/frontend/features/threads/ThreadAgents.tsx:170-190` · function · ×1 files · ×2 uses

```tsx
export function AgentsBehindCost({ threadId, factory = NO_FACTORY, label, children }: ThreadAgentsProps & { label: string; children: ReactNode })
```

The composer's cost (`children`, read out as `label`): a press lists the thread's agents, if it has any.

<a id="interface-AgentsPopover"></a>

**`AgentsPopover`** · `src/frontend/features/threads/ThreadAgents.tsx:144-167` · function · ×1 files · ×2 uses

```tsx
export function AgentsPopover({ threadId, factory = NO_FACTORY }: ThreadAgentsProps)
```

How many agents work; a press lists all of the thread's. Nothing while none works, unless the list is open.

<a id="interface-FactoryAgents"></a>

**`FactoryAgents`** · `src/frontend/features/threads/ThreadAgents.tsx:62` · type · ×1 files · ×2 uses

```tsx
export type FactoryAgents
```

What the list needs of a thread's factory work.

<a id="interface-listedSubagents"></a>

**`listedSubagents`** · `src/frontend/features/threads/ThreadAgents.tsx:66-77` · function · ×1 files · ×1 uses

```tsx
export function listedSubagents(threadId: string, subagents: readonly Subagent[]): ListedAgent[]
```

<a id="interface-ListedAgent"></a>

**`ListedAgent`** · `src/frontend/features/threads/ThreadAgents.tsx:25-37` · interface · ×0 files · ×0 uses

```tsx
export interface ListedAgent
```

An agent as the list shows it, whoever started it.

<a id="interface-listedFactoryAgents"></a>

**`listedFactoryAgents`** · `src/frontend/features/threads/ThreadAgents.tsx:80-100` · function · ×0 files · ×0 uses

```tsx
export function listedFactoryAgents(active: readonly FactoryAgentRow[], recent: readonly FactoryAgentRow[], waves: readonly FactoryWaveRow[]): ListedAgent[]
```

Those at work from `active`, which is read more often, and the others of `recent`. One just ended stays at work until `recent` tells how it ended.
