# `src/frontend/features/pi/AgentPicker.tsx`

Picks the agent for a new thread in the composer row, and names it with its problems once the thread runs.

An agent is a definition the owner installed or wrote; `Coding` stands for using none.

Consumes:
- The shared list of agents and the thread's live summary and configuration
- The host access setting and the sign-in button for agents that need a login

Provides:
- The picker before a thread starts, and the label with an issues popover for a running thread

Facts:
- The picker is hidden without host access, which agents need
- The agent list is read on every mount because the owner edits agents outside the app
- A running thread's issues are read anew on every opening of the popover, which also shows why a deleted or invalid agent cannot be read
- The label shows nothing while the thread has no agent name yet

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](HostPicker.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentPicker`](#interface-AgentPicker) | function | ×1 | ×1 | Hidden without host access, which agents need. | `src/frontend/features/pi/AgentPicker.tsx:24-26` |
| [`ThreadAgentLabel`](#interface-ThreadAgentLabel) | function | ×1 | ×1 | `Coding` as plain text, a chosen agent opens its issues; nothing while the thread has no name for either. | `src/frontend/features/pi/AgentPicker.tsx:82-99` |

<a id="interface-AgentPicker"></a>

**`AgentPicker`** · `src/frontend/features/pi/AgentPicker.tsx:24-26` · function · ×1 files · ×1 uses

```tsx
export function AgentPicker(props: AgentPickerProps)
```

Hidden without host access, which agents need.

<a id="interface-ThreadAgentLabel"></a>

**`ThreadAgentLabel`** · `src/frontend/features/pi/AgentPicker.tsx:82-99` · function · ×1 files · ×1 uses

```tsx
export function ThreadAgentLabel({ threadId }: { threadId: ThreadId })
```

`Coding` as plain text, a chosen agent opens its issues; nothing while the thread has no name for either.
