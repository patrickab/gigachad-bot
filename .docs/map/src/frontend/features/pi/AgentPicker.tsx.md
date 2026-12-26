# `src/frontend/features/pi/AgentPicker.tsx`

The agent in a composer's row (contract thread-agents): picked before a thread starts (`AgentPicker`), named once it…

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
| [`AgentPicker`](#interface-AgentPicker) | function | ×1 | ×1 | Dropdown that picks the agent a new thread starts with; hidden without host access, which agents need. | `src/frontend/features/pi/AgentPicker.tsx:29-31` |
| [`ThreadAgentLabel`](#interface-ThreadAgentLabel) | function | ×1 | ×1 | Names the agent of a thread: `Coding` as plain text, a chosen one opens its present issues; nothing for a thread that… | `src/frontend/features/pi/AgentPicker.tsx:86-103` |

<a id="interface-AgentPicker"></a>

**`AgentPicker`** · `src/frontend/features/pi/AgentPicker.tsx:29-31` · function · ×1 files · ×1 uses

```tsx
export function AgentPicker(props: AgentPickerProps)
```

Dropdown that picks the agent a new thread starts with; hidden without host access, which agents need.

<a id="interface-ThreadAgentLabel"></a>

**`ThreadAgentLabel`** · `src/frontend/features/pi/AgentPicker.tsx:86-103` · function · ×1 files · ×1 uses

```tsx
export function ThreadAgentLabel({ threadId }: { threadId: ThreadId })
```

Names the agent of a thread: `Coding` as plain text, a chosen one opens its present issues; nothing for a thread that has neither.
