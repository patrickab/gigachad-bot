# `src/frontend/features/chat/EnabledToolsContext.tsx`

Keeps which tools the model may call in each tab's chat, and remembers the last choice for new chats.

A chat starts with the user's last saved choice and then keeps what it started with, so toggling a tool in one tab does not change another. Sending a message reads the enabled tools from here.

Consumes:
- The per-user `enabled_tools` setting
- The tool table's names and defaults

Provides:
- The enabled tools of the enclosing tab's chat and a toggle for them
- Whether Deep Research and web search are enabled, which decides if the settings menu shows their sections

Invariants:
- A choice belongs to a tab and the chat it shows: another chat in the same tab starts anew
- Tools are independent: enabling one must never disable another

State:
- Choices and starting tools per tab in the provider; the last choice is saved as a user setting

Facts:
- The saved setting also lists the tools known then, so a newly added default-on tool starts enabled while a later opt-out sticks
- Tools pinned before the saved setting loaded are set aside once it does

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](composer/ComposerControls.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEnabledTools`](#interface-useEnabledTools) | function | ×3 | ×3 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` |
| [`EnabledToolsProvider`](#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` |

<a id="interface-useEnabledTools"></a>

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` · function · ×3 files · ×3 uses

```tsx
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat.

<a id="interface-EnabledToolsProvider"></a>

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```
