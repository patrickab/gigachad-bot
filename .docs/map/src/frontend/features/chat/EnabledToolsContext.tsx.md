# `src/frontend/features/chat/EnabledToolsContext.tsx`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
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
| [`useEnabledTools`](#interface-useEnabledTools) | function | ×3 | ×3 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:36-44` |
| [`EnabledToolsProvider`](#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:61-106` |

<a id="interface-useEnabledTools"></a>

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:36-44` · function · ×3 files · ×3 uses

```tsx
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat.

<a id="interface-EnabledToolsProvider"></a>

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:61-106` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```
