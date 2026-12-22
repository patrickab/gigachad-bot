# `src/frontend/features/navigation/TabManager.tsx`

The tab manager: open tabs (restored from sessionStorage), the active tab and the tab switcher's previews.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/navigation/useWorkspaceSwitch.ts`](useWorkspaceSwitch.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabManager`](#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:123-346` |
| [`TabManagerHandle`](#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:27-38` |

<a id="interface-TabManager"></a>

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:123-346` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, onTabsChange, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

<a id="interface-TabManagerHandle"></a>

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:27-38` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```
