# `src/frontend/app/_components/AppSidebar.tsx`

Renders the app's one Sidebar for the tab in front, apart from every chat, so streamed tokens never re-render…

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppSidebar`](#interface-AppSidebar) | constant | ×1 | ×1 | The sidebar of the tab in front, fed only by stable callbacks and stores the chat stream never touches. | `src/frontend/app/_components/AppSidebar.tsx:31-57` |

<a id="interface-AppSidebar"></a>

**`AppSidebar`** · `src/frontend/app/_components/AppSidebar.tsx:31-57` · constant · ×1 files · ×1 uses

```tsx
export const AppSidebar
```

The sidebar of the tab in front, fed only by stable callbacks and stores the chat stream never touches.
