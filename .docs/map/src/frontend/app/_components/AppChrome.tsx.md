# `src/frontend/app/_components/AppChrome.tsx`

?

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppSidebar.tsx`](AppSidebar.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/settings/LazySettings.ts`](../../features/settings/LazySettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppChrome`](#interface-AppChrome) | function | ×1 | ×2 | What the app shows once around its tabs: the sidebar, the pickers, the prompt editor and the Pi package gallery, which… | `src/frontend/app/_components/AppChrome.tsx:26-47` |

<a id="interface-AppChrome"></a>

**`AppChrome`** · `src/frontend/app/_components/AppChrome.tsx:26-47` · function · ×1 files · ×2 uses

```tsx
export function AppChrome({ onOpenChat, onOpenProject, onProjectRenamed, onNewChat, onOpenItem, reveal, children }: AppChromeProps)
```

What the app shows once around its tabs: the sidebar, the pickers, the prompt editor and the Pi package gallery, which stay open over every tab.
