# `src/frontend/app/_components/App.tsx`

The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects.

A render error nothing further in catches ends here in a full-screen message with a button that mounts the app again, without reloading the page.

Consumes:
- The startup read, settings, project and undo-delete contexts

Provides:
- Settings, projects and undo of deletions to everything in the app
- The `main-content` element that the root layout's skip link jumps to

Facts:
- The startup read provider is the outermost, around the settings and project providers

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/StartupReadContext.tsx`](../../contexts/StartupReadContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](AppEntry.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`App`](#interface-App) | function | ×1 | ×1 | The whole app: the shell inside the providers every tab shares. | `src/frontend/app/_components/App.tsx:11-27` |

<a id="interface-App"></a>

**`App`** · `src/frontend/app/_components/App.tsx:11-27` · function · ×1 files · ×1 uses

```tsx
export function App()
```

The whole app: the shell inside the providers every tab shares.
