# `src/frontend/app/_components/App.tsx`

The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects.

A render error nothing further in catches ends here in a full-screen message with a button that mounts the app again, without reloading the page. Beside the shell it shows the app-wide messages that offer typed text a file does not hold, so these stay after the editor the text was typed in is gone.

Consumes:
- The startup read, settings, project and undo-delete contexts
- `components/ui/ReplacedTexts.tsx` for the list of lost-text messages

Provides:
- Settings, projects and undo of deletions to everything in the app
- The one place that renders the lost-text messages the Markdown editor and the notebook raise
- The `main-content` element that the root layout's skip link jumps to

Facts:
- The startup read provider is the outermost, around the settings and project providers

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/ReplacedTexts.tsx`](../../components/ui/ReplacedTexts.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/StartupReadContext.tsx`](../../contexts/StartupReadContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](AppEntry.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`App`](#interface-App) | function | ×1 | ×1 |  | `src/frontend/app/_components/App.tsx:12-29` |

<a id="interface-App"></a>

**`App`** · `src/frontend/app/_components/App.tsx:12-29` · function · ×1 files · ×1 uses

```tsx
export function App()
```
