# `src/frontend/features/editor/ShellTerminal.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)
- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../../lib/backend/urls.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShellTerminals`](#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access. | `src/frontend/features/editor/ShellTerminal.tsx:160-191` |

<a id="interface-ShellTerminals"></a>

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:160-191` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

Floating login shells on the backend host, one per tab, for logins with host access.

- A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
- `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
- Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
  less) Esc is the program's, a double Esc hides the window
- `exit` ends the shell and closes the window, closing its tab hangs it up
