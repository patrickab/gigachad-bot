# `src/frontend/features/editor/ShellTerminal.tsx`

Floating per-tab login shells on the backend host (xterm over the terminal WebSocket), opened by `t` or…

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
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentView`](#interface-AgentView) | type | ×1 | ×1 | The running processes (their tmux session) or a picker over the logs of finished ones. | `src/frontend/features/editor/ShellTerminal.tsx:22` |
| [`ShellTerminals`](#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:206-248` |
| [`openAgentTerminal`](#interface-openAgentTerminal) | function | ×1 | ×1 | Open the active tab's terminal on its repo's agent processes. | `src/frontend/features/editor/ShellTerminal.tsx:25-27` |
| [`OPEN_AGENT_TERMINAL_EVENT`](#interface-OPEN_AGENT_TERMINAL_EVENT) | constant | ×0 | ×0 | Window event that opens the active tab's terminal on the agent processes of its repo (`agent-proc`), detail: an… | `src/frontend/features/editor/ShellTerminal.tsx:19` |

<a id="interface-AgentView"></a>

**`AgentView`** · `src/frontend/features/editor/ShellTerminal.tsx:22` · type · ×1 files · ×1 uses

```tsx
export type AgentView
```

The running processes (their tmux session) or a picker over the logs of finished ones.

<a id="interface-ShellTerminals"></a>

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:206-248` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal.

- A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
- `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
- Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
  less) Esc is the program's, a double Esc hides the window
- `exit` ends the shell and closes the window, closing its tab hangs it up
- `openAgentTerminal(view)` replaces it with a view of the repo's agent processes (running: tmux, finished: log picker), `t` then shows that view again

<a id="interface-openAgentTerminal"></a>

**`openAgentTerminal`** · `src/frontend/features/editor/ShellTerminal.tsx:25-27` · function · ×1 files · ×1 uses

```tsx
export function openAgentTerminal(view: AgentView)
```

Open the active tab's terminal on its repo's agent processes.

<a id="interface-OPEN_AGENT_TERMINAL_EVENT"></a>

**`OPEN_AGENT_TERMINAL_EVENT`** · `src/frontend/features/editor/ShellTerminal.tsx:19` · constant · ×0 files · ×0 uses

```tsx
export const OPEN_AGENT_TERMINAL_EVENT
```

Window event that opens the active tab's terminal on the agent processes of its repo (`agent-proc`), detail: an `AgentView`.
