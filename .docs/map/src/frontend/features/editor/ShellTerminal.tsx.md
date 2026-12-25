# `src/frontend/features/editor/ShellTerminal.tsx`

Floating terminal windows, one per tab, running a login shell on the backend host.

Lets a user with host access run commands beside a tab, in the folder the tab works in. The same window can show the running terminal processes of an agent thread instead of a shell. Pressing `t` outside a text field opens it.

Consumes:
- The backend's terminal socket: binary frames are terminal data, text frames are JSON messages
- The tab's working directory, read when the shell starts
- The platform's terminal feature and the login's host access; without either nothing opens

Provides:
- Hiding the window keeps the shell running; closing the tab or `exit` ends it
- Reports of the output processed so far, by which the backend holds a flooding program back
- A function that opens the active tab's terminal on an agent thread's running processes, from anywhere in the app through a window event
- A message with a restart button when the terminal's code still cannot be loaded after retries, or when the connection is lost
- The backend's close reason as the message when a thread's processes cannot be shown

Invariants:
- A new run key, thread or tab id starts a new shell, hangs up the old one and clears its failure message
- The report step stays below the backend's limit of unprocessed bytes, or output stops for good

State:
- One shell entry per tab (run number, visibility, shown thread) in the component; entries of closed tabs drop out on the next update

Facts:
- xterm discards writes once 50 MB wait in it, so output must not arrive faster than it is processed
- A single Esc is decided by the backend: at the prompt it hides the window, while a program runs the program gets it. A quick second Esc hides the window in the browser itself, without asking the backend
- Copying needs a text field fallback, because the browser clipboard API is missing on plain http
- Programs such as tmux copy through an escape sequence that is decoded here into the browser clipboard
- The window stays black in light mode, since terminal colours and prompts need a dark background, and the theme is read from it
- Closing the window of a failed process view drops it, so the next click on the running control asks the backend again

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)
- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/retryImport.ts`](../../lib/retryImport.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShellTerminals`](#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:213-255` |
| [`openAgentTerminal`](#interface-openAgentTerminal) | function | ×1 | ×1 | Open the active tab's terminal on the running processes of agent thread `threadId`. | `src/frontend/features/editor/ShellTerminal.tsx:24-26` |

<a id="interface-ShellTerminals"></a>

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:213-255` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal.

- A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
- `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
- Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
  less) Esc is the program's, a double Esc hides the window
- `exit` ends the shell and closes the window, closing its tab hangs it up
- `openAgentTerminal(threadId)` replaces it with the thread's running processes (their tmux session), `t` then shows them again

<a id="interface-openAgentTerminal"></a>

**`openAgentTerminal`** · `src/frontend/features/editor/ShellTerminal.tsx:24-26` · function · ×1 files · ×1 uses

```tsx
export function openAgentTerminal(threadId: string)
```

Open the active tab's terminal on the running processes of agent thread `threadId`.
