// Floating per-tab login shells on the backend host (xterm over the terminal WebSocket), opened by `t` or `openAgentTerminal`.
// - Offered only where the platform hosts a terminal (`platform.hasFeature`) and the login has host access
// - Works with `terminalSlot` (the xterm instance and its socket) and `tabWorkingDirectory` (where a shell starts)
"use client"

import { useCallback, useEffect, useEffectEvent, useState } from "react"
import "@xterm/xterm/css/xterm.css"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useEventListener } from "@/hooks/useEventListener"
import { tabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { terminalSessionUrl } from "@/lib/client"
import { platform } from "@/lib/platform"
import { retryImport } from "@/lib/retryImport"
import { isEditableTarget } from "@/lib/utils"
import { TERMINAL_FONT_SIZE, shellTheme } from "./terminalTheme"
import { POLICY_VIOLATION, openWhenVisible, useTerminalSlot, type TerminalHandle } from "./terminalSlot"

/** Window event that opens the active tab's terminal on an agent thread's running processes, detail: the thread's id. */
const OPEN_AGENT_TERMINAL_EVENT = "open-agent-terminal"

/** Open the active tab's terminal on the running processes of agent thread `threadId`. */
export function openAgentTerminal(threadId: string) {
  window.dispatchEvent(new CustomEvent<string>(OPEN_AGENT_TERMINAL_EVENT, { detail: threadId }))
}

/** A second Esc this soon hides the window even while a program (vim, less) took the first one. */
const DOUBLE_ESCAPE_MS = 400

/** Processed output is reported in steps of this size, well below the backend's limit of 1 MB on its way. */
const PROCESSED_REPORT_BYTES = 128 * 1024

// navigator.clipboard exists only on https or localhost; plain http over the tailnet needs the textarea fallback
function copyText(text: string) {
  if (window.isSecureContext && navigator.clipboard) { void navigator.clipboard.writeText(text).catch(() => copyViaTextarea(text)); return }
  copyViaTextarea(text)
}

function copyViaTextarea(text: string) {
  const active = window.document.activeElement as HTMLElement | null
  const area = window.document.createElement("textarea")
  area.value = text
  area.style.position = "fixed"
  area.style.opacity = "0"
  window.document.body.appendChild(area)
  area.select()
  window.document.execCommand("copy")
  area.remove()
  active?.focus()
}

/** A bare `t` typed outside text fields (composers, inputs, terminals) that nothing else took. */
function isOpenTerminalKey(event: KeyboardEvent): boolean {
  const hasModifier = event.ctrlKey || event.metaKey || event.altKey
  return event.key === "t" && !hasModifier && !event.repeat && !event.isComposing && !event.defaultPrevented && !isEditableTarget(event.target, { includeSelect: true })
}

/** A bare Esc, the key that leaves the terminal. */
function isLeaveKey(event: KeyboardEvent): boolean {
  return event.key === "Escape" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey && !event.isComposing
}

/** Run one backend login shell for tab `tabId`, in the tab's working directory as it is when the shell starts. A new `sessionKey` starts a new one.
 *
 * - With `threadId` it shows that agent thread's running processes instead; the backend says why when it cannot
 * - `onExit` follows the shell's `exit`
 * - `onLeave` follows an Esc at the shell's prompt, or a double Esc while a program runs (the program gets the first one)
 */
function useShellSession(tabId: string, sessionKey: number, threadId: string | null, onExit: () => void, onLeave: () => void) {
  const [terminal, setTerminal] = useState<TerminalHandle | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const exit = useEffectEvent(onExit)
  const leave = useEffectEvent(onLeave)

  useEffect(() => {
    let disposed = false
    let dispose = () => {}

    void (async () => {
      let modules
      try {
        modules = await retryImport(() => Promise.all([import("@xterm/xterm"), import("@xterm/addon-fit"), import("@xterm/addon-webgl"), import("@xterm/addon-web-links")]))
      } catch {
        if (!disposed) setFailure("Could not load the terminal.")
        return
      }
      if (disposed) return
      const [{ Terminal }, { FitAddon }, { WebglAddon }, { WebLinksAddon }] = modules
      const host = window.document.createElement("div")
      host.className = "h-full w-full font-mono"
      const xterm = new Terminal({ fontSize: TERMINAL_FONT_SIZE, cursorBlink: true, theme: shellTheme(window.document.body) })
      const fitAddon = new FitAddon()
      xterm.loadAddon(fitAddon)
      xterm.loadAddon(new WebLinksAddon((_event, uri) => { window.open(uri, "_blank", "noopener") }))
      // OSC 52: programs like tmux copy a selection by sending it base64-encoded; it lands in the browser's clipboard
      xterm.parser.registerOscHandler(52, (data) => {
        const payload = data.slice(data.indexOf(";") + 1)
        if (payload === "?") return true
        try { copyText(new TextDecoder().decode(Uint8Array.from(atob(payload), (char) => char.charCodeAt(0)))) } catch { /* malformed payload */ }
        return true
      })
      let exited = false

      const socket = new WebSocket(terminalSessionUrl())
      socket.binaryType = "arraybuffer"
      const send = (data: string | Uint8Array<ArrayBuffer>) => { if (socket.readyState === WebSocket.OPEN) socket.send(data) }
      const encoder = new TextEncoder()
      socket.onopen = () => send(JSON.stringify({ type: "open", rows: xterm.rows, cols: xterm.cols, cwd: tabWorkingDirectory(tabId), thread: threadId }))
      // The backend holds the program back by these reports: xterm discards output once too much of it waits
      let processedBytes = 0
      let reportedBytes = 0
      const reportProcessed = (byteCount: number) => {
        processedBytes += byteCount
        if (processedBytes - reportedBytes < PROCESSED_REPORT_BYTES) return
        reportedBytes = processedBytes
        send(JSON.stringify({ type: "processed", bytes: processedBytes }))
      }
      socket.onmessage = (event: MessageEvent<ArrayBuffer | string>) => {
        if (typeof event.data !== "string") {
          const output = new Uint8Array(event.data)
          xterm.write(output, () => reportProcessed(output.byteLength))
          return
        }
        const message = JSON.parse(event.data)
        if (message.type === "exit") exited = true
        else if (message.type === "leave") leave()
      }
      socket.onclose = (event) => {
        if (disposed) return
        if (exited) exit()
        else if (event.reason) setFailure(event.reason)
        else setFailure(event.code === POLICY_VIOLATION ? "The terminal is not enabled for this account." : "Lost the connection to the terminal.")
      }
      xterm.onData((data) => send(encoder.encode(data)))
      xterm.onBinary((data) => send(Uint8Array.from(data, (char) => char.charCodeAt(0))))
      xterm.onResize(({ rows, cols }) => send(JSON.stringify({ type: "resize", rows, cols })))
      // Esc is the backend's call: at the prompt it leaves, while a program runs the program gets it
      let lastEscape = -Infinity
      xterm.attachCustomKeyEventHandler((event) => {
        if (!isLeaveKey(event)) return true
        event.preventDefault()
        if (event.type !== "keydown" || event.repeat) return false
        const isDouble = event.timeStamp - lastEscape < DOUBLE_ESCAPE_MS
        if (isDouble) leave()
        else send(JSON.stringify({ type: "escape" }))
        lastEscape = isDouble ? -Infinity : event.timeStamp
        return false
      })

      const fit = () => { if (openWhenVisible(xterm, host, WebglAddon) !== "hidden") fitAddon.fit() }
      const restyle = () => { if (host.parentElement) xterm.options.theme = shellTheme(host.parentElement) }

      setTerminal({
        attach: (parent) => { parent.appendChild(host); restyle(); fit() },
        detach: () => host.remove(),
        fit,
        focus: () => xterm.focus(),
        restyle,
      })
      dispose = () => { socket.close(); xterm.dispose() }
    })()

    return () => {
      disposed = true
      dispose()
      setTerminal(null)
      setFailure(null)
    }
  }, [tabId, sessionKey, threadId])

  return { terminal, failure }
}

/** Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. */
function ShellTerminalSlot({ terminal, failure, onRestart }: { terminal: TerminalHandle | null; failure: string | null; onRestart: () => void }) {
  const slotRef = useTerminalSlot(terminal)

  return (
    <div ref={slotRef} data-terminal className="relative min-h-0 flex-1 overflow-hidden">
      {failure && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-paper text-xs text-ink-faint">
          <span>{failure}</span>
          <button onClick={onRestart} className="rounded px-2 py-1 text-ink-subtle hover:text-ink hover:bg-hover transition-colors">
            Restart terminal
          </button>
        </div>
      )}
    </div>
  )
}

/** One tab's shell: `sessionKey` names its run, the window shows while `shown`. Unmounting hangs the shell up. */
function TabShell({ tabId, sessionKey, threadId, shown, onExit, onHide, onRestart }: {
  tabId: string
  sessionKey: number
  threadId: string | null
  shown: boolean
  onExit: () => void
  onHide: () => void
  onRestart: () => void
}) {
  const { terminal, failure } = useShellSession(tabId, sessionKey, threadId, onExit, onHide)
  // A failed look at the processes is dropped, not hidden: the next click on the running control looks again
  const onClose = threadId !== null && failure !== null ? onExit : onHide
  if (!shown) return null
  return (
    // Black in both modes, xterm's colors and prompts need a dark background. `shellTheme` reads it from here
    <FloatingWindow onClose={onClose} label={threadId === null ? "Terminal" : "Agent processes"} panelClassName="h-[66.667vh] max-h-full w-[66.667vw] max-w-full p-3 bg-[#000]">
      <ShellTerminalSlot terminal={terminal} failure={failure} onRestart={onRestart} />
    </FloatingWindow>
  )
}

/** A tab's shell: `key` names its run (a restart counts up), `visible` whether its window is open while the tab is frontmost. */
interface TabShellState {
  key: number
  visible: boolean
  /** The agent thread whose running processes it shows, null for a login shell */
  threadId: string | null
}

/** Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal.
 *
 * - A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
 * - `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
 * - Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
 *   less) Esc is the program's, a double Esc hides the window
 * - `exit` ends the shell and closes the window, closing its tab hangs it up
 * - `openAgentTerminal(threadId)` replaces it with the thread's running processes (their tmux session), `t` then shows them again
 */
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] }) {
  const isTerminalOffered = useHostAccess() && platform.hasFeature("terminal")
  const [shells, setShells] = useState<ReadonlyMap<string, TabShellState>>(new Map())
  // Shells of closed tabs leave the state here, their windows already unmounted with the tab
  const update = useCallback((tabId: string, change: (shell: TabShellState | undefined) => TabShellState | undefined) => {
    setShells((current) => {
      const next = new Map([...current].filter(([id]) => tabIds.includes(id)))
      const changed = change(current.get(tabId))
      if (changed) next.set(tabId, changed)
      else next.delete(tabId)
      return next
    })
  }, [tabIds])

  useEventListener("document", "keydown", (event) => {
    if (!isTerminalOffered || activeTabId === null || !isOpenTerminalKey(event)) return
    event.preventDefault()
    update(activeTabId, (shell) => ({ key: shell?.key ?? 0, visible: true, threadId: shell?.threadId ?? null }))
  })

  useEffect(() => {
    const open = (event: Event) => {
      if (!isTerminalOffered || activeTabId === null) return
      const threadId = (event as CustomEvent<string>).detail
      update(activeTabId, (shell) => shell?.threadId === threadId ? { ...shell, visible: true } : { key: (shell?.key ?? 0) + 1, visible: true, threadId })
    }
    window.addEventListener(OPEN_AGENT_TERMINAL_EVENT, open)
    return () => window.removeEventListener(OPEN_AGENT_TERMINAL_EVENT, open)
  }, [isTerminalOffered, activeTabId, update])

  return [...shells].filter(([tabId]) => tabIds.includes(tabId)).map(([tabId, shell]) => (
    <TabShell
      key={tabId}
      tabId={tabId}
      sessionKey={shell.key}
      threadId={shell.threadId}
      shown={shell.visible && tabId === activeTabId}
      onExit={() => update(tabId, () => undefined)}
      onHide={() => update(tabId, (current) => current && { ...current, visible: false })}
      onRestart={() => update(tabId, (current) => current && { ...current, key: current.key + 1 })}
    />
  ))
}
