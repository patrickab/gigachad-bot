// Floating login shells on the backend host, one per tab. One can also show the running processes of an agent thread.
"use client"

import { useCallback, useEffect, useEffectEvent, useState } from "react"
import "@xterm/xterm/css/xterm.css"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useHostAccess } from "@/contexts/SettingsContext"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { tabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { terminalSessionUrl } from "@/lib/client"
import { copyText } from "@/lib/copyText"
import { platform } from "@/lib/platform"
import { retryImport } from "@/lib/retryImport"
import { TERMINAL_FONT_SIZE, shellTheme } from "./terminalTheme"
import { POLICY_VIOLATION, openWhenVisible, useTerminalSlot, type TerminalHandle } from "./terminalSlot"

/** Detail: the thread's id. */
const OPEN_AGENT_TERMINAL_EVENT = "open-agent-terminal"

/** Open the active tab's terminal on the running processes of agent thread `threadId`. */
export function openAgentTerminal(threadId: string) {
  window.dispatchEvent(new CustomEvent<string>(OPEN_AGENT_TERMINAL_EVENT, { detail: threadId }))
}

/** A second Esc this soon hides the window even while a program (vim, less) took the first one. */
const DOUBLE_ESCAPE_MS = 400

/** Processed output is reported in steps of this size: the backend pauses the program at 1 MB without a report. */
const PROCESSED_REPORT_BYTES = 128 * 1024

function isLeaveKey(event: KeyboardEvent): boolean {
  return event.key === "Escape" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey && !event.isComposing
}

/** Run a login shell in the working directory tab `tabId` has now, or show the running processes of agent thread `threadId`.
 *
 * - The shell lives until this unmounts, `exit` ends it or another `sessionKey` replaces it
 * - `onLeave` follows an Esc at the shell's prompt, or a double Esc while a program runs, which gets the first one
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
        try {
          const text = new TextDecoder().decode(Uint8Array.from(atob(payload), (char) => char.charCodeAt(0)))
          copyText(text).catch(() => {}) // No button to show a failure on
        } catch { /* malformed payload */ }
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

function ShellTerminalSlot({ terminal, failure, onRestart }: { terminal: TerminalHandle | null; failure: string | null; onRestart: () => void }) {
  const slotRef = useTerminalSlot(terminal)

  return (
    <div ref={slotRef} data-owns-keys className="relative min-h-0 flex-1 overflow-hidden">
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

/** One tab's shell, running also while its window is not `shown`. Unmounting hangs it up. */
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
    // `shellTheme` reads the black from the window's panel
    <FloatingWindow onClose={onClose} label={threadId === null ? "Terminal" : "Agent processes"} variant="terminal">
      <ShellTerminalSlot terminal={terminal} failure={failure} onRestart={onRestart} />
    </FloatingWindow>
  )
}

interface TabShellState {
  /** Names its run: a restart counts up. */
  key: number
  /** Whether its window is open while the tab is frontmost. */
  visible: boolean
  /** The agent thread whose running processes it shows, null for a login shell */
  threadId: string | null
}

/** The floating login shells of all tabs, for logins with host access on a platform that hosts a terminal.
 *
 * - `t` outside a text field opens the active tab's shell. It starts in the folder of the session, task or file the tab shows, else in the home directory
 * - Esc at the prompt or a click beside the window hides it. The shell keeps running and `t` shows it again
 * - `exit` or closing the tab ends the shell
 * - `openAgentTerminal` replaces it with the thread's running processes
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

  usePlainKeys({
    t: isTerminalOffered && activeTabId !== null
      ? () => update(activeTabId, (shell) => ({ key: shell?.key ?? 0, visible: true, threadId: shell?.threadId ?? null }))
      : undefined,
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
