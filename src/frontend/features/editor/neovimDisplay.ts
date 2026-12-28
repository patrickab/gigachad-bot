// The xterm terminal that shows a Neovim session: draws its output, resizes without flicker, follows the app's theme and passes keys on.
import "@xterm/xterm/css/xterm.css"
import { retryImport } from "@/lib/retryImport"
import type { TerminalSize } from "./neovimSession"
import { openWhenVisible, type TerminalHandle } from "./terminalSlot"
import { TERMINAL_FONT_SIZE, terminalTheme } from "./terminalTheme"

/** Longest wait for Neovim's redraw after a resize before xterm resizes anyway. */
const REDRAW_TIMEOUT_MS = 500
// Synchronized output (DEC mode 2026): xterm holds rendering in between, Neovim wraps each redraw in it
const SYNC_START = "\x1b[?2026h"
const SYNC_END = "\x1b[?2026l"
// The kitty keyboard protocol's form: key 13 with the shift (2) or ctrl (5) modifier
const SHIFT_ENTER = "\x1b[13;2u"
const CTRL_ENTER = "\x1b[13;5u"
// One char per byte, so the ASCII marker can be found in raw output
const BYTE_DECODER = new TextDecoder("latin1")

export async function loadTerminalLibraries() {
  const [{ Terminal }, { FitAddon }, { WebglAddon }] = await retryImport(() => Promise.all([import("@xterm/xterm"), import("@xterm/addon-fit"), import("@xterm/addon-webgl")]))
  return { Terminal, FitAddon, WebglAddon }
}

type TerminalLibraries = Awaited<ReturnType<typeof loadTerminalLibraries>>

interface NeovimDisplayOptions {
  /** Whether Neovim redraws for a new size. Otherwise the terminal resizes on its own. */
  isConnected: () => boolean
  /** Send Shift+Enter and Ctrl+Enter as keys of their own, not as Enter. */
  hasCellKeys: boolean
  onInput: (bytes: Uint8Array<ArrayBuffer>) => void
  onResize: (size: TerminalSize) => void
  onBackground: (isLight: boolean) => void
  /** A redraw of Neovim is complete. */
  onRedrawn: () => void
}

export interface NeovimDisplay {
  terminal: TerminalHandle
  /** The element around the terminal. */
  host: HTMLElement
  size: () => TerminalSize
  write: (output: Uint8Array) => void
  /** Move focus to the closest focusable element around the terminal, else to the page. */
  giveFocusBack: () => void
  dispose: () => void
}

/** Whether a redraw ends in the latest output, also when its end marker is split between two chunks. */
function createRedrawDetector() {
  let tail = ""
  return (chunk: Uint8Array): boolean => {
    const scanned = tail + BYTE_DECODER.decode(chunk)
    tail = scanned.slice(1 - SYNC_END.length)
    return scanned.includes(SYNC_END)
  }
}

export function createNeovimDisplay({ Terminal, FitAddon, WebglAddon }: TerminalLibraries, { isConnected, hasCellKeys, onInput, onResize, onBackground, onRedrawn }: NeovimDisplayOptions): NeovimDisplay {
  const host = document.createElement("div")
  host.className = "h-full w-full font-mono"
  const xterm = new Terminal({ fontSize: TERMINAL_FONT_SIZE, cursorBlink: true, theme: terminalTheme(document.body).theme })
  const fitAddon = new FitAddon()
  xterm.loadAddon(fitAddon)

  const encoder = new TextEncoder()
  xterm.onData((data) => onInput(encoder.encode(data)))
  xterm.onBinary((data) => onInput(Uint8Array.from(data, (char) => char.charCodeAt(0))))
  xterm.onResize(onResize)
  // xterm sends a plain Enter for both, which Neovim cannot tell from Enter
  xterm.attachCustomKeyEventHandler((event) => {
    const isCellKey = event.key === "Enter" && event.shiftKey !== event.ctrlKey && !event.altKey && !event.metaKey
    if (!hasCellKeys || !isCellKey) return true
    event.preventDefault()
    if (event.type === "keydown") onInput(encoder.encode(event.shiftKey ? SHIFT_ENTER : CTRL_ENTER))
    return false
  })

  // A resize without flicker: Neovim redraws for the new size first while its output is held, then xterm resizes and
  // parses it under synchronized output, so only the result is painted
  let pendingResize: { size: TerminalSize; held: Uint8Array[]; timer: ReturnType<typeof setTimeout> } | null = null
  const applyResize = (isRedrawn: boolean) => {
    if (!pendingResize) return
    const { size, held, timer } = pendingResize
    pendingResize = null
    clearTimeout(timer)
    xterm.write(SYNC_START, () => {
      xterm.resize(size.cols, size.rows)
      // The slot may have changed size again meanwhile
      setTimeout(fit)
    })
    held.forEach((chunk) => xterm.write(chunk))
    if (!isRedrawn) xterm.write(SYNC_END)
  }
  const fit = () => {
    const state = openWhenVisible(xterm, host, WebglAddon)
    if (state === "hidden") return
    if (state === "opened") { fitAddon.fit(); return }
    const size = fitAddon.proposeDimensions()
    if (!size || Number.isNaN(size.cols) || Number.isNaN(size.rows) || pendingResize) return
    if (size.cols === xterm.cols && size.rows === xterm.rows) return
    if (!isConnected()) { xterm.resize(size.cols, size.rows); return }
    pendingResize = { size, held: [], timer: setTimeout(() => applyResize(false), REDRAW_TIMEOUT_MS) }
    onResize(size)
  }

  const endsRedraw = createRedrawDetector()
  const write = (output: Uint8Array) => {
    const isRedrawn = endsRedraw(output)
    if (pendingResize) {
      pendingResize.held.push(output)
      if (isRedrawn) applyResize(true)
    } else xterm.write(output)
    if (isRedrawn) onRedrawn()
  }

  // Neovim's own startup query for the background (OSC 11) can run before the slot has its colors, so it is told
  const applyTheme = (parent: HTMLElement) => {
    const { theme, isLight, minimumContrast } = terminalTheme(parent)
    xterm.options.theme = theme
    xterm.options.minimumContrastRatio = minimumContrast
    onBackground(isLight)
  }

  return {
    terminal: {
      attach: (parent) => { parent.appendChild(host); applyTheme(parent); fit() },
      detach: () => host.remove(),
      fit,
      restyle: () => { if (host.parentElement) applyTheme(host.parentElement) },
      focus: () => xterm.focus(),
    },
    host,
    size: () => ({ rows: xterm.rows, cols: xterm.cols }),
    write,
    giveFocusBack: () => {
      const around = host.parentElement?.closest<HTMLElement>("[tabindex]")
      if (around) around.focus({ preventScroll: true })
      else if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
    },
    dispose: () => {
      if (pendingResize) clearTimeout(pendingResize.timer)
      xterm.dispose()
    },
  }
}
