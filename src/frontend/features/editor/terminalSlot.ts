// Places a running terminal in the page: opens it once it is visible, keeps its size and colors, and keeps its keys from the app.
"use client"

import { useEffect, useRef, type RefObject } from "react"
import type { Terminal } from "@xterm/xterm"
import type { WebglAddon } from "@xterm/addon-webgl"
import { isResizing } from "@/components/ui/center"
import { useEventListener } from "@/hooks/useEventListener"
import { usePaletteKey } from "@/hooks/usePaletteKey"
import { useThemeName } from "@/hooks/useThemeName"
import { NERD_FONTS } from "./terminalTheme"

/** Close code of a session the account may not open. */
export const POLICY_VIOLATION = 1008

/** A running terminal whose host element survives React remounts. */
export interface TerminalHandle {
  attach: (parent: HTMLElement) => void
  detach: () => void
  fit: () => void
  focus: () => void
  /** Repaint with the colors of the current app theme. */
  restyle: () => void
}

/** Open `xterm` in `host` if that is visible: "opened" on the call that opened it, "open" after. */
export function openWhenVisible(xterm: Terminal, host: HTMLElement, Webgl: typeof WebglAddon): "hidden" | "opened" | "open" {
  // xterm measures its cells when it opens
  if (host.clientWidth === 0 || host.clientHeight === 0) return "hidden"
  if (xterm.element) return "open"
  // Canvas cannot resolve CSS variables
  xterm.options.fontFamily = `${NERD_FONTS}, ${getComputedStyle(host).fontFamily}`
  xterm.open(host)
  // WebGL draws box-drawing and block glyphs itself, so borders join like in kitty. Without it the DOM renderer stays.
  try {
    const webgl = new Webgl()
    webgl.onContextLoss(() => webgl.dispose())
    xterm.loadAddon(webgl)
  } catch { /* no WebGL2 */ }
  return "opened"
}

/** Show `terminal` in the returned slot and focus it. Keys stop at the slot, so app shortcuts never steal them. It refits once the size has been quiet for `fitDelayMs`, without it at once. */
export function useTerminalSlot(terminal: TerminalHandle | null, fitDelayMs?: number): RefObject<HTMLDivElement | null> {
  const slotRef = useRef<HTMLDivElement>(null)
  const theme = useThemeName()
  const paletteKey = usePaletteKey()

  useEventListener(slotRef, "keydown", (event) => event.stopPropagation())

  useEffect(() => {
    const slot = slotRef.current
    if (!slot || !terminal) return
    terminal.attach(slot)
    let fitTimer: ReturnType<typeof setTimeout> | undefined
    const observer = new ResizeObserver(() => {
      if (fitDelayMs === undefined) { terminal.fit(); return }
      clearTimeout(fitTimer)
      fitTimer = setTimeout(() => terminal.fit(), fitDelayMs)
    })
    observer.observe(slot)
    // A drag only scaled the terminal: its end is the final size, known after this frame's layout
    const unsubscribe = isResizing.subscribe(() => {
      if (!isResizing.get()) requestAnimationFrame(() => setTimeout(() => terminal.fit()))
    })
    terminal.focus()
    return () => {
      clearTimeout(fitTimer)
      observer.disconnect()
      unsubscribe()
      terminal.detach()
    }
  }, [terminal, fitDelayMs])

  useEffect(() => { terminal?.restyle() }, [terminal, theme, paletteKey])

  return slotRef
}
