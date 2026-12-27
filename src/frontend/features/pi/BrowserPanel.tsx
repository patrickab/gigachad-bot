// The thread's browser as a pinned tab of the tab's file panel (`PinnedPanel`, a portal), contract session-browser.
// - Pure view over `useThreadBrowser.tsx`'s `BrowserView`: the canvas it draws frames into, control status, take/release
// - Reports whether it has a size (a hidden pinned tab or app tab is `display: none`, so 0x0); a collapsed file panel keeps it,
//   so `useThreadBrowser.tsx` also asks the panel: the stream runs only while both say shown
// - The page's viewport follows the panel's aspect (debounced), so the canvas fills it; a frame of another size is fitted
// - The stream pauses on the last image while the agent is quiet (genai-host); the tab's dot shows it acting, also while hidden
// - Without a running browser it says so and offers to start one: watching starts none
// - Input is mapped to page coordinates
//   (`x * deviceWidth / canvas CSS width`) and sent only while this view holds control
// - While control is held the canvas owns every key: native listeners stop it before the app's document and window shortcuts,
//   `data-terminal` makes the shortcuts of the capture phase, which run before any listener here, leave it alone
"use client"

import { useCallback, useEffect, useRef, useState, type MouseEvent, type ReactNode, type RefObject, type WheelEvent } from "react"
import { Globe } from "lucide-react"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { PinnedPanel } from "@/features/editor/FilePanel"
import { useEventListener } from "@/hooks/useEventListener"
import type { BrowserPage, BrowserStatus, MouseButton } from "@/lib/client"
import type { BrowserView, DeviceSize } from "./useThreadBrowser"

export const BROWSER_TAB_ID = "browser"
/** The file panel's pinned tab after the factory (0) and /btw (1). */
const BROWSER_TAB_ORDER = 2
const MIN_PAGE_WIDTH = 960
/** Viewport sizes are multiples of this, so a panel resized by a few pixels keeps the page's size. */
const VIEWPORT_STEP = 8
const VIEWPORT_DEBOUNCE_MS = 250
const MOUSE_BUTTONS: Record<number, MouseButton> = { 0: "left", 1: "middle", 2: "right" }
export const PANEL_BUTTON_CLASS = "rounded-md px-2 py-0.5 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink disabled:opacity-40"

/** `pageButton`: what the user can do with the page the agent is on, given its address. */
type BrowserProps = { browser: BrowserView; onShownChange: (isShown: boolean) => void; pageButton?: (agentPage: string) => ReactNode }

/** The size of the element `ref` points at, kept current. */
function useElementSize<T extends HTMLElement>(): [RefObject<T | null>, DeviceSize] {
  const ref = useRef<T>(null)
  const [size, setSize] = useState<DeviceSize>({ width: 0, height: 0 })
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize((previous) => (previous.width === width && previous.height === height ? previous : { width, height }))
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, size]
}

/** The largest size of `content` inside `box`, aspect kept. */
function fitted(content: DeviceSize, box: DeviceSize): DeviceSize {
  const scale = Math.min(box.width / content.width, box.height / content.height)
  return { width: content.width * scale, height: content.height * scale }
}

/** The page's viewport that fills `stage`: its aspect, at least `MIN_PAGE_WIDTH` wide so pages keep their desktop layout. */
function pageViewport(stage: DeviceSize): DeviceSize {
  const width = Math.max(MIN_PAGE_WIDTH, stage.width)
  const height = (width * stage.height) / stage.width
  const toStep = (length: number) => Math.round(length / VIEWPORT_STEP) * VIEWPORT_STEP
  return { width: toStep(width), height: toStep(height) }
}

function controlLabel(status: BrowserStatus): string {
  if (status.isHeldByYou) return "You have control"
  return status.holder === "human" ? "Another view has control" : "Agent has control"
}

function agentActivity(status: BrowserStatus): string | null {
  if (status.isAgentActing) return "Agent acting"
  if (!status.lastAgentActionAt) return null
  return `Agent last acted ${new Date(status.lastAgentActionAt).toLocaleTimeString()}`
}

function StatusBar({ browser, pageButton }: Pick<BrowserProps, "browser" | "pageButton">) {
  const page = browser.pages.find((open) => open.isActive)
  const { connection, status, setControl } = browser
  const isOpen = connection.state === "open"
  const tone: StatusTone = connection.state === "refused" ? "error" : !isOpen ? "idle" : status?.isAgentActing ? "active" : "ready"
  const connectionLabel = connection.state === "connecting" ? "Connecting…" : connection.state === "reconnecting" ? "Reconnecting…" : null
  const activity = status && agentActivity(status)
  const canControl = isOpen && status?.isRunning === true
  return (
    <div className="flex flex-col gap-1 px-3 py-2 text-xs text-ink-muted">
      <div className="flex items-center gap-2">
        <StatusDot tone={tone} />
        <span className="min-w-0 flex-1 truncate">
          {connectionLabel ?? (status ? controlLabel(status) : null)}
          {activity && <span className="text-ink-subtle"> · {activity}</span>}
        </span>
        {page && pageButton?.(page.url)}
        <button type="button" className={PANEL_BUTTON_CLASS} disabled={!canControl} onClick={() => setControl(!status?.isHeldByYou)}>
          {status?.isHeldByYou ? "Release control" : "Take control"}
        </button>
      </div>
      {connection.closeReason && <p role="status" className="break-words text-danger">{connection.closeReason}</p>}
    </div>
  )
}

/** The pages the agent has open, the streamed one marked; only shown, never switched from here. */
function OpenPages({ pages }: { pages: BrowserPage[] }) {
  if (pages.length < 2) return null
  return (
    <ul aria-label="Pages the agent has open" className="flex gap-3 overflow-x-auto px-3 pb-2 text-xs">
      {pages.map((page) => (
        <li
          key={page.id}
          title={page.url}
          aria-current={page.isActive ? "page" : undefined}
          className={page.isActive ? "max-w-48 shrink-0 truncate text-ink" : "max-w-48 shrink-0 truncate text-ink-subtle"}
        >
          {page.title || page.url}
        </li>
      ))}
    </ul>
  )
}

/** The page canvas; forwards mouse, wheel and keyboard input in page coordinates while this view holds control. */
function BrowserCanvas({ browser, stageSize }: { browser: BrowserView; stageSize: DeviceSize }) {
  const { canvasRef, sendInput, deviceSize } = browser
  const isHeldByYou = browser.status?.isHeldByYou ?? false
  const keyTargetRef = useRef<HTMLCanvasElement>(null)
  const attachCanvas = useCallback((canvas: HTMLCanvasElement | null) => {
    keyTargetRef.current = canvas
    canvasRef(canvas)
  }, [canvasRef])

  // Native: React's root can be the document, where a synthetic stopPropagation comes too late for the app's shortcuts
  useEventListener(keyTargetRef, "keydown", (event) => {
    event.preventDefault()
    event.stopPropagation()
    const { key, code } = event
    const isCharacter = key.length === 1
    sendInput({ type: "input_keyboard", eventType: "keyDown", key, code, ...(isCharacter && { text: key }) })
  }, { active: isHeldByYou })
  useEventListener(keyTargetRef, "keyup", (event) => {
    event.preventDefault()
    event.stopPropagation()
    sendInput({ type: "input_keyboard", eventType: "keyUp", key: event.key, code: event.code })
  }, { active: isHeldByYou })

  // One canvas throughout: it holds the drawn page, hidden until the first frame names the page size
  if (!deviceSize) return <canvas ref={attachCanvas} hidden />
  const size = fitted(deviceSize, stageSize)

  const pagePoint = (event: MouseEvent<HTMLCanvasElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    return {
      x: ((event.clientX - bounds.left) * deviceSize.width) / bounds.width,
      y: ((event.clientY - bounds.top) * deviceSize.height) / bounds.height,
    }
  }
  const onMouseButton = (eventType: "mousePressed" | "mouseReleased") => (event: MouseEvent<HTMLCanvasElement>) => {
    const button = MOUSE_BUTTONS[event.button]
    if (!isHeldByYou || !button) return
    if (eventType === "mousePressed") event.currentTarget.focus()
    sendInput({ type: "input_mouse", eventType, ...pagePoint(event), button, clickCount: event.detail })
  }
  const onMouseMove = (event: MouseEvent<HTMLCanvasElement>) => {
    if (isHeldByYou) sendInput({ type: "input_mouse", eventType: "mouseMoved", ...pagePoint(event), button: "none" })
  }
  const onWheel = (event: WheelEvent<HTMLCanvasElement>) => {
    if (isHeldByYou) sendInput({ type: "input_mouse", eventType: "mouseWheel", ...pagePoint(event), deltaX: event.deltaX, deltaY: event.deltaY })
  }

  return (
    <canvas
      ref={attachCanvas}
      tabIndex={0}
      data-terminal={isHeldByYou ? "" : undefined}
      aria-label="Agent browser"
      style={{ width: size.width, height: size.height }}
      className={isHeldByYou ? "cursor-default outline-none" : "cursor-not-allowed outline-none"}
      onMouseDown={onMouseButton("mousePressed")}
      onMouseUp={onMouseButton("mouseReleased")}
      onMouseMove={onMouseMove}
      onWheel={onWheel}
      onContextMenu={(event) => { if (isHeldByYou) event.preventDefault() }}
    />
  )
}

/** The thread's browser: status and control on top, the live page below, fitted to the panel. */
export function BrowserPanel({ browser, onShownChange, pageButton }: BrowserProps) {
  const [stageRef, stageSize] = useElementSize<HTMLDivElement>()
  const isShown = stageSize.width > 0 && stageSize.height > 0
  useEffect(() => onShownChange(isShown), [isShown, onShownChange])
  const { setViewport } = browser
  useEffect(() => {
    if (!isShown) return
    const timer = setTimeout(() => setViewport(pageViewport(stageSize)), VIEWPORT_DEBOUNCE_MS)
    return () => clearTimeout(timer)
  }, [isShown, stageSize, setViewport])
  return (
    <section aria-label="Browser" className="flex min-h-0 flex-1 flex-col">
      <StatusBar browser={browser} pageButton={pageButton} />
      <OpenPages pages={browser.pages} />
      <div ref={stageRef} className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
        <BrowserCanvas browser={browser} stageSize={stageSize} />
        {browser.status?.isRunning === false && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-surface text-xs text-ink-faint">
            <span role="status">The browser is closed</span>
            <button type="button" className={PANEL_BUTTON_CLASS} onClick={browser.start}>Start browser</button>
          </div>
        )}
      </div>
    </section>
  )
}

/** The browser as a tab of the file panel. */
export function BrowserTab({ isActing, onClose, revealKey, ...props }: BrowserProps & { isActing: boolean; onClose: () => void; revealKey: string | null }) {
  return (
    <PinnedPanel id={BROWSER_TAB_ID} label="Agent" icon={Globe} order={BROWSER_TAB_ORDER} isActive={isActing} onClose={onClose} revealKey={revealKey}>
      <BrowserPanel {...props} />
    </PinnedPanel>
  )
}
