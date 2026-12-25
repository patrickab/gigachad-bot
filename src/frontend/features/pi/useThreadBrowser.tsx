// A thread's browser in the Pi tab (contract session-browser, "Frontend panel"): the `Agent` pinned tab of the file panel.
// - Closed until the agent calls the `browser` tool or the user clicks its button in the panel's bar, which is there once the thread called it. Closed by
//   the user during a turn it stays closed until a later turn's call or the click; closing leaves the browser to its idle shutdown
// - The stream (`@/lib/client` `openThreadBrowser`) is open only while the tab is shown: the panel reports a size (no hidden app tab)
//   and the file panel shows the tab, not collapsed (`usePanelTabShown`)
// - Frames are drawn straight into the panel's canvas, outside React state, and acked once drawn; only a change of the
//   device size re-renders
// - The transcript is read in its own component (`ThreadBrowserTab`), so a streamed delta re-renders neither `ThreadTab` nor
//   the panel; `PiTab.tsx` passes it into `ThreadView`'s `aside`
"use client"

import { Globe } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  openThreadBrowser, type BrowserConnection, type BrowserFrame, type BrowserInput, type BrowserPage, type BrowserStatus, type LiveThreadState,
  type ThreadBrowserSession,
} from "@/lib/client"
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
import { TopBarPanelButton } from "@/components/ui/PanelToggleButton"
import { usePanelTabShown } from "@/features/editor/FilePanel"
import { useThreadSelector } from "@/features/threads/useThread"
import { BROWSER_TAB_ID, BrowserTab } from "./BrowserPanel"

export interface ThreadBrowser {
  /** The browser tab of the file panel; renders nothing while closed. */
  panel: ReactNode
  /** Opens the tab, and the browser with it, while the tab is closed and the thread called the browser tool. */
  openButton: ReactNode
}
=======
import { PanelLauncher } from "@/features/editor/FilePanel"
import { useThreadSelector } from "@/features/threads/useThread"
import { BROWSER_TAB_ID, BrowserTab } from "./BrowserPanel"
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995

export interface DeviceSize {
  width: number
  height: number
}

/** What the browser panel shows and does. */
export interface BrowserView {
  connection: BrowserConnection
  /** Null while disconnected or before genai-host's first status. */
  status: BrowserStatus | null
  /** The page size of the last frame in CSS pixels, null before the first frame. */
  deviceSize: DeviceSize | null
  /** The pages the agent has open; empty while disconnected. */
  pages: BrowserPage[]
  /** The canvas frames are drawn into. */
  canvasRef: (canvas: HTMLCanvasElement | null) => void
  sendInput: (input: BrowserInput) => void
  setControl: (take: boolean) => void
  /** Ask for the page viewport (CSS pixels) to follow the panel; applied once the stream is open, kept across reconnects. */
  setViewport: (size: DeviceSize) => void
  /** Start the browser when none runs. */
  start: () => void
}

/** In the file panel's bar after the findings (0). */
const BROWSER_LAUNCHER_ORDER = 1

/** The tool's name however a harness prefixes it: `browser`, `mcp__gigachad__browser`, `gigachad.browser`. */
const BROWSER_TOOL_NAME = /(^|__|[.:/])browser$/
const CONNECTING: BrowserConnection = { state: "connecting", closeReason: null }

const selectHasBrowserCall = (state: LiveThreadState) =>
  state.thread.transcript.items.some((item) => item.kind === "toolCall" && BROWSER_TOOL_NAME.test(item.toolName))

/** A browser call of the running turn has no result yet; read from the thread, since the stream is closed while the tab is hidden. */
const selectIsBrowserCallRunning = (state: LiveThreadState) => {
  if (state.summary?.status !== "running") return false
  const lastCall = state.thread.transcript.items.findLast((item) => item.kind === "toolCall")
  return lastCall !== undefined && BROWSER_TOOL_NAME.test(lastCall.toolName) && !lastCall.result
}

/** Draw `frame` into `canvas`, sized to the frame's pixels; the canvas's CSS size fits it to the panel. */
async function drawFrame(canvas: HTMLCanvasElement | null, frame: BrowserFrame): Promise<void> {
  if (!canvas) return
  const image = new Image()
  image.src = `data:image/jpeg;base64,${frame.jpegBase64}`
  await image.decode()
  if (canvas.width !== image.naturalWidth) canvas.width = image.naturalWidth
  if (canvas.height !== image.naturalHeight) canvas.height = image.naturalHeight
  canvas.getContext("2d")?.drawImage(image, 0, 0)
}

/** `threadId`'s browser stream while `isWanted`: connection, control status, frames drawn into `canvasRef`'s canvas. With `isStarted` the first connection starts the browser. */
function useBrowserStream(threadId: string, isWanted: boolean, isStarted: boolean): BrowserView {
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const session = useRef<ThreadBrowserSession | null>(null)
  const [connection, setConnection] = useState<BrowserConnection>(CONNECTING)
  const [status, setStatus] = useState<BrowserStatus | null>(null)
  const [pages, setPages] = useState<BrowserPage[]>([])
  const [deviceSize, setDeviceSize] = useState<DeviceSize | null>(null)
  const viewport = useRef<DeviceSize | null>(null)
  // A start asked for and not yet seen to have worked
  const isStartDue = useRef(isStarted)

  useEffect(() => {
    if (!isWanted) return
    const opened = openThreadBrowser(threadId, {
      onFrame: (frame) => {
        setDeviceSize((previous) => {
          const isSameSize = previous?.width === frame.deviceWidth && previous.height === frame.deviceHeight
          return isSameSize ? previous : { width: frame.deviceWidth, height: frame.deviceHeight }
        })
        return drawFrame(canvas.current, frame)
      },
      onStatus: (next) => {
        if (next?.isRunning) isStartDue.current = false
        setStatus(next)
      },
      onPages: setPages,
      onConnection: setConnection,
    })
    session.current = opened
    if (viewport.current) opened.setViewport(viewport.current)
    if (isStartDue.current) opened.start()
    return () => {
      opened.close()
      session.current = null
      setStatus(null)
      setPages([])
      setConnection(CONNECTING)
    }
  }, [threadId, isWanted])

  const canvasRef = useCallback((element: HTMLCanvasElement | null) => { canvas.current = element }, [])
  const sendInput = useCallback((input: BrowserInput) => session.current?.sendInput(input), [])
  const setControl = useCallback((take: boolean) => session.current?.setControl(take), [])
  const setViewport = useCallback((size: DeviceSize) => {
    viewport.current = size
    session.current?.setViewport(size)
  }, [])
  const start = useCallback(() => {
    isStartDue.current = true
    session.current?.start()
  }, [])
  return { connection, status, deviceSize, pages, canvasRef, sendInput, setControl, setViewport, start }
}

const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

/** Who opened the browser tab, null while it is closed. */
type Opener = "agent" | "user" | null

/** The open browser tab; connected while shown. */
function OpenBrowserTab({ threadId, isActing, opener, onClose }: { threadId: string; isActing: boolean; opener: Opener; onClose: () => void }) {
  const [hasSize, setHasSize] = useState(false)
  const isPanelTabShown = usePanelTabShown(BROWSER_TAB_ID)
  const browser = useBrowserStream(threadId, hasSize && isPanelTabShown, opener === "user")
  return <BrowserTab browser={browser} isActing={isActing} onShownChange={setHasSize} onClose={onClose} revealKey={opener === "user" ? opener : null} />
}

/** The browser tab while open: a running browser call opens it, unless the user closed it during the same turn. */
function ThreadBrowserTab({ threadId, opener, setOpener }: { threadId: string; opener: Opener; setOpener: (opener: Opener) => void }) {
  const isActing = useThreadSelector(threadId, selectIsBrowserCallRunning)
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  const isClosedForTurn = useRef(false)
  useEffect(() => {
    if (!isRunning) isClosedForTurn.current = false
  }, [isRunning])
  useEffect(() => {
    if (isActing && opener === null && !isClosedForTurn.current) setOpener("agent")
  }, [isActing, opener, setOpener])
  const close = useCallback(() => {
    isClosedForTurn.current = isRunning
    setOpener(null)
  }, [isRunning, setOpener])
  if (opener === null) return null
  return <OpenBrowserTab threadId={threadId} isActing={isActing} opener={opener} onClose={close} />
}

/** The browser's button in the file panel's bar, there once the thread called the browser tool. */
function BrowserLauncher({ threadId, onOpen }: { threadId: string; onOpen: () => void }) {
  const hasBrowserCall = useThreadSelector(threadId, selectHasBrowserCall)
  return hasBrowserCall ? <PanelLauncher id={BROWSER_TAB_ID} label="Browser" icon={Globe} order={BROWSER_LAUNCHER_ORDER} onOpen={onOpen} /> : null
}

/** The thread's browser for the file panel: its tab while open and its button. */
export function useThreadBrowser(threadId: string): ReactNode {
  const [opener, setOpener] = useState<Opener>(null)
  return useMemo(() => <>
    <BrowserLauncher threadId={threadId} onOpen={() => setOpener((current) => current ?? "user")} />
    <ThreadBrowserTab threadId={threadId} opener={opener} setOpener={setOpener} />
  </>, [threadId, opener])
}
