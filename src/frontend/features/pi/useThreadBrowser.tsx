// A thread's browser in the Pi tab (contract session-browser, "Frontend panel"): the `Browser` pinned tab of the file panel,
// present once the thread's transcript holds a call of the `browser` tool.
// - The stream (`@/lib/client` `openThreadBrowser`) is open only while the tab is shown; the panel reports that from its size
// - Frames are drawn straight into the panel's canvas, outside React state, and acked once drawn; only a change of the
//   device size re-renders
// - The transcript is read in its own component (`ThreadBrowserTab`), so a streamed delta re-renders neither `ThreadTab` nor
//   the panel; `PiTab.tsx` passes `panel` into `ThreadView`'s `aside`
"use client"

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  openThreadBrowser, type BrowserConnection, type BrowserFrame, type BrowserInput, type BrowserPage, type BrowserStatus, type LiveThreadState,
  type ThreadBrowserSession,
} from "@/lib/client"
import { useThreadSelector } from "@/features/threads/useThread"
import { BrowserTab } from "./BrowserPanel"

export interface ThreadBrowser {
  /** The browser tab of the file panel; renders nothing until the thread called the browser tool. */
  panel: ReactNode
}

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
}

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

/** `threadId`'s browser stream while `isWanted`: connection, control status, frames drawn into `canvasRef`'s canvas. */
function useBrowserStream(threadId: string, isWanted: boolean): BrowserView {
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const session = useRef<ThreadBrowserSession | null>(null)
  const [connection, setConnection] = useState<BrowserConnection>(CONNECTING)
  const [status, setStatus] = useState<BrowserStatus | null>(null)
  const [pages, setPages] = useState<BrowserPage[]>([])
  const [deviceSize, setDeviceSize] = useState<DeviceSize | null>(null)
  const viewport = useRef<DeviceSize | null>(null)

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
      onStatus: setStatus,
      onPages: setPages,
      onConnection: setConnection,
    })
    session.current = opened
    if (viewport.current) opened.setViewport(viewport.current)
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
  return { connection, status, deviceSize, pages, canvasRef, sendInput, setControl, setViewport }
}

/** The browser tab once the thread called the browser tool; connected while shown. */
function ThreadBrowserTab({ threadId }: { threadId: string }) {
  const hasBrowserCall = useThreadSelector(threadId, selectHasBrowserCall)
  const isActing = useThreadSelector(threadId, selectIsBrowserCallRunning)
  const [isShown, setShown] = useState(false)
  const browser = useBrowserStream(threadId, hasBrowserCall && isShown)
  if (!hasBrowserCall) return null
  return <BrowserTab browser={browser} isActing={isActing} onShownChange={setShown} />
}

export function useThreadBrowser(threadId: string): ThreadBrowser {
  const panel = useMemo(() => <ThreadBrowserTab threadId={threadId} />, [threadId])
  return { panel }
}
