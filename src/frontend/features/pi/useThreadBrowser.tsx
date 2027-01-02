// The agent's browser in a thread's file panel: when its tab opens and closes, and its live stream, connected only while the tab shows.
"use client"

import { Globe } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  openThreadBrowser, type BrowserConnection, type BrowserPageCopy, type BrowserFrame, type BrowserInput, type BrowserPage, type BrowserStatus, type LiveThreadState,
  type ThreadBrowserSession, type ThreadItem,
} from "@/lib/client"
import { isBrowserTool } from "@/lib/domain/threads"
import { PanelLauncher, usePanelTabShown, usePanelView } from "@/features/editor/FilePanel"
import { useThreadSelector } from "@/features/threads/useThread"
import { useNowMs } from "@/hooks/useNowMs"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { BROWSER_TAB_ID, BrowserTab } from "./BrowserPanel"

export interface DeviceSize {
  width: number
  height: number
}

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
  /** Read the shown page for a copy of it; null when that fails. */
  readPage: () => Promise<BrowserPageCopy | null>
}

/** How long the browser stays in the panel after the agent last used it; as long as genai-host keeps an unwatched one running. */
const ACTIVE_MS = 10 * 60_000

const CONNECTING: BrowserConnection = { state: "connecting", closeReason: null }

/** A call of the browser tool, by the agent itself or through a script. */
const isBrowserCall = (item: ThreadItem) =>
  item.kind === "toolCall" && [item, ...(item.nestedCalls ?? [])].some(({ toolName }) => isBrowserTool(toolName))

const selectHasBrowserCall = (state: LiveThreadState) =>
  state.thread.transcript.items.some(isBrowserCall)
  || (state.thread.earlier?.toolNames.some(isBrowserTool) ?? false)

/** A browser call of the running turn has no result yet; read from the thread, since the stream is closed while the tab is hidden. */
const selectIsBrowserCallRunning = (state: LiveThreadState) => {
  if (state.summary?.status !== "running") return false
  const lastCall = state.thread.transcript.items.findLast((item) => item.kind === "toolCall")
  return lastCall !== undefined && isBrowserTool(lastCall.toolName) && !lastCall.result
}

/** When the agent last called its browser, null when no loaded call says so. */
const selectLastBrowserCallAt = (state: LiveThreadState) => {
  const lastCall = state.thread.transcript.items.findLast(isBrowserCall)
  return lastCall?.kind === "toolCall" ? lastCall.calledAt ?? null : null
}

/** Whether the agent uses its browser or did so within `ACTIVE_MS`. */
function useIsBrowserActive(threadId: string): boolean {
  const isActing = useThreadSelector(threadId, selectIsBrowserCallRunning)
  const lastCallAt = useThreadSelector(threadId, selectLastBrowserCallAt)
  const nowMs = useNowMs(undefined, lastCallAt !== null)
  return isActing || (lastCallAt !== null && nowMs - Date.parse(lastCallAt) < ACTIVE_MS)
}

async function drawFrame(canvas: HTMLCanvasElement | null, frame: BrowserFrame): Promise<void> {
  if (!canvas) return
  const image = new Image()
  image.src = `data:image/jpeg;base64,${frame.jpegBase64}`
  await image.decode()
  if (canvas.width !== image.naturalWidth) canvas.width = image.naturalWidth
  if (canvas.height !== image.naturalHeight) canvas.height = image.naturalHeight
  canvas.getContext("2d")?.drawImage(image, 0, 0)
}

/** `threadId`'s browser, connected while `isWanted`. With `isStarted` the first connection starts the browser. */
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
  const readPage = useCallback(() => session.current?.readPage() ?? Promise.resolve(null), [])
  return { connection, status, deviceSize, pages, canvasRef, sendInput, setControl, setViewport, start, readPage }
}

const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

/** Who opened the browser tab, null while it is closed. */
type Opener = "agent" | "user" | null

/** What the user can do with the page the agent is on, given its address and how to read its state. */
export type PageButton = (agentPage: string, readPage: BrowserView["readPage"]) => ReactNode

function OpenBrowserTab({ threadId, isActing, opener, setOpener, onClose, pageButton }: {
  threadId: string
  isActing: boolean
  opener: Opener
  setOpener: (opener: Opener) => void
  onClose: () => void
  pageButton?: PageButton
}) {
  const [hasSize, setHasSize] = useState(false)
  const isPanelTabShown = usePanelTabShown(BROWSER_TAB_ID)
  const browser = useBrowserStream(threadId, hasSize && isPanelTabShown, opener === "user")
  const isHeldByYou = browser.status?.isHeldByYou ?? false
  useEffect(() => {
    if (isHeldByYou) setOpener("user")
  }, [isHeldByYou, setOpener])
  return <BrowserTab browser={browser} isActing={isActing} onShownChange={setHasSize} pageButton={pageButton} onClose={onClose} revealKey={opener === "user" ? opener : null} />
}

/**
 * The browser tab while open: a running browser call opens it, unless the user closed it during the same turn. It goes once
 * the browser is inactive, unless the user opened it or took control.
 */
function ThreadBrowserTab({ threadId, opener, setOpener, pageButton }: { threadId: string; opener: Opener; setOpener: (opener: Opener) => void; pageButton?: PageButton }) {
  const isActing = useThreadSelector(threadId, selectIsBrowserCallRunning)
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  const isClosedForTurn = useRef(false)
  useEffect(() => {
    if (!isRunning) isClosedForTurn.current = false
  }, [isRunning])
  useEffect(() => {
    if (isActing && opener === null && !isClosedForTurn.current) setOpener("agent")
  }, [isActing, opener, setOpener])
  const isActive = useIsBrowserActive(threadId)
  useEffect(() => {
    if (!isActive && opener === "agent") setOpener(null)
  }, [isActive, opener, setOpener])
  const close = useCallback(() => {
    isClosedForTurn.current = isRunning
    setOpener(null)
  }, [isRunning, setOpener])
  if (opener === null) return null
  return <OpenBrowserTab threadId={threadId} isActing={isActing} opener={opener} setOpener={setOpener} onClose={close} pageButton={pageButton} />
}

/** The browser's tab while it is active, and its key `b`, there once the thread called the browser tool. */
function BrowserLauncher({ threadId, onOpen }: { threadId: string; onOpen: () => void }) {
  const hasBrowserCall = useThreadSelector(threadId, selectHasBrowserCall)
  const isActive = useIsBrowserActive(threadId)
  const { toggle } = usePanelView(BROWSER_TAB_ID, onOpen)
  usePlainKeys({ b: hasBrowserCall ? toggle : undefined })
  return isActive ? <PanelLauncher id={BROWSER_TAB_ID} label="Browser" icon={Globe} place="browser" onOpen={onOpen} /> : null
}

/** The thread's browser for the file panel: its tab while it is active and, while open, its content. */
export function useThreadBrowser(threadId: string, pageButton?: PageButton): ReactNode {
  const [opener, setOpener] = useState<Opener>(null)
  const openForUser = useCallback(() => setOpener("user"), [])
  return useMemo(() => <>
    <BrowserLauncher threadId={threadId} onOpen={openForUser} />
    <ThreadBrowserTab threadId={threadId} opener={opener} setOpener={setOpener} pageButton={pageButton} />
  </>, [threadId, opener, openForUser, pageButton])
}
