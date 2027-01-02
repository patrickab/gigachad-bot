// The right side panel of an app tab: one owner (an opened file or a chat) and pinned tabs, one of them in front.
// Collapsing it or switching tabs only hides, the content stays mounted. A pinned tab that goes while in front puts back what it covered.
"use client"

import { createContext, useCallback, useEffect, useEffectEvent, useId, useLayoutEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from "react"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { createPortal } from "react-dom"
import dynamic from "next/dynamic"
import { PictureInPicture2, X, type LucideIcon } from "lucide-react"
import { BARLESS_CLASS, centerNeeds, isSidebarBeside, MIN_PANEL_PX, rightPanel } from "@/components/ui/center"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { centerCardClass, COVERS_CENTER_CLASS, OVER_CENTER_CLASS, useCenterCardWidth, useLaidOver } from "@/components/ui/CenterCard"
import { SIDE_CARD_INSET_PX, SidePanel } from "@/components/ui/SidePanel"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { useTabActive } from "@/contexts/TabContext"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useStore } from "@/hooks/useStore"
import { isInside, kindOf } from "@/lib/paths"
import { onFileMove, onFileRemoval } from "@/lib/client"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import type { FileLoadFailure } from "@/hooks/useRootFileDocument"
import type { Opening } from "@/hooks/useOutgoing"
import { saveOpenDocument } from "./openDocuments"

// Loaded with the first file the panel shows: Neovim, the notebook and the file viewers stay out of the start page's bundle.
const LazyRootFileView = dynamic(
  () => import("./RootFileView").then((m) => ({ default: m.RootFileView })),
  { ssr: false },
)

/** Narrowest panel the app opened by itself, where there is no room for both. */
const SLIMMEST_PANEL_PX = 240
export const CHAT_PANEL_WIDTH_PX = 320

/** The places of the tab row, first to last. Launchers come before the other pinned tabs, tabs of one place stand in the order they came. */
const TAB_PLACES = ["sideQuestion", "browser", "preview", "result", "view"] as const
type TabPlace = (typeof TAB_PLACES)[number]

function byPlace(first: { place: TabPlace }, second: { place: TabPlace }): number {
  return TAB_PLACES.indexOf(first.place) - TAB_PLACES.indexOf(second.place)
}

/** Who opens something in the panel. What the user opens comes to the front; what the app opens does too, except over a held tab (a docked canvas). */
export type PanelOpener = "user" | "app"

/** Takes a tab's content out of the panel: `onClick` of the header's button, `onPress` starts a drag of the tab. */
interface TabDetach {
  label: string
  onClick: () => void
  onPress: (event: PointerEvent<HTMLElement>) => void
}

interface PinnedTab {
  id: string
  label: string
  icon: LucideIcon
  place: TabPlace
  /** Something works in the tab: its label carries a dot. */
  isActive: boolean
  /** Without it the tab has no close button. */
  onClose?: () => void
  isHeld: boolean
  /** It takes the main surface's place as soon as it shows. */
  isCentered: boolean
  detach?: TabDetach
}

/** The lasting tab of the pinned panel `id`. */
interface Launcher {
  id: string
  label: string
  icon: LucideIcon
  place: TabPlace
  onOpen: () => void
}

/** A pinned tab's id, or `OWNER_TAB` for what `FilePanel` shows. */
type PanelTab = string
const OWNER_TAB: PanelTab = "owner"

/** An opened file. It keeps its `sessionKey` when renamed, and text files opened after each other share one: they are buffers of one Neovim session. */
interface ShownFile {
  path: string
  sessionKey: number
}

/** How the panel stands: what a tab that comes to the front covers. */
interface PanelStand {
  front: { tab: PanelTab; isHeld: boolean } | null
  collapsed: boolean
}

/** A closed tab that stays in the panel until it is shut, so that the panel does not slide away emptied. */
interface LeavingTab {
  id: string
  unmount: () => void
}

interface FilePanelContextValue {
  slot: HTMLElement | null
  setSlot: (slot: HTMLElement | null) => void
  pinnedSlot: HTMLElement | null
  setPinnedSlot: (slot: HTMLElement | null) => void
  ownerId: string | null
  /** Open width the owner asked for, null for the share the user dragged last. */
  ownerWidth: number | null
  /** Make `id` the owner and expand the panel; the previous owner is closed. */
  claim: (id: string, close: () => void, width: number | null, openedBy: PanelOpener) => void
  release: (id: string) => void
  pinnedTabs: PinnedTab[]
  /** Add or replace a pinned tab, the returned function removes it. */
  pin: (tab: PinnedTab) => () => void
  launchers: Launcher[]
  /** Add or replace a launcher, the returned function removes it. */
  addLauncher: (launcher: Launcher) => () => void
  shownTab: PanelTab
  showTab: (tab: PanelTab) => void
  /** Bring pinned tab `id` to the front and expand the panel; one that is not there yet shows once it is. */
  revealTab: (id: string, openedBy: PanelOpener, isHeld?: boolean) => void
  /** Bring the owner to the front for the user and expand the panel; one that is not there yet shows once it is. */
  revealOwner: () => void
  /** Run `show`, which takes the opened file's place, once that file's unsaved text is stored. A file that could not be stored comes to the front instead. Answers whether `show` ran: not for such a file, nor when something else was opened meanwhile. */
  replaceFile: (show: () => void) => Opening
  /** Put back what `id` covered, once it is gone; behind another tab only forget it. */
  leaveTab: (id: string) => void
  /** Put back what `id` covers and keep it as a tab; alone in the panel it is collapsed. */
  hideTab: (id: string) => void
  /** Close `id` for good: at once, or once the panel is shut when a centered tab shuts it. */
  closeTab: (id: string, unmount: () => void) => void
  /** The panel is shut: what was closed with it can go. */
  onShut: () => void
  /** Id of the shown tab's content, the tabs point at it. */
  panelId: string
  openFile: (path: string, line?: number) => void
  onOpenInWorkbench?: (path: string) => void
  collapsed: boolean
  /** Something is in the panel, or the user opened it empty to launch something. */
  shown: boolean
  /** Whether the panel now standing open was the user's doing: only then may it take the main surface's place for lack of room. */
  isUserOpened: boolean
  /** Put the panel away with all it holds. */
  collapse: () => void
  /** The panel is there to open: it holds or can launch something. */
  isAvailable: boolean
  toggleExpanded: () => void
}

const FilePanelContext = createContext<FilePanelContextValue | null>(null)

function useFilePanelContext(): FilePanelContextValue {
  return useRequiredContext(FilePanelContext, "File panel used outside FilePanelProvider")
}

/** Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). */
export function useOpenFile(): (path: string, line?: number) => void {
  return useFilePanelContext().openFile
}

/** Open an absolute Markdown or LaTeX path in a workbench tab, undefined where the app offers none. */
export function useOpenInWorkbench(): ((path: string) => void) | undefined {
  return useFilePanelContext().onOpenInWorkbench
}

/** Show a pinned tab by its id, expanding the panel; one not pinned yet shows once it is. */
export function useRevealPanelTab(): (id: string, openedBy: PanelOpener) => void {
  return useFilePanelContext().revealTab
}

/** What the tab itself opens in its panel: whether that is in front there and not collapsed, and `open`, which brings it there by `show` without losing text of a file in its place, and answers whether it came. */
export function useOwnerPanel(): { isShown: boolean; open: (show: () => void) => Opening } {
  const { shownTab, collapsed, revealOwner, replaceFile } = useFilePanelContext()
  const open = useCallback((show: () => void) => replaceFile(() => {
    revealOwner()
    show()
  }), [revealOwner, replaceFile])
  return { isShown: shownTab === OWNER_TAB && !collapsed, open }
}

/** Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the front. One open from the start was opened by the app. */
export function useBarePanel(isOpenFromStart: boolean): [isOpen: boolean, setOpenByUser: (isOpen: boolean) => Opening] {
  const { open } = useOwnerPanel()
  const [isOpen, setOpen] = useState(isOpenFromStart)
  const setOpenByUser = useCallback((isOpening: boolean) => {
    if (isOpening) return open(() => setOpen(true))
    setOpen(false)
    return true
  }, [open])
  return [isOpen, setOpenByUser]
}

export interface PanelView {
  /** It is in front and the panel is not collapsed. */
  isShown: boolean
  /** Open it for the user. */
  open: () => void
  /** Leave it, the panel then stands as before it came to the front. */
  close: () => void
  /** Close it while it is shown, else open it: covered by another tab it comes to the front. */
  toggle: () => void
}

/** Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on. */
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView {
  const { revealTab, hideTab, closeTab } = useFilePanelContext()
  const isShown = usePanelTabShown(id)
  return useMemo(() => {
    const open = () => {
      show()
      revealTab(id, "user")
    }
    const close = () => unmount ? closeTab(id, unmount) : hideTab(id)
    return { isShown, open, close, toggle: isShown ? close : open }
  }, [id, isShown, show, unmount, revealTab, hideTab, closeTab])
}

/** Whether pinned tab `id` is in front and the panel is not collapsed. It knows nothing of a hidden app tab or page. */
export function usePanelTabShown(id: string): boolean {
  const { shownTab, collapsed } = useFilePanelContext()
  return shownTab === id && !collapsed
}

/** The tab that shows: `front` while it is pinned, else what the owner shows, else the first pinned one. */
function shownTabOf(front: PanelStand["front"], pinnedTabs: readonly PinnedTab[], ownerId: string | null): PanelTab {
  if (front !== null && pinnedTabs.some((tab) => tab.id === front.tab)) return front.tab
  return ownerId !== null ? OWNER_TAB : pinnedTabs[0]?.id ?? OWNER_TAB
}

/** Every other kind of file on disk has a viewer of its own. */
function isTextPath(path: string): boolean {
  return kindOf(path) === "text"
}

/** Holds the file panel of one app tab and the file opened in it, which it follows through renames and closes when deleted. `onOpenInWorkbench` opens a file in the workbench of a tab of its own. */
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode }) {
  const isNeovimEnabled = useNeovimSetting().enabled
  const [slot, setSlot] = useState<HTMLElement | null>(null)
  const [pinnedSlot, setPinnedSlot] = useState<HTMLElement | null>(null)
  const [ownerId, setOwnerId] = useState<string | null>(null)
  const [ownerWidth, setOwnerWidth] = useState<number | null>(null)
  const [pinnedTabs, setPinnedTabs] = useState<PinnedTab[]>([])
  // The pinned tab picked last, null while the owner is in front
  const [front, setFront] = useState<PanelStand["front"]>(null)
  const [file, setFile] = useState<ShownFile | null>(null)
  // A new object per open: opening the shown file at a line moves its cursor again
  const [fileLine, setFileLine] = useState<{ line: number } | null>(null)
  const [collapsed, setCollapsed] = useState(false)
  const [leaving, setLeaving] = useState<LeavingTab | null>(null)
  const [launchers, setLaunchers] = useState<Launcher[]>([])
  // The user opened the panel by its toggle: it then stays while it holds nothing
  const [isOpenedByUser, setOpenedByUser] = useState(false)
  const [isUserOpened, setUserOpened] = useState(false)
  const ownerRef = useRef<{ id: string; close: () => void } | null>(null)
  const panelId = useId()
  // What is on display, for the callbacks below. Those that run several times before a render write what they changed into it
  const staysOpenEmpty = isOpenedByUser && launchers.length > 0
  const isEmpty = ownerId === null && pinnedTabs.length === 0 && !staysOpenEmpty
  const standRef = useRef({ front, collapsed, pinnedTabs, ownerId, isEmpty, staysOpenEmpty, leaving })
  useLayoutEffect(() => { standRef.current = { front, collapsed, pinnedTabs, ownerId, isEmpty, staysOpenEmpty, leaving } })
  /** Per pinned tab what it covered when it came to the front. */
  const coveredRef = useRef(new Map<string, PanelStand>())

  /** Take out what `id` covered. The tabs that cover `id` take it over, so none of them leads back to `id` or in a circle. */
  const uncover = useCallback((id: string): PanelStand | null => {
    const covered = coveredRef.current.get(id) ?? null
    coveredRef.current.delete(id)
    for (const [coverId, stand] of coveredRef.current) {
      if (stand.front?.tab !== id) continue
      coveredRef.current.set(coverId, { front: covered?.front ?? null, collapsed: stand.collapsed || covered?.collapsed === true })
    }
    return covered
  }, [])
  /** Remember what `id` covers as it comes to the front; one already in front keeps what it covered. */
  const cover = useCallback((id: string) => {
    const { front, collapsed, pinnedTabs, ownerId, isEmpty } = standRef.current
    const shownTab = shownTabOf(front, pinnedTabs, ownerId)
    if (front?.tab === id || shownTab === id) {
      if (collapsed) coveredRef.current.set(id, { front: coveredRef.current.get(id)?.front ?? null, collapsed })
      return
    }
    uncover(id)
    // The tab on display, also when none was picked: which one shows by itself changes with the tabs in the row
    const picked = front?.tab === shownTab ? front : { tab: shownTab, isHeld: false }
    // An empty panel is shut without being collapsed
    coveredRef.current.set(id, { front: shownTab === OWNER_TAB ? null : picked, collapsed: collapsed || isEmpty })
  }, [uncover])

  const claim = useCallback((id: string, close: () => void, width: number | null, openedBy: PanelOpener) => {
    const previous = ownerRef.current
    ownerRef.current = { id, close }
    setOwnerId(id)
    setOwnerWidth(width)
    setCollapsed(false)
    setUserOpened(openedBy === "user")
    setFront((current) => openedBy === "app" && current?.isHeld ? current : null)
    if (previous && previous.id !== id) previous.close()
  }, [])
  const release = useCallback((id: string) => {
    if (ownerRef.current?.id !== id) return
    ownerRef.current = null
    setOwnerId(null)
  }, [])
  const closeFile = useCallback(() => {
    cancelInteraction("open_file")
    setFile(null)
  }, [])
  const showBuffer = useCallback((path: string) => setFile((shown) => shown && { ...shown, path }), [])
  useEffect(() => onFileMove(({ from, to }) => setFile((shown) => shown?.path === from ? { ...shown, path: to } : shown)), [])
  const showTab = useCallback((tab: PanelTab) => {
    if (tab !== OWNER_TAB) cover(tab)
    setFront(tab === OWNER_TAB ? null : { tab, isHeld: pinnedTabs.some(({ id, isHeld }) => id === tab && isHeld) })
  }, [pinnedTabs, cover])
  const revealTab = useCallback((id: string, openedBy: PanelOpener, isHeld = false) => {
    const takesFrontFromHeld = openedBy === "user" || isHeld
    if (takesFrontFromHeld || !standRef.current.front?.isHeld) {
      cover(id)
      standRef.current = { ...standRef.current, front: { tab: id, isHeld }, collapsed: false }
    }
    setFront((current) => current?.isHeld && !takesFrontFromHeld ? current : { tab: id, isHeld })
    setCollapsed(false)
    setUserOpened(openedBy === "user")
  }, [cover])
  const revealOwner = useCallback(() => {
    standRef.current = { ...standRef.current, front: null, collapsed: false }
    setFront(null)
    setCollapsed(false)
  }, [])
  const leaveTab = useCallback((id: string) => {
    const { front, collapsed, pinnedTabs, ownerId, leaving } = standRef.current
    // Gone before it ever showed, as in React's strict mode, it is about to come back
    if (pinnedTabs.some((tab) => tab.id === id)) {
      const covered = uncover(id)
      const left = { ...standRef.current, pinnedTabs: pinnedTabs.filter((tab) => tab.id !== id) }
      // A panel opened again while the tab was leaving shows what it was opened for
      const isInFront = leaving?.id === id ? collapsed : !collapsed && shownTabOf(front, pinnedTabs, ownerId) === id
      if (covered && isInFront) {
        left.front = covered.front
        // Left empty it is shut anyway, and what appears next still opens it
        left.collapsed = covered.collapsed && (ownerId !== null || left.pinnedTabs.length > 0)
        setFront(left.front)
        setCollapsed(left.collapsed)
      }
      standRef.current = left
    }
    setLeaving((current) => current?.id === id ? null : current)
    setFront((current) => current?.isHeld && current.tab === id ? null : current)
  }, [uncover])
  const hideTab = useCallback((id: string) => {
    const { pinnedTabs, ownerId } = standRef.current
    const covered = uncover(id)
    const next = shownTabOf(covered?.front ?? null, pinnedTabs.filter((tab) => tab.id !== id), ownerId)
    if (next === OWNER_TAB) setFront(null)
    else setFront(covered?.front?.tab === next ? covered.front : { tab: next, isHeld: false })
    // Without anything to go back to the panel shuts: another tab may be one the user hid before
    const isAlone = next === OWNER_TAB && ownerId === null
    setCollapsed(isAlone || (covered?.collapsed ?? ownerId === null))
  }, [uncover])
  const closeTab = useCallback((id: string, unmount: () => void) => {
    const { front, collapsed, pinnedTabs, ownerId, staysOpenEmpty } = standRef.current
    const isCenteredShown = !collapsed && shownTabOf(front, pinnedTabs, ownerId) === id && pinnedTabs.some((tab) => tab.id === id && tab.isCentered)
    const isAlone = ownerId === null && pinnedTabs.every((tab) => tab.id === id)
    const isPanelShutting = isAlone ? !staysOpenEmpty : coveredRef.current.get(id)?.collapsed === true
    if (!isCenteredShown || !isPanelShutting) return unmount()
    setLeaving({ id, unmount })
    // Named as the front, also when it only showed by itself: any other front then means that something else opened the panel
    setFront({ tab: id, isHeld: false })
    setCollapsed(true)
  }, [])
  const onShut = useCallback(() => standRef.current.leaving?.unmount(), [])
  const pin = useCallback((tab: PinnedTab) => {
    const others = (tabs: PinnedTab[]) => tabs.filter((pinned) => pinned.id !== tab.id)
    setPinnedTabs((tabs) => [...others(tabs), tab].sort(byPlace))
    return () => setPinnedTabs(others)
  }, [])
  const addLauncher = useCallback((launcher: Launcher) => {
    const others = (list: Launcher[]) => list.filter(({ id }) => id !== launcher.id)
    setLaunchers((list) => [...others(list), launcher].sort(byPlace))
    return () => setLaunchers(others)
  }, [])
  // A ref, so that `openFile` keeps its identity across the files it opens
  const fileRef = useRef<ShownFile | null>(null)
  useLayoutEffect(() => { fileRef.current = file }, [file])
  const lastSessionKey = useRef(0)
  const lastOpening = useRef(0)
  const showFile = useCallback((path: string, sessionKey: number, line?: number) => {
    // The file the panel already holds is not drawn again, so nothing would end its interaction
    if (path !== fileRef.current?.path) startInteraction("open_file", { key: path })
    setFile({ path, sessionKey })
    setFileLine(line !== undefined && Number.isInteger(line) && line > 0 ? { line } : null)
    setCollapsed(false)
    setUserOpened(true)
    // Reopening the shown file claims nothing, so show it here too
    setFront(null)
  }, [])
  const replaceFile = useCallback((show: () => void): Opening => {
    const opening = ++lastOpening.current
    const shown = fileRef.current
    if (shown === null) {
      show()
      return true
    }
    return saveOpenDocument(shown.path).then((isSaved) => {
      if (opening !== lastOpening.current) return false
      if (isSaved) show()
      else revealOwner()
      return isSaved
    })
  }, [revealOwner])
  useEffect(() => onFileRemoval((removed) => {
    const shown = fileRef.current
    if (shown === null || !isInside(shown.path, removed)) return
    // An editor that saves only when asked does so first, and stays open when the deleted file has unsaved edits
    const savesWhenAsked = kindOf(shown.path) === "plot" || (isNeovimEnabled && isTextPath(shown.path))
    if (savesWhenAsked) void replaceFile(closeFile)
    else closeFile()
  }), [isNeovimEnabled, closeFile, replaceFile])
  const openFile = useCallback((path: string, line?: number) => {
    const shown = fileRef.current
    const joinsSession = shown !== null && isNeovimEnabled && isTextPath(shown.path) && isTextPath(path)
    if (shown !== null && (shown.path === path || joinsSession)) {
      // Overtakes a file still waiting for its turn
      lastOpening.current++
      return showFile(path, shown.sessionKey, line)
    }
    void replaceFile(() => showFile(path, ++lastSessionKey.current, line))
  }, [isNeovimEnabled, showFile, replaceFile])

  const shownTab = shownTabOf(front, pinnedTabs, ownerId)
  const hasContent = ownerId !== null || pinnedTabs.length > 0
  const hasLastingContent = ownerId !== null || pinnedTabs.some(({ id }) => id !== leaving?.id)
  const isAvailable = hasLastingContent || launchers.length > 0
  const shown = hasContent || (isOpenedByUser && isAvailable)
  const isExpanded = shown && !collapsed
  // Opened again on its way out, the tab stays
  if (leaving && isExpanded && front?.tab === leaving.id) setLeaving(null)
  // Something else opened the panel, which will not shut now. It may still be loading, so the tab can be the only one there
  const overtaken = leaving && isExpanded && front?.tab !== leaving.id ? leaving : null
  useEffect(() => overtaken?.unmount(), [overtaken])
  const toggleExpanded = useCallback(() => {
    // A file still loading in the panel would otherwise record the time it is shut
    if (isExpanded && fileRef.current !== null) cancelInteraction("open_file")
    // Shut while empty it is not collapsed: what appears next, e.g. the agent's browser, still opens it
    setCollapsed(isExpanded && hasContent)
    // Put away by the user it holds nothing back, and a tab still to come covers what is there then
    if (isExpanded) setFront((current) => current && pinnedTabs.some(({ id }) => id === current.tab) ? { ...current, isHeld: false } : null)
    setOpenedByUser(!isExpanded)
    setUserOpened(!isExpanded)
  }, [isExpanded, hasContent, pinnedTabs])
  const collapse = useCallback(() => {
    // The tabs that go together with what the user closes put nothing back
    standRef.current = { ...standRef.current, collapsed: true }
    setCollapsed(true)
    setOpenedByUser(false)
  }, [])
  const value = useMemo(
    () => ({ slot, setSlot, pinnedSlot, setPinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, revealOwner, replaceFile, panelId, openFile, onOpenInWorkbench, collapsed, shown, isAvailable, isUserOpened, collapse, toggleExpanded, launchers, addLauncher, leaveTab, hideTab, closeTab, onShut }),
    [slot, pinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, revealOwner, replaceFile, panelId, openFile, onOpenInWorkbench, collapsed, shown, isAvailable, isUserOpened, collapse, toggleExpanded, launchers, addLauncher, leaveTab, hideTab, closeTab, onShut],
  )
  return (
    <FilePanelContext.Provider value={value}>
      {children}
      {file && <LazyRootFileView key={file.sessionKey} path={file.path} at={fileLine} onPathChange={showBuffer} onClose={closeFile} />}
    </FilePanelContext.Provider>
  )
}

/** Widest panel that leaves the main surface its room. One the app opened never covers the chat, it gets slim instead. */
function widestBesideCenter(shared: number, centerWidth: number): number {
  return Math.max(SLIMMEST_PANEL_PX, shared - centerWidth)
}

/** The panel itself. It must directly follow the tab's main surface, whose width it shares. */
export function FilePanelSlot() {
  const { setSlot, setPinnedSlot, ownerId, ownerWidth, pinnedTabs, shownTab, collapsed, shown, isUserOpened, collapse, onShut } = useFilePanelContext()
  const panel = useRef<HTMLElement>(null)
  const isTabActive = useTabActive()
  const [sharedWidth, setSharedWidth] = useState(0)
  const [openWidth, setOpenWidth] = useState(0)
  const [, setOpenShare] = useDeviceSetting(DEVICE_SETTINGS.filePanelShare)
  const expanded = shown && !collapsed
  const isPinnedShown = shownTab !== OWNER_TAB
  // Dragged over the main surface by the user
  const [isDraggedOver, setDraggedOver] = useState(false)
  if (!expanded && isDraggedOver) setDraggedOver(false)
  const isCenteredShown = expanded && pinnedTabs.some(({ id, isCentered }) => id === shownTab && isCentered)
  // Pulled off the main surface by the user, until the tab shows anew
  const [isPulledOff, setPulledOff] = useState(false)
  if (!isCenteredShown && isPulledOff) setPulledOff(false)
  // A centered tab leaves `isDraggedOver` to the tab it covers
  const askToCover = useCallback((isAsked: boolean) => {
    if (isCenteredShown) setPulledOff(!isAsked)
    if (!isCenteredShown || !isAsked) setDraggedOver(isAsked)
  }, [isCenteredShown])
  const centerWidth = useStore(centerNeeds)
  const isRoomShort = isUserOpened && sharedWidth > 0 && sharedWidth - (ownerWidth ?? MIN_PANEL_PX) < centerWidth
  const isCenteredCovering = isCenteredShown && !isPulledOff
  const isCovering = expanded && (isDraggedOver || isRoomShort || isCenteredCovering)
  const hasSidebarBeside = useStore(isSidebarBeside)
  const isBarless = isCenteredCovering && hasSidebarBeside
  // Closing, the panel keeps the look it had
  const [wasBarless, setWasBarless] = useState(false)
  if (expanded && wasBarless !== isBarless) setWasBarless(isBarless)
  const hasBarsHidden = expanded ? isBarless : wasBarless
  const { isLaidOver, onShut: onSlidOff } = useLaidOver(isCenteredCovering, expanded)
  const { width: centerCardWidth, onArrived } = useCenterCardWidth(panel, isCenteredCovering)
  const isJoined = isCovering && !isCenteredCovering && hasSidebarBeside
  // Unless joined it keeps the same distance to both sides
  const uncenteredWidth = isJoined ? sharedWidth : sharedWidth - SIDE_CARD_INSET_PX.side
  const coveringWidth = isCenteredCovering ? centerCardWidth : uncenteredWidth

  useLayoutEffect(() => {
    if (!isTabActive) return
    rightPanel.set({
      isCovering,
      isCentered: isCenteredCovering,
      // The left sidebar still holds the diff's files for some frames of the slide
      isBarless: isLaidOver && hasBarsHidden,
      collapse,
      setCovering: (isAsked) => {
        askToCover(isAsked)
        if (!isAsked && isRoomShort) collapse()
      },
    })
    return () => rightPanel.set(null)
  }, [isTabActive, isCovering, isPinnedShown, isCenteredCovering, isLaidOver, hasBarsHidden, isRoomShort, collapse, askToCover])

  useLayoutEffect(() => {
    const row = panel.current?.parentElement
    if (!shown || !row) return
    // Not the main surface and the panel by themselves: easing, the panel lies over the surface, and what follows from their sum would move both again
    const measureShared = () => Math.max(0, row.getBoundingClientRect().width - SIDE_CARD_INSET_PX.side)
    const openWidthOf = (shared: number) => ownerWidth ?? Math.round(shared * readDeviceSetting(DEVICE_SETTINGS.filePanelShare))
    const opened = measureShared()
    // A tab hidden while its panel first shows measures 0: the open width is then taken once the tab is laid out
    if (opened > 0) {
      setSharedWidth(opened)
      setOpenWidth(openWidthOf(opened))
    }
    // A window or left sidebar resize changes the shared width. A hidden tab measures 0, its width stays
    const observer = new ResizeObserver(() => {
      const shared = measureShared()
      if (shared === 0) return
      setSharedWidth(shared)
      setOpenWidth((width) => width === 0 ? openWidthOf(shared) : width)
    })
    observer.observe(row)
    return () => observer.disconnect()
  }, [shown, ownerWidth])

  const widest = widestBesideCenter(sharedWidth, centerWidth)
  const dragTo = (width: number) => {
    const isRoomLeft = width <= widest
    askToCover(!isRoomLeft)
    if (!isRoomLeft) return
    // Pulled off a main surface it has no room beside
    if (isRoomShort) return collapse()
    // Pulled off, a centered tab takes the width the user last chose
    if (isCenteredCovering) return
    setOpenWidth(width)
    if (sharedWidth > 0 && ownerWidth === null) setOpenShare(width / sharedWidth)
  }

  return (
    <SidePanel ref={panel} side="right" open={expanded} width={isCovering ? coveringWidth : Math.min(openWidth, widest)} onWidthChange={dragTo} maxWidth={widest} isJoined={isJoined} isOverCenter={isLaidOver} onArrived={onArrived} onShut={() => {
      onSlidOff()
      onShut()
    }} label="File panel"
      className={cn(isCovering && [OVER_CENTER_CLASS, COVERS_CENTER_CLASS], centerCardClass({ isOver: isCenteredCovering, isLaidOver, isOpen: expanded }))}>
      {ownerId === null && <div className={cn("shrink-0", hasBarsHidden && BARLESS_CLASS)}><PanelHeader owner={null} /></div>}
      {ownerId === null && pinnedTabs.length === 0 && <p className="flex flex-1 items-center justify-center text-xs text-ink-faint">Nothing open</p>}
      <div ref={setSlot} className={cn("flex min-h-0 flex-col", !isPinnedShown && ownerId !== null && "flex-1", hasBarsHidden && BARLESS_CLASS)} />
      <div ref={setPinnedSlot} className={cn("min-h-0 flex-1 flex-col", isPinnedShown ? "flex" : "hidden")} />
    </SidePanel>
  )
}

/** Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle. */
export function FilePanelToggle() {
  const { isAvailable, shown, collapsed, toggleExpanded } = useFilePanelContext()
  if (!isAvailable || (shown && !collapsed)) return null
  return <PanelToggleButton open={false} onClick={toggleExpanded} openLabel="Open file panel" closeLabel="Close file panel" />
}

interface HeaderOwner {
  label: string
  onClose: () => void
  actions?: ReactNode
}

function PinnedTabLabel({ label, icon: Icon, isActive, isShown }: { label: string; icon: LucideIcon; isActive: boolean; isShown: boolean }) {
  return <><Icon className="h-3.5 w-3.5 shrink-0" /><span className={cn("truncate", !isShown && "@max-lg:sr-only")}>{label}</span>{isActive && <StatusDot tone="active" />}</>
}

/** The panel's header: collapse toggle, then the tabs, or the owner's name when it is all there is, then the owner's actions and close. */
function PanelHeader({ owner }: { owner: HeaderOwner | null }) {
  const { pinnedTabs, launchers, shownTab, showTab, panelId, toggleExpanded } = useFilePanelContext()
  const launcherOf = (id: string) => launchers.find((launcher) => launcher.id === id)
  const detach = pinnedTabs.find(({ id }) => id === shownTab)?.detach
  const tabOption = ({ id, label, icon, isActive = false, onClose, detach }: Pick<PinnedTab, "id" | "label" | "icon" | "onClose" | "detach"> & { isActive?: boolean }) => ({
    value: id,
    label: <PinnedTabLabel label={label} icon={icon} isActive={isActive} isShown={id === shownTab} />,
    close: onClose && { label: `Close ${label}`, onClick: onClose },
    onPointerDown: detach?.onPress,
  })
  const options = [
    ...launchers.map((launcher) => {
      const pinned = pinnedTabs.find(({ id }) => id === launcher.id)
      return tabOption({ ...launcher, isActive: pinned?.isActive, onClose: pinned?.onClose })
    }),
    ...pinnedTabs.filter(({ id }) => !launcherOf(id)).map(tabOption),
  ]
  const ownerTab = owner && { value: OWNER_TAB, label: <span className="truncate">{owner.label}</span>, close: { label: "Close panel", onClick: owner.onClose } }
  const hasTabs = options.length > 0
  const pick = (id: PanelTab) => {
    showTab(id)
    launcherOf(id)?.onOpen()
  }
  return (
    // Insets mirror the left sidebar's header
    <div className="@container flex h-10 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">
      <PanelToggleButton open onClick={toggleExpanded} openLabel="Open file panel" closeLabel="Close file panel" />
      {hasTabs ? (
        <PillTabs
          options={ownerTab ? [...options, ownerTab] : options}
          value={shownTab}
          onChange={pick}
          tabs={{ label: "Panel tabs", idPrefix: panelId, panelId }}
          className="min-w-0 flex-1"
          pillClassName="flex min-w-0 items-center gap-1.5 px-2"
        />
      ) : <span className="min-w-0 flex-1 truncate">{owner?.label}</span>}
      {detach && <IconButton icon={PictureInPicture2} label={detach.label} onClick={detach.onClick} className="h-6 w-6" />}
      {owner?.actions}
      {owner && !hasTabs && <IconButton icon={X} label="Close panel" onClick={owner.onClose} className="h-auto w-auto p-1 hover:bg-surface-elevated" />}
    </div>
  )
}

/** The content of panel tab `tab`: laid out while it shows, hidden but mounted otherwise. */
function TabBody({ tab, children }: { tab: PanelTab; children: ReactNode }) {
  const { shownTab, panelId } = useFilePanelContext()
  const isShown = shownTab === tab
  return <div id={isShown ? panelId : undefined} className={cn("min-h-0 flex-1 flex-col", isShown ? "flex" : "hidden")}>{children}</div>
}

/**
 * Show `children` as the owner of the tab's file panel, closing the previous owner. `width` px replaces the width the user dragged last.
 *
 * `bare` is for owners with their own reopen control, which hold their state in `useBarePanel`: the header has no label, and its toggle closes them.
 */
export function FilePanel({ label, onClose, actions, width, bare = false, children }: {
  label: string
  onClose: () => void
  actions?: ReactNode
  width?: number
  bare?: boolean
  children: ReactNode
}) {
  const { slot, ownerId, claim, release, pinnedTabs, shownTab } = useFilePanelContext()
  const id = useId()
  const closeOwned = useEffectEvent(onClose)
  useEffect(() => {
    // A bare panel the user opens has the front already, from `useBarePanel`
    claim(id, () => closeOwned(), width ?? null, bare ? "app" : "user")
    return () => release(id)
  }, [id, claim, release, width, bare])

  if (ownerId !== id || !slot) return null
  return createPortal(
    <section aria-label={label} className="flex min-h-0 flex-1 flex-col">
      {bare && pinnedTabs.length === 0 ? (
        <div className="flex h-10 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">
          <PanelToggleButton open onClick={onClose} openLabel="Open file panel" closeLabel={`Close ${label.toLowerCase()}`} />
          {actions}
        </div>
      ) : <PanelHeader owner={{ label, onClose, actions: bare ? undefined : actions }} />}
      {/* A chat's controls need the width the tabs take */}
      {bare && pinnedTabs.length > 0 && shownTab === OWNER_TAB && <div className="flex h-9 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">{actions}</div>}
      <TabBody tab="owner">{children}</TabBody>
    </section>,
    slot,
  )
}

/**
 * Keep `children` in the tab's file panel as pinned tab `id`; with `onClose` the tab has a close button.
 *
 * - A new non-null `revealKey` reveals it as opened by the app, see `PanelOpener`. For the user: `usePanelView` or `useRevealPanelTab`
 * - `isHeld`: the app opens nothing over it once it was revealed, picked or pressed
 * - `isCentered`: it takes the main surface's place while it shows, until the user pulls it off
 */
export function PinnedPanel({ id, label, icon, place, isActive = false, onClose, isHeld = false, isCentered = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  place: TabPlace
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  isCentered?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
}) {
  const { pinnedSlot, pin, revealTab, leaveTab, showTab, shownTab } = useFilePanelContext()
  const handlers = useRef({ onClose, detach })
  useLayoutEffect(() => { handlers.current = { onClose, detach } })
  const isClosable = onClose !== undefined
  const detachLabel = detach?.label
  useEffect(
    () => pin({
      id, label, icon, place, isActive, isHeld, isCentered,
      onClose: isClosable ? () => handlers.current.onClose?.() : undefined,
      detach: detachLabel === undefined ? undefined : { label: detachLabel, onClick: () => handlers.current.detach?.onClick(), onPress: (event) => handlers.current.detach?.onPress(event) },
    }),
    [id, label, icon, place, isActive, isHeld, isCentered, isClosable, detachLabel, pin],
  )
  useEffect(() => {
    if (revealKey !== null) revealTab(id, "app", isHeld)
  }, [id, revealKey, isHeld, revealTab])
  useEffect(() => () => leaveTab(id), [id, leaveTab])

  const isShown = shownTab === id
  if (!pinnedSlot) return null
  return createPortal(
    <section aria-label={label} onPointerDownCapture={isHeld ? () => showTab(id) : undefined} className={cn("min-h-0 flex-1 flex-col", isShown ? "flex" : "hidden")}>
      <TabBody tab={id}>{children}</TabBody>
    </section>,
    pinnedSlot,
  )
}

/** Keep the tab of pinned panel `id` in the row while mounted, whether or not that panel is there. `onOpen` runs on every click, also while it is. */
export function PanelLauncher({ id, label, icon, place, onOpen }: Launcher) {
  const { addLauncher } = useFilePanelContext()
  const open = useRef(onOpen)
  useLayoutEffect(() => { open.current = onOpen })
  useEffect(() => addLauncher({ id, label, icon, place, onOpen: () => open.current() }), [id, label, icon, place, addLauncher])
  return null
}

export const LOAD_MESSAGES: Record<FileLoadFailure, string> = {
  forbidden: "This file is outside the folders gigachad-bot can read.",
  missing: "This file does not exist.",
  binary: "This is not a text file.",
  failed: "Could not load this file.",
}
