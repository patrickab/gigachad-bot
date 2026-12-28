// The right side panel of an app tab, shared by everything that shows beside the main surface: an opened file, a chat, pinned tabs.
// - `FilePanelProvider` holds the state, `FilePanelSlot` is the panel, `FilePanel` and `PinnedPanel` render into it through
//   portals; all of them and the hooks throw without the provider
// - One `FilePanel` owns the panel at a time: a new one closes the previous one through its `onClose`
// - A `PanelLauncher` keeps the tab of one pinned panel in the row whether or not that panel is open. With one the side panel opens
//   empty too; the launcher names the tab
// - A pinned tab with `isHeld` (a docked canvas) keeps the front against what opens by itself; a click that opens something calls
//   `useFreePanelFront` first
// - A pinned tab brought to the front remembers what it covered (tab in front, collapsed). Once it goes while in front, however it was
//   closed, that is put back; behind another tab it goes without a trace. `usePanelView` opens, hides and toggles a tab on the same terms
// - Collapsing or switching tabs only hides: the content stays mounted (Neovim keeps running) and goes on loading unless it asks
//   `usePanelTabShown`, which knows nothing of a hidden app tab or page
// - The slot must directly follow the tab's main surface: the panel measures its previous sibling for the width the two share
// Works with ./RootFileView (the opened file) and `components/ui/SidePanel`.
"use client"

import { createContext, useCallback, useEffect, useEffectEvent, useId, useLayoutEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from "react"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { createPortal } from "react-dom"
import dynamic from "next/dynamic"
import { PictureInPicture2, X, type LucideIcon } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanel } from "@/components/ui/SidePanel"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { kindOf } from "@/lib/paths"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import type { FileLoadFailure } from "@/hooks/useRootFileDocument"

// Loaded with the first file the panel shows: Neovim, the notebook and the file viewers stay out of the start page's bundle.
const LazyRootFileView = dynamic(
  () => import("./RootFileView").then((m) => ({ default: m.RootFileView })),
  { ssr: false },
)

/** Widest drag, as a share of that width, so the main surface stays usable. */
const MAX_SHARE = 0.8
export const CHAT_PANEL_WIDTH_PX = 320

/** Takes a tab's content out of the panel: `onClick` of the header's button, `onPress` starts a drag of the tab. */
interface TabDetach {
  label: string
  onClick: () => void
  onPress: (event: PointerEvent<HTMLElement>) => void
}

/** A tab the panel keeps before whatever `FilePanel` shows (a Pi session's brainstorm or `/btw` conversation). */
interface PinnedTab {
  id: string
  label: string
  icon: LucideIcon
  /** Pinned tabs sort by it, ascending. */
  order: number
  /** Something works in the tab: its label carries a dot. */
  isActive: boolean
  /** Without it the tab has no close button. */
  onClose?: () => void
  /** What opens by itself never takes the front from it. */
  isHeld: boolean
  detach?: TabDetach
}

/** The lasting tab of the pinned panel `id`. */
interface Launcher {
  id: string
  label: string
  icon: LucideIcon
  /** These tabs sort by it, ascending, before every other. */
  order: number
  onOpen: () => void
}

/** A pinned tab's id, or `OWNER_TAB` for what `FilePanel` shows. */
type PanelTab = string
const OWNER_TAB: PanelTab = "owner"

/** The file `openFile` shows. Text files opened after the first one join its Neovim session (`sessionKey`) as buffers. */
interface ShownFile {
  path: string
  sessionKey: string
}

/** How the panel stands: what a tab that comes to the front covers. */
interface PanelStand {
  front: { tab: PanelTab; isHeld: boolean } | null
  collapsed: boolean
}

interface FilePanelContextValue {
  slot: HTMLElement | null
  setSlot: (slot: HTMLElement | null) => void
  pinnedSlot: HTMLElement | null
  setPinnedSlot: (slot: HTMLElement | null) => void
  ownerId: string | null
  /** Open width the owner asked for, null for the half share. */
  ownerWidth: number | null
  /** `opensItself`: not by a click of the user, so a held tab stays in front. */
  claim: (id: string, close: () => void, width: number | null, opensItself: boolean) => void
  release: (id: string) => void
  pinnedTabs: PinnedTab[]
  /** Add or replace a pinned tab, the returned function removes it. */
  pin: (tab: PinnedTab) => () => void
  launchers: Launcher[]
  /** Add or replace a launcher, the returned function removes it. */
  addLauncher: (launcher: Launcher) => () => void
  shownTab: PanelTab
  showTab: (tab: PanelTab) => void
  /** Show pinned tab `id` and expand the panel; over a held tab only another held one shows. */
  revealTab: (id: string, isHeld?: boolean) => void
  /** Put back what `id` covered, once it is gone; behind another tab only forget it. */
  leaveTab: (id: string) => void
  /** Put back what `id` covers and keep it as a tab; alone in the panel it is collapsed. */
  hideTab: (id: string) => void
  freeFront: () => void
  /** Id of the shown tab's content, the tabs point at it. */
  panelId: string
  openFile: (path: string, line?: number) => void
  /** Opens a file in the workbench of a tab of its own. */
  onOpenInWorkbench?: (path: string) => void
  collapsed: boolean
  /** Something is in the panel, or the user opened it empty to launch something. */
  shown: boolean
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

/** Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. A held tab keeps the front: a click calls `useFreePanelFront` first. */
export function useRevealPanelTab(): (id: string) => void {
  return useFilePanelContext().revealTab
}

/** Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`, a `PinnedPanel` or `useRevealPanelTab`. What opens by itself must not call it. */
export function useFreePanelFront(): () => void {
  return useFilePanelContext().freeFront
}

export interface PanelView {
  /** It is in front and the panel is not collapsed. */
  isShown: boolean
  /** Open it by a click or key of the user, also over a held tab. */
  open: () => void
  /** Leave it, the panel then stands as before it came to the front. */
  close: () => void
  /** Close it while it is shown, else open it: covered by another tab it comes to the front. */
  toggle: () => void
}

/** Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on. */
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView {
  const { freeFront, revealTab, hideTab } = useFilePanelContext()
  const isShown = usePanelTabShown(id)
  return useMemo(() => {
    const open = () => {
      freeFront()
      show()
      revealTab(id)
    }
    const close = unmount ?? (() => hideTab(id))
    return { isShown, open, close, toggle: isShown ? close : open }
  }, [id, isShown, show, unmount, freeFront, revealTab, hideTab])
}

/** Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads. */
export function usePanelTabShown(id: string): boolean {
  const { shownTab, collapsed } = useFilePanelContext()
  return shownTab === id && !collapsed
}

/** The tab that shows: `front` while it is pinned, else what the owner shows, else the first pinned one. */
function shownTabOf(front: PanelStand["front"], pinnedTabs: readonly PinnedTab[], ownerId: string | null): PanelTab {
  if (front !== null && pinnedTabs.some((tab) => tab.id === front.tab)) return front.tab
  return ownerId !== null ? OWNER_TAB : pinnedTabs[0]?.id ?? OWNER_TAB
}

/** Image and PDF show as such, every other file as text. */
function isTextPath(path: string): boolean {
  const kind = kindOf(path)
  return kind !== "image" && kind !== "pdf"
}

/**
 * Own one tab's right file panel, which shares the width with the chat.
 *
 * - One `FilePanel` shows at a time, opening another closes the shown one
 * - Each `PinnedPanel` adds a tab before it, the header then switches between them
 * - `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
 * - Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it
 */
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode }) {
  const isNeovimEnabled = useNeovimSetting().enabled
  const [slot, setSlot] = useState<HTMLElement | null>(null)
  const [pinnedSlot, setPinnedSlot] = useState<HTMLElement | null>(null)
  const [ownerId, setOwnerId] = useState<string | null>(null)
  const [ownerWidth, setOwnerWidth] = useState<number | null>(null)
  const [pinnedTabs, setPinnedTabs] = useState<PinnedTab[]>([])
  // The pinned tab picked last, null after an owner claims the panel or a file opens. Held it stays until the user opens something else
  const [front, setFront] = useState<PanelStand["front"]>(null)
  const [file, setFile] = useState<ShownFile | null>(null)
  // A new object per open: opening the shown file at a line moves its cursor again
  const [fileLine, setFileLine] = useState<{ line: number } | null>(null)
  const [collapsed, setCollapsed] = useState(false)
  const [launchers, setLaunchers] = useState<Launcher[]>([])
  // The user opened the panel by its toggle: it then stays while it holds nothing
  const [isOpenedByUser, setOpenedByUser] = useState(false)
  const ownerRef = useRef<{ id: string; close: () => void } | null>(null)
  const panelId = useId()
  // What is on display, for the callbacks below, which keep their identity. Those that run several times before a render, as tabs
  // come and go together, write what they changed into it
  const isEmpty = ownerId === null && pinnedTabs.length === 0 && !(isOpenedByUser && launchers.length > 0)
  const standRef = useRef({ front, collapsed, pinnedTabs, ownerId, isEmpty })
  useLayoutEffect(() => { standRef.current = { front, collapsed, pinnedTabs, ownerId, isEmpty } })
  /** Per pinned tab what it covered when it came to the front. */
  const coveredRef = useRef(new Map<string, PanelStand>())
  /** What was on display before `freeFront`, until something takes the front. */
  const freedRef = useRef<typeof standRef.current | null>(null)

  /** Take out what `id` covered. The views that cover `id` take it over, so none of them leads back to `id` or in a circle. */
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
    const { front, collapsed, pinnedTabs, ownerId, isEmpty } = freedRef.current ?? standRef.current
    freedRef.current = null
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

  const claim = useCallback((id: string, close: () => void, width: number | null, opensItself: boolean) => {
    const previous = ownerRef.current
    ownerRef.current = { id, close }
    freedRef.current = null
    setOwnerId(id)
    setOwnerWidth(width)
    setCollapsed(false)
    setFront((current) => opensItself && current?.isHeld ? current : null)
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
  const showTab = useCallback((tab: PanelTab) => {
    // Picked by the user it covers what is on display now
    freedRef.current = null
    if (tab !== OWNER_TAB) cover(tab)
    setFront(tab === OWNER_TAB ? null : { tab, isHeld: pinnedTabs.some(({ id, isHeld }) => id === tab && isHeld) })
  }, [pinnedTabs, cover])
  const revealTab = useCallback((id: string, isHeld = false) => {
    const isBlocked = !isHeld && freedRef.current === null && standRef.current.front?.isHeld === true
    if (!isBlocked) {
      cover(id)
      standRef.current = { ...standRef.current, front: { tab: id, isHeld }, collapsed: false }
    }
    setFront((current) => current?.isHeld && !isHeld ? current : { tab: id, isHeld })
    setCollapsed(false)
  }, [cover])
  const leaveTab = useCallback((id: string) => {
    const { front, collapsed, pinnedTabs, ownerId } = standRef.current
    // Gone before it ever showed, as in React's strict mode, it is about to come back
    if (pinnedTabs.some((tab) => tab.id === id)) {
      const covered = uncover(id)
      const left = { ...standRef.current, pinnedTabs: pinnedTabs.filter((tab) => tab.id !== id) }
      if (covered && !collapsed && shownTabOf(front, pinnedTabs, ownerId) === id) {
        left.front = covered.front
        // Left empty it is shut anyway, and what appears next still opens it
        left.collapsed = covered.collapsed && (ownerId !== null || left.pinnedTabs.length > 0)
        setFront(left.front)
        setCollapsed(left.collapsed)
      }
      standRef.current = left
    }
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
  const freeFront = useCallback(() => {
    freedRef.current = standRef.current
    setFront(null)
    setCollapsed(false)
  }, [])
  const pin = useCallback((tab: PinnedTab) => {
    const others = (tabs: PinnedTab[]) => tabs.filter((pinned) => pinned.id !== tab.id)
    setPinnedTabs((tabs) => [...others(tabs), tab].sort((first, second) => first.order - second.order))
    return () => setPinnedTabs(others)
  }, [])
  const addLauncher = useCallback((launcher: Launcher) => {
    const others = (list: Launcher[]) => list.filter(({ id }) => id !== launcher.id)
    setLaunchers((list) => [...others(list), launcher].sort((first, second) => first.order - second.order))
    return () => setLaunchers(others)
  }, [])
  // A ref, so that `openFile` keeps its identity across the files it opens
  const filePathRef = useRef<string | null>(null)
  useLayoutEffect(() => { filePathRef.current = file?.path ?? null }, [file])
  // Reopening the shown file claims nothing, so expand and show it here too
  const openFile = useCallback((path: string, line?: number) => {
    // The file the panel already holds is not drawn again, so nothing would end its interaction
    if (path !== filePathRef.current) startInteraction("open_file", { key: path })
    freedRef.current = null
    setFile((shown) => {
      const joinsSession = shown !== null && isNeovimEnabled && isTextPath(shown.path) && isTextPath(path)
      return { path, sessionKey: joinsSession ? shown.sessionKey : path }
    })
    setFileLine(line !== undefined && Number.isInteger(line) && line > 0 ? { line } : null)
    setCollapsed(false)
    setFront(null)
  }, [isNeovimEnabled])

  const shownTab = shownTabOf(front, pinnedTabs, ownerId)
  const hasContent = ownerId !== null || pinnedTabs.length > 0
  const isAvailable = hasContent || launchers.length > 0
  const shown = hasContent || (isOpenedByUser && isAvailable)
  const isExpanded = shown && !collapsed
  const toggleExpanded = useCallback(() => {
    freedRef.current = null
    // A file still loading in the panel would otherwise record the time it is shut
    if (isExpanded && filePathRef.current !== null) cancelInteraction("open_file")
    // Shut while empty it is not collapsed: what appears next, e.g. the agent's browser, still opens it
    setCollapsed(isExpanded && hasContent)
    // Put away by the user it holds nothing back: what opens the panel next shows
    if (isExpanded) setFront((current) => current && { ...current, isHeld: false })
    setOpenedByUser(!isExpanded)
  }, [isExpanded, hasContent])
  const value = useMemo(
    () => ({ slot, setSlot, pinnedSlot, setPinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, onOpenInWorkbench, collapsed, shown, isAvailable, toggleExpanded, launchers, addLauncher, leaveTab, hideTab, freeFront }),
    [slot, pinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, onOpenInWorkbench, collapsed, shown, isAvailable, toggleExpanded, launchers, addLauncher, leaveTab, hideTab, freeFront],
  )
  return (
    <FilePanelContext.Provider value={value}>
      {children}
      {file && <LazyRootFileView key={file.sessionKey} path={file.path} at={fileLine} onPathChange={showBuffer} onClose={closeFile} />}
    </FilePanelContext.Provider>
  )
}

/**
 * The panel itself, placed right after the tab's main surface: the right `SidePanel`.
 *
 * - Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
 * - Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
 * - The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
 * - Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change
 */
export function FilePanelSlot() {
  const { slot, setSlot, setPinnedSlot, ownerId, ownerWidth, pinnedTabs, shownTab, collapsed, shown } = useFilePanelContext()
  const [sharedWidth, setSharedWidth] = useState(0)
  const [openWidth, setOpenWidth] = useState(0)
  const [, setOpenShare] = useDeviceSetting(DEVICE_SETTINGS.filePanelShare)
  const expanded = shown && !collapsed
  const isPinnedShown = shownTab !== OWNER_TAB

  useLayoutEffect(() => {
    const panel = slot?.closest("aside")
    const main = panel?.previousElementSibling
    if (!shown || !panel || !main) return
    const measureShared = () => Math.round(main.getBoundingClientRect().width + panel.getBoundingClientRect().width)
    const openWidthOf = (shared: number) => ownerWidth ?? Math.round(shared * readDeviceSetting(DEVICE_SETTINGS.filePanelShare))
    const opened = measureShared()
    // A tab hidden while its panel first shows measures 0: the open width is then taken once the tab is laid out
    if (opened > 0) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- the open width is measured from the laid-out surfaces
      setSharedWidth(opened)
      setOpenWidth(openWidthOf(opened))
    }
    // A window or left sidebar resize changes the shared width, the panel shrinks into the new limit. A hidden tab measures 0, its width stays
    const observer = new ResizeObserver(() => {
      const shared = measureShared()
      if (shared === 0) return
      setSharedWidth(shared)
      setOpenWidth((width) => (width === 0 ? openWidthOf(shared) : Math.min(width, Math.round(shared * MAX_SHARE))))
    })
    observer.observe(main)
    return () => observer.disconnect()
  }, [shown, slot, ownerWidth])

  const dragTo = (width: number) => {
    setOpenWidth(width)
    if (sharedWidth > 0 && ownerWidth === null) setOpenShare(Math.min(MAX_SHARE, width / sharedWidth))
  }

  return (
    <SidePanel side="right" open={expanded} width={openWidth} onWidthChange={dragTo} maxWidth={Math.round(sharedWidth * MAX_SHARE)} label="File panel">
      {ownerId === null && <PanelHeader owner={null} />}
      {ownerId === null && pinnedTabs.length === 0 && <p className="flex flex-1 items-center justify-center text-xs text-ink-faint">Nothing open</p>}
      <div ref={setSlot} className={cn("flex min-h-0 flex-col", !isPinnedShown && ownerId !== null && "flex-1")} />
      <div ref={setPinnedSlot} className={cn("min-h-0 flex-1 flex-col", isPinnedShown ? "flex" : "hidden")} />
    </SidePanel>
  )
}

/** Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. */
export function FilePanelToggle() {
  const { isAvailable, shown, collapsed, toggleExpanded } = useFilePanelContext()
  if (!isAvailable || (shown && !collapsed)) return null
  return <PanelToggleButton open={false} onClick={toggleExpanded} openLabel="Open file panel" closeLabel="Close file panel" />
}

/** The owner a panel header names: its label, extra controls and close. */
interface HeaderOwner {
  label: string
  onClose: () => void
  actions?: ReactNode
}

function PinnedTabLabel({ label, icon: Icon, isActive, isShown }: { label: string; icon: LucideIcon; isActive: boolean; isShown: boolean }) {
  return <><Icon className="h-3.5 w-3.5 shrink-0" /><span className={cn("truncate", !isShown && "@max-lg:sr-only")}>{label}</span>{isActive && <StatusDot tone="active" />}</>
}

function CloseButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className="rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink">
      <X className="h-3.5 w-3.5" />
    </button>
  )
}

/**
 * The panel's header: collapse toggle, then the tabs, or the owner's name when it is all there is, then the owner's actions and close.
 *
 * - The launchers' tabs come first and stay, their panel open or not; a click opens it. Then the other pinned tabs and the owner's
 * - In a narrow panel only the shown tab keeps its label beside the icon
 */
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
      {owner && !hasTabs && <CloseButton label="Close panel" onClick={owner.onClose} />}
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
 * Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then `label`, `actions` and a close button.
 *
 * - `width` px replaces the half-share open width
 * - `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat). It may open by itself, so a held tab stays in front: a click that opens it calls `useFreePanelFront`
 * - Beside pinned tabs a `bare` one gets the tab row too, with its `actions` in a row below while it shows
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
    claim(id, () => closeOwned(), width ?? null, bare)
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
 * Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the same card with only its tab.
 *
 * - Pinned tabs sort by `order`; with `onClose` the tab has a close button
 * - Opening a file switches to the file's tab, the pinned tabs stay one click away
 * - A new non-null `revealKey` (the newest `/btw` question) shows this tab and expands the panel
 * - `isHeld` keeps it in front of what opens by itself, once revealed, picked or pressed. The others also mount again with an old `revealKey`, so a click outside the panel that opens one calls `useFreePanelFront`
 * - Unmounted while in front it puts back what it covered
 * - `detach` lets the user take the content out, by the header's button or by dragging the tab
 */
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, isHeld = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
}) {
  const { pinnedSlot, pin, revealTab, leaveTab, showTab, shownTab } = useFilePanelContext()
  // The tab keeps one function each, the latest `onClose` and `detach` run
  const handlers = useRef({ onClose, detach })
  useLayoutEffect(() => { handlers.current = { onClose, detach } })
  const isClosable = onClose !== undefined
  const detachLabel = detach?.label
  useEffect(
    () => pin({
      id, label, icon, order, isActive, isHeld,
      onClose: isClosable ? () => handlers.current.onClose?.() : undefined,
      detach: detachLabel === undefined ? undefined : { label: detachLabel, onClick: () => handlers.current.detach?.onClick(), onPress: (event) => handlers.current.detach?.onPress(event) },
    }),
    [id, label, icon, order, isActive, isHeld, isClosable, detachLabel, pin],
  )
  useEffect(() => {
    if (revealKey !== null) revealTab(id, isHeld)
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

/** Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open; an open one is shown by the row itself. */
export function PanelLauncher({ id, label, icon, order, onOpen }: Launcher) {
  const { addLauncher } = useFilePanelContext()
  const open = useRef(onOpen)
  useLayoutEffect(() => { open.current = onOpen })
  useEffect(() => addLauncher({ id, label, icon, order, onOpen: () => open.current() }), [id, label, icon, order, addLauncher])
  return null
}

export const LOAD_MESSAGES: Record<FileLoadFailure, string> = {
  forbidden: "This file is outside the folders gigachad-bot can read.",
  missing: "This file does not exist.",
  binary: "This is not a text file.",
  failed: "Could not load this file.",
}
