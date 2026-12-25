// The right side panel of an app tab, shared by everything that shows beside the main surface: an opened file, a chat, pinned tabs.
// - `FilePanelProvider` holds the state, `FilePanelSlot` is the panel, `FilePanel` and `PinnedPanel` render into it through
//   portals; all of them and the hooks throw without the provider
// - One `FilePanel` owns the panel at a time: a new one closes the previous one through its `onClose`
// - A `PanelLauncher` puts a button for one pinned tab into the panel's own bar, there whether or not the tab is open. With one the
//   panel opens empty too; a launched tab is named by its button and leaves the tab row
// - Collapsing or switching tabs only hides: the content stays mounted (Neovim keeps running) and goes on loading unless it asks
//   `usePanelTabShown`, which knows nothing of a hidden app tab or page
// - The slot must directly follow the tab's main surface: the panel measures its previous sibling for the width the two share
// Works with ./RootFileView (the opened file) and `components/ui/SidePanel`.
"use client"

import { createContext, useCallback, useEffect, useEffectEvent, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { createPortal } from "react-dom"
import dynamic from "next/dynamic"
import { X, type LucideIcon } from "lucide-react"
import { PanelToggleButton, TopBarPanelButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanel } from "@/components/ui/SidePanel"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { TopBarPill } from "@/features/navigation/TopBar"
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
}

/** A button of the panel's bar for the pinned tab `id`. */
interface Launcher {
  id: string
  label: string
  icon: LucideIcon
  /** Buttons sort by it, ascending. */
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

interface FilePanelContextValue {
  slot: HTMLElement | null
  setSlot: (slot: HTMLElement | null) => void
  pinnedSlot: HTMLElement | null
  setPinnedSlot: (slot: HTMLElement | null) => void
  ownerId: string | null
  /** Open width the owner asked for, null for the half share. */
  ownerWidth: number | null
  claim: (id: string, close: () => void, width: number | null) => void
  release: (id: string) => void
  pinnedTabs: PinnedTab[]
  /** Add or replace a pinned tab, the returned function removes it. */
  pin: (tab: PinnedTab) => () => void
  launchers: Launcher[]
  /** Add or replace a launcher, the returned function removes it. */
  addLauncher: (launcher: Launcher) => () => void
  shownTab: PanelTab
  showTab: (tab: PanelTab) => void
  /** Show pinned tab `id` and expand the panel. */
  revealTab: (id: string) => void
  /** Id of the shown tab's content, the tabs point at it. */
  panelId: string
  openFile: (path: string, line?: number) => void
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

/** Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. */
export function useRevealPanelTab(): (id: string) => void {
  return useFilePanelContext().revealTab
}

/** Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads. */
export function usePanelTabShown(id: string): boolean {
  const { shownTab, collapsed } = useFilePanelContext()
  return shownTab === id && !collapsed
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
export function FilePanelProvider({ children }: { children: ReactNode }) {
  const isNeovimEnabled = useNeovimSetting().enabled
  const [slot, setSlot] = useState<HTMLElement | null>(null)
  const [pinnedSlot, setPinnedSlot] = useState<HTMLElement | null>(null)
  const [ownerId, setOwnerId] = useState<string | null>(null)
  const [ownerWidth, setOwnerWidth] = useState<number | null>(null)
  const [pinnedTabs, setPinnedTabs] = useState<PinnedTab[]>([])
  // The pinned tab picked last, null after an owner claims the panel or a file opens
  const [preferredTab, setPreferredTab] = useState<PanelTab | null>(null)
  const [file, setFile] = useState<ShownFile | null>(null)
  // A new object per open: opening the shown file at a line moves its cursor again
  const [fileLine, setFileLine] = useState<{ line: number } | null>(null)
  const [collapsed, setCollapsed] = useState(false)
  const [launchers, setLaunchers] = useState<Launcher[]>([])
  // The user opened the panel by its toggle: it then stays while it holds nothing
  const [isOpenedByUser, setOpenedByUser] = useState(false)
  const ownerRef = useRef<{ id: string; close: () => void } | null>(null)
  const panelId = useId()

  const claim = useCallback((id: string, close: () => void, width: number | null) => {
    const previous = ownerRef.current
    ownerRef.current = { id, close }
    setOwnerId(id)
    setOwnerWidth(width)
    setCollapsed(false)
    setPreferredTab(null)
    if (previous && previous.id !== id) previous.close()
  }, [])
  const release = useCallback((id: string) => {
    if (ownerRef.current?.id !== id) return
    ownerRef.current = null
    setOwnerId(null)
  }, [])
  const closeFile = useCallback(() => setFile(null), [])
  const showBuffer = useCallback((path: string) => setFile((shown) => shown && { ...shown, path }), [])
  const showTab = useCallback((tab: PanelTab) => setPreferredTab(tab === OWNER_TAB ? null : tab), [])
  const revealTab = useCallback((id: string) => {
    setPreferredTab(id)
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
  // Reopening the shown file claims nothing, so expand and show it here too
  const openFile = useCallback((path: string, line?: number) => {
    setFile((shown) => {
      const joinsSession = shown !== null && isNeovimEnabled && isTextPath(shown.path) && isTextPath(path)
      return { path, sessionKey: joinsSession ? shown.sessionKey : path }
    })
    setFileLine(line !== undefined && Number.isInteger(line) && line > 0 ? { line } : null)
    setCollapsed(false)
    setPreferredTab(null)
  }, [isNeovimEnabled])

  const isPreferredPinned = pinnedTabs.some((tab) => tab.id === preferredTab)
  const shownTab = isPreferredPinned && preferredTab !== null ? preferredTab
    : ownerId !== null ? OWNER_TAB
      : pinnedTabs[0]?.id ?? OWNER_TAB
  const hasContent = ownerId !== null || pinnedTabs.length > 0
  const isAvailable = hasContent || launchers.length > 0
  const shown = hasContent || (isOpenedByUser && isAvailable)
  const isExpanded = shown && !collapsed
  const toggleExpanded = useCallback(() => {
    // Shut while empty it is not collapsed: what appears next, e.g. the agent's browser, still opens it
    setCollapsed(isExpanded && hasContent)
    setOpenedByUser(!isExpanded)
  }, [isExpanded, hasContent])
  const value = useMemo(
    () => ({ slot, setSlot, pinnedSlot, setPinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, collapsed, shown, isAvailable, toggleExpanded, launchers, addLauncher }),
    [slot, pinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, collapsed, shown, isAvailable, toggleExpanded, launchers, addLauncher],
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

function PinnedTabLabel({ tab }: { tab: PinnedTab }) {
  const Icon = tab.icon
  return <><Icon className="h-3.5 w-3.5 shrink-0" /><span className="truncate">{tab.label}</span>{tab.isActive && <StatusDot tone="active" />}</>
}

function CloseButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className="rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <X className="h-3.5 w-3.5" />
    </button>
  )
}

/** The launchers as one pill, as the top bar has its controls. A click shows the tab when it is open and runs `onOpen` either way. */
function LauncherPill() {
  const { launchers, pinnedTabs, shownTab, showTab } = useFilePanelContext()
  if (launchers.length === 0) return null
  return (
    <TopBarPill>
      {launchers.map(({ id, label, icon, onOpen }) => {
        const tab = pinnedTabs.find((pinned) => pinned.id === id)
        const open = () => {
          if (tab) showTab(id)
          onOpen()
        }
        return <TopBarPanelButton key={id} icon={icon} label={label} isShown={tab !== undefined && shownTab === id} isActive={tab?.isActive} onClick={open} />
      })}
    </TopBarPill>
  )
}

/**
 * The panel's header: collapse toggle, then the tabs, or the name of the only thing open, then the owner's actions, close and the launchers.
 * A tab with a launcher is not in the tab row; while it shows, its close button stands before the launchers.
 */
function PanelHeader({ owner }: { owner: HeaderOwner | null }) {
  const { pinnedTabs, launchers, shownTab, showTab, panelId, toggleExpanded } = useFilePanelContext()
  const isLaunched = (id: string) => launchers.some((launcher) => launcher.id === id)
  const launchedTab = pinnedTabs.find((tab) => tab.id === shownTab && isLaunched(tab.id))
  const launchedLabel = launchedTab && launchers.find(({ id }) => id === launchedTab.id)?.label
  const ownerTab = owner && { value: OWNER_TAB, label: <span className="truncate">{owner.label}</span>, close: { label: "Close panel", onClick: owner.onClose } }
  const pinnedOptions = pinnedTabs.filter((tab) => !isLaunched(tab.id)).map((tab) => ({
    value: tab.id,
    label: <PinnedTabLabel tab={tab} />,
    close: tab.onClose && { label: `Close ${tab.label}`, onClick: tab.onClose },
  }))
  // The owner alone needs no tab, unless a launched tab can cover it
  const hasTabs = pinnedOptions.length > 0 || (owner !== null && pinnedTabs.length > 0)
  return (
    // Insets mirror the left sidebar's header
    <div className="flex h-10 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">
      <PanelToggleButton open onClick={toggleExpanded} openLabel="Open file panel" closeLabel="Close file panel" />
      {hasTabs ? (
        <PillTabs
          options={ownerTab ? [...pinnedOptions, ownerTab] : pinnedOptions}
          value={shownTab}
          onChange={showTab}
          tabs={{ label: "Panel tabs", idPrefix: panelId, panelId }}
          className="min-w-0 flex-1"
          pillClassName="flex min-w-0 items-center gap-1.5 px-2"
        />
      ) : <span className="min-w-0 flex-1 truncate">{owner?.label ?? launchedLabel}</span>}
      {owner?.actions}
      {owner && !hasTabs && <CloseButton label="Close panel" onClick={owner.onClose} />}
      {launchedTab?.onClose && <CloseButton label={`Close ${launchedLabel}`} onClick={launchedTab.onClose} />}
      <LauncherPill />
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
 * - `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat)
 */
export function FilePanel({ label, onClose, actions, width, bare = false, children }: {
  label: string
  onClose: () => void
  actions?: ReactNode
  width?: number
  bare?: boolean
  children: ReactNode
}) {
  const { slot, ownerId, claim, release } = useFilePanelContext()
  const id = useId()
  const closeOwned = useEffectEvent(onClose)
  useEffect(() => {
    claim(id, () => closeOwned(), width ?? null)
    return () => release(id)
  }, [id, claim, release, width])

  if (ownerId !== id || !slot) return null
  return createPortal(
    <section aria-label={label} className="flex min-h-0 flex-1 flex-col">
      {bare ? (
        <div className="flex h-10 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">
          <PanelToggleButton open onClick={onClose} openLabel="Open file panel" closeLabel={`Close ${label.toLowerCase()}`} />
          {actions}
        </div>
      ) : <PanelHeader owner={{ label, onClose, actions }} />}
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
 */
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  revealKey?: string | null
  children: ReactNode
}) {
  const { pinnedSlot, pin, revealTab, shownTab } = useFilePanelContext()
  // The tab keeps one close function, the latest `onClose` runs
  const closeRef = useRef(onClose)
  useLayoutEffect(() => { closeRef.current = onClose })
  const isClosable = onClose !== undefined
  useEffect(
    () => pin({ id, label, icon, order, isActive, onClose: isClosable ? () => closeRef.current?.() : undefined }),
    [id, label, icon, order, isActive, isClosable, pin],
  )
  useEffect(() => {
    if (revealKey !== null) revealTab(id)
  }, [id, revealKey, revealTab])

  const isShown = shownTab === id
  if (!pinnedSlot) return null
  return createPortal(
    <section aria-label={label} className={cn("min-h-0 flex-1 flex-col", isShown ? "flex" : "hidden")}>
      <TabBody tab={id}>{children}</TabBody>
    </section>,
    pinnedSlot,
  )
}

/** Keep a button for pinned tab `id` in the panel's bar while mounted. `onOpen` runs on every click, also while the tab is open; an open tab is shown by the bar itself. */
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
