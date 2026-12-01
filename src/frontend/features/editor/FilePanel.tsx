"use client"

import { createContext, useCallback, useEffect, useEffectEvent, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { X, type LucideIcon } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanel } from "@/components/ui/SidePanel"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { useTabId } from "@/contexts/TabContext"
import { useWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { extOf, isInside, isNotebookPath, kindOf, relativeIn, shortPath } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { fenceCode } from "@gigachad/chat-ui"
import { NotebookDocument, useEditorPath } from "@/features/notebook/NotebookDocument"
import { createNotebookTextStore } from "@/features/notebook/notebookTextStore"
import { NeovimEditor } from "./NeovimEditor"
import { RawFileView } from "./RawFileView"
import { useWorkbenchEditor } from "./useWorkbenchEditor"
import type { FileLoadFailure } from "@/hooks/useRootFileDocument"

/** Panel share of the width it splits with the main surface, on every open. */
const OPEN_SHARE = 0.5
/** Widest drag, as a share of that width, so the main surface stays usable. */
const MAX_SHARE = 0.8

/** A tab the panel keeps before whatever `FilePanel` shows (a Pi session's brainstorm or `/btw` conversation). */
interface PinnedTab {
  id: string
  label: string
  icon: LucideIcon
  /** Pinned tabs sort by it, ascending. */
  order: number
  /** Without it the tab has no close button. */
  onClose?: () => void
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
  shownTab: PanelTab
  showTab: (tab: PanelTab) => void
  /** Show pinned tab `id` and expand the panel. */
  revealTab: (id: string) => void
  /** Id of the shown tab's content, the tabs point at it. */
  panelId: string
  openFile: (path: string, line?: number) => void
  collapsed: boolean
  toggleCollapsed: () => void
}

const FilePanelContext = createContext<FilePanelContextValue | null>(null)

function useFilePanelContext(): FilePanelContextValue {
  return useRequiredContext(FilePanelContext, "File panel used outside FilePanelProvider")
}

/** Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). */
export function useOpenFile(): (path: string, line?: number) => void {
  return useFilePanelContext().openFile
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
  const toggleCollapsed = useCallback(() => setCollapsed((value) => !value), [])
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
  const value = useMemo(
    () => ({ slot, setSlot, pinnedSlot, setPinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, collapsed, toggleCollapsed }),
    [slot, pinnedSlot, ownerId, ownerWidth, claim, release, pinnedTabs, pin, shownTab, showTab, revealTab, panelId, openFile, collapsed, toggleCollapsed],
  )
  return (
    <FilePanelContext.Provider value={value}>
      {children}
      {file && <RootFileView key={file.sessionKey} path={file.path} at={fileLine} onPathChange={showBuffer} onClose={closeFile} />}
    </FilePanelContext.Provider>
  )
}

/**
 * The panel itself, placed right after the tab's main surface: the right `SidePanel`.
 *
 * - Opens at half the width the two share, keeps a dragged width until closed, never wider than the drag limit
 * - Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
 * - The owner's slot comes first: while a pinned tab shows, only the owner's header stays in it
 */
export function FilePanelSlot() {
  const { slot, setSlot, setPinnedSlot, ownerId, ownerWidth, pinnedTabs, shownTab, collapsed } = useFilePanelContext()
  const [sharedWidth, setSharedWidth] = useState(0)
  const [openWidth, setOpenWidth] = useState(0)
  const shown = ownerId !== null || pinnedTabs.length > 0
  const expanded = shown && !collapsed
  const isPinnedShown = shownTab !== OWNER_TAB

  useLayoutEffect(() => {
    const panel = slot?.closest("aside")
    const main = panel?.previousElementSibling
    if (!shown || !panel || !main) return
    const measureShared = () => Math.round(main.getBoundingClientRect().width + panel.getBoundingClientRect().width)
    const opened = measureShared()
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the open width is measured from the laid-out surfaces
    setSharedWidth(opened)
    setOpenWidth(ownerWidth ?? Math.round(opened * OPEN_SHARE))
    // A window or left sidebar resize changes the shared width, the panel shrinks into the new limit. A hidden tab measures 0, its width stays
    const observer = new ResizeObserver(() => {
      const shared = measureShared()
      if (shared === 0) return
      setSharedWidth(shared)
      setOpenWidth((width) => Math.min(width, Math.round(shared * MAX_SHARE)))
    })
    observer.observe(main)
    return () => observer.disconnect()
  }, [shown, slot, ownerWidth])

  return (
    <SidePanel side="right" open={expanded} width={openWidth} onWidthChange={setOpenWidth} maxWidth={Math.round(sharedWidth * MAX_SHARE)} label="File panel">
      <div ref={setSlot} className={cn("flex min-h-0 flex-col", !isPinnedShown && "flex-1")} />
      <div ref={setPinnedSlot} className={cn("min-h-0 flex-1 flex-col", isPinnedShown ? "flex" : "hidden")} />
    </SidePanel>
  )
}

/** Top bar toggle reopening the collapsed file panel. Expanded, the panel's own corner holds the toggle. */
export function FilePanelToggle() {
  const { ownerId, pinnedTabs, collapsed, toggleCollapsed } = useFilePanelContext()
  if ((ownerId === null && pinnedTabs.length === 0) || !collapsed) return null
  return <PanelToggleButton open={false} onClick={toggleCollapsed} openLabel="Open file panel" closeLabel="Close file panel" />
}

/** The owner a panel header names: its label, extra controls and close. */
interface HeaderOwner {
  label: string
  onClose: () => void
  actions?: ReactNode
}

function PinnedTabLabel({ tab }: { tab: PinnedTab }) {
  const Icon = tab.icon
  return <><Icon className="h-3.5 w-3.5 shrink-0" /><span className="truncate">{tab.label}</span></>
}

function CloseButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className="rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <X className="h-3.5 w-3.5" />
    </button>
  )
}

/** The panel's header: collapse toggle, then the owner's label, or the tabs while a pinned tab is there, then the owner's actions and close. */
function PanelHeader({ owner }: { owner: HeaderOwner | null }) {
  const { pinnedTabs, shownTab, showTab, panelId, toggleCollapsed } = useFilePanelContext()
  const ownerTab = owner && { value: OWNER_TAB, label: <span className="truncate">{owner.label}</span>, close: { label: "Close panel", onClick: owner.onClose } }
  const pinnedOptions = pinnedTabs.map((tab) => ({
    value: tab.id,
    label: <PinnedTabLabel tab={tab} />,
    close: tab.onClose && { label: `Close ${tab.label}`, onClick: tab.onClose },
  }))
  const hasTabs = pinnedTabs.length > 0
  return (
    // Insets mirror the left sidebar's header
    <div className="flex h-10 shrink-0 items-center gap-2 pl-4 pr-2 text-[11px] text-ink-subtle">
      <PanelToggleButton open onClick={toggleCollapsed} openLabel="Open file panel" closeLabel="Close file panel" />
      {hasTabs ? (
        <PillTabs
          options={ownerTab ? [...pinnedOptions, ownerTab] : pinnedOptions}
          value={shownTab}
          onChange={showTab}
          tabs={{ label: "Panel tabs", idPrefix: panelId, panelId }}
          className="min-w-0 flex-1"
          pillClassName="flex min-w-0 items-center gap-1.5 px-2"
        />
      ) : <span className="min-w-0 flex-1 truncate">{owner?.label}</span>}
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
export function PinnedPanel({ id, label, icon, order, onClose, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  onClose?: () => void
  revealKey?: string | null
  children: ReactNode
}) {
  const { pinnedSlot, pin, revealTab, shownTab, ownerId } = useFilePanelContext()
  // The tab keeps one close function, the latest `onClose` runs
  const closeRef = useRef(onClose)
  useLayoutEffect(() => { closeRef.current = onClose })
  const isClosable = onClose !== undefined
  useEffect(
    () => pin({ id, label, icon, order, onClose: isClosable ? () => closeRef.current?.() : undefined }),
    [id, label, icon, order, isClosable, pin],
  )
  useEffect(() => {
    if (revealKey !== null) revealTab(id)
  }, [id, revealKey, revealTab])

  const isShown = shownTab === id
  if (!pinnedSlot) return null
  return createPortal(
    <section aria-label={label} className={cn("min-h-0 flex-1 flex-col", isShown ? "flex" : "hidden")}>
      {ownerId === null && isShown && <PanelHeader owner={null} />}
      <TabBody tab={id}>{children}</TabBody>
    </section>,
    pinnedSlot,
  )
}

export const LOAD_MESSAGES: Record<FileLoadFailure, string> = {
  forbidden: "This file is outside the folders gigachad-bot can read.",
  missing: "This file does not exist.",
  binary: "This is not a text file.",
  failed: "Could not load this file.",
}

/** Markdown renders as itself, any other text as a code block highlighted by its extension. */
function asMarkdown(path: string, content: string): string {
  return kindOf(path) === "markdown" ? content : fenceCode(extOf(path), content)
}

/** `path` as the panel names it: relative to the tab's working directory when inside it, else with `~` for the home directory. */
function useFileLabel(path: string): string {
  const workingDirectory = useWorkingDirectory(useTabId())
  const isInWorkingDirectory = workingDirectory !== undefined && isInside(path, workingDirectory)
  return isInWorkingDirectory ? relativeIn(workingDirectory, path) : shortPath(path)
}

interface RootFileViewProps {
  path: string
  at: { line: number } | null
  /** Neovim shows another of its buffers, or goes back to the shown one when a file did not open. */
  onPathChange: (path: string) => void
  onClose: () => void
}

/** Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only. */
function RootFileView(props: RootFileViewProps) {
  const label = useFileLabel(props.path)
  const kind = kindOf(props.path)
  if (kind === "image" || kind === "pdf") return <FilePanel label={label} onClose={props.onClose}><RawFileView path={props.path} kind={kind} /></FilePanel>
  if (isNotebookPath(props.path)) return <NotebookFileView path={props.path} label={label} onClose={props.onClose} />
  return <TextFileView {...props} label={label} />
}

/** Notebook: the app's notebook editor, without Neovim. */
function NotebookFileView({ path, label, onClose }: { path: string; label: string; onClose: () => void }) {
  const editor = useEditorPath(path)
  const [textStore] = useState(createNotebookTextStore)
  const tabId = useTabId()
  if (tabId === null) throw new Error("A notebook opens only inside a tab")
  return (
    <FilePanel label={label} onClose={onClose}>
      <NotebookDocument editor={editor} tabId={tabId} textStore={textStore} />
    </FilePanel>
  )
}

/** Text file: in Neovim `:w` saves the buffer in place and `:q` closes the panel, `at` puts the cursor on its line, `path` changes switch Neovim's buffer. */
function TextFileView({ path, at, onPathChange, onClose, label }: RootFileViewProps & { label: string }) {
  const neovim = useNeovimSetting()
  const [notice, setNotice] = useState<string | null>(null)
  const editor = useWorkbenchEditor({ path, enabled: neovim.enabled, onPathChange, onClose, onNotice: setNotice })
  const revealLine = useEffectEvent((line: number) => editor.reveal(path, line))
  // Once the session takes commands (its terminal is set)
  const { terminal } = editor
  useEffect(() => {
    if (terminal && at) revealLine(at.line)
  }, [terminal, at])

  return (
    <FilePanel label={label} onClose={onClose}>
      <ErrorText className="px-4 pb-1">{notice}</ErrorText>
      {editor.loadError ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{LOAD_MESSAGES[editor.loadError]}</div>
      ) : editor.content === null ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">Loading…</div>
      ) : neovim.enabled ? (
        <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} />
      ) : (
        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4">
          <LaTeXMarkdown content={asMarkdown(path, editor.content)} />
        </div>
      )}
    </FilePanel>
  )
}
