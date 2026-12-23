// The tab picker (Space): every open tab most recently active first (`useMarkTabActivity`), drawn like the agent session picker (`PiSessionPicker`): title, elapsed time and directory, a project
// filter (Tab / Shift+Tab), switch, close and new-tab actions and a preview of the highlighted tab.
// - A Pi tab is titled and placed by its thread (`useSessionRows`): the title, the checkout it ran in as its project, its directory
// - A Pi tab's row carries its thread's unread mark (`usePiThreadUnread`)
// - Works with TabManager through `TabStripContext` (tabs.ts)
"use client"

import { useContext, useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react"
import { Plus, X } from "lucide-react"
import { FloatingPicker, isRemoveRowKey, neighbourKey, useProjectFilter } from "@/components/ui/CommandPicker"
import { itemOf, piThreadOf, useTab, type Tab } from "@/contexts/TabContext"
import { useDisplayName, useProject } from "@/contexts/ProjectContext"
import { useEventListener } from "@/hooks/useEventListener"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { useNowMs } from "@/hooks/useNowMs"
import { PATH_COLLATOR, shortPath } from "@/lib/paths"
import { compactElapsed, isAltOnly, isEditableTarget } from "@/lib/utils"
import { piSessionFolder, piSessionRepository, usePiRepositories, usePiThreadUnread } from "@/features/pi/usePiSidebar"
import { useSessionRows } from "@/features/threads/threadSessions"
import { TabStripContext, tabLocation, type TabStripValue } from "./tabs"

const GENERAL = "general"

/** Controls a pressed Space acts on itself: buttons, links, checkboxes and the like. */
const SPACE_CONTROLS = "button, a[href], summary, select, [role='button'], [role='checkbox'], [role='switch'], [role='option'], [role='menuitem'], [role='tab'], [data-terminal]"

/** A row: the tab, its project, its title, the line under it and when it was last active (ms, null when unknown). */
interface TabEntry { tab: Tab; project: string; category: string; title: string; detail: string; at: number | null }

function Spinner() {
  return <span className="h-2.5 w-2.5 shrink-0 animate-spin rounded-full border border-ink-faint border-t-ink-muted" />
}

/** A dot after the title of a Pi tab whose thread changed since it was last viewed. */
function UnreadMark({ threadId }: { threadId: string | null }) {
  const unread = usePiThreadUnread(threadId)
  return unread ? <span role="img" aria-label="Unread" className="h-1.5 w-1.5 shrink-0 self-center rounded-full bg-ink" /> : null
}

/** A bare Space pressed outside text fields and controls that take it, nothing else took it. */
function isPickerSpace(event: KeyboardEvent): boolean {
  const plain = !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey && !event.isComposing && !event.defaultPrevented
  const target = event.target instanceof Element ? event.target : null
  return plain && event.code === "Space" && !isEditableTarget(target, { includeSelect: true }) && !target?.closest(SPACE_CONTROLS)
}

/** Delete at the search's end, or Alt+W: close the highlighted tab and keep picking. */
function isCloseTabKey(event: ReactKeyboardEvent<HTMLInputElement>): boolean {
  return isRemoveRowKey(event) || (event.key === "w" && isAltOnly(event))
}

/**
 * Open state of the tab picker: a tapped Space opens it.
 *
 * - Opens on release, a press held through a pointer press is the canvas's pan, not a tap
 * - Listens only while its tab is frontmost, and closes when the tab goes to the background or, in the app's chrome, another comes to the front — unless the picker itself closed the front tab (`stayOpen`), it then stays open over the start page
 */
function useSpaceToOpen(isActive: boolean, tabId: string, stayOpen: boolean, clearStayOpen: () => void) {
  const [open, setOpen] = useState(false)
  const armed = useRef(false)
  useEventListener("window", "keydown", (event) => {
    if (event.repeat || !isPickerSpace(event)) return
    // No page scroll under the opening picker
    event.preventDefault()
    armed.current = true
  }, { active: isActive && !open })
  useEventListener("window", "pointerdown", () => { armed.current = false }, { active: isActive && !open })
  useEventListener("window", "keyup", (event) => {
    if (event.code !== "Space" || !armed.current) return
    armed.current = false
    setOpen(true)
  }, { active: isActive && !open })
  useResetOnChange(isActive && tabId, () => {
    if (stayOpen) { clearStayOpen(); return }
    setOpen(false)
  })
  return { open, close: () => setOpen(false) }
}

/** One list without headings, the most recently active tab first (`at` as of `order`); tabs without activity follow in project and file order. */
function sortedByActivity(entries: TabEntry[], order: Map<string, number> | null): TabEntry[] {
  const at = (entry: TabEntry) => order?.get(entry.tab.id) ?? entry.at ?? 0
  return [...entries].sort((left, right) => at(right) - at(left)
    || Number(left.project === GENERAL) - Number(right.project === GENERAL)
    || PATH_COLLATOR.compare(left.project, right.project)
    || PATH_COLLATOR.compare(left.title, right.title)
    || left.tab.id.localeCompare(right.tab.id))
}

/** Fills the preview window, the tab `tabId` is scaled into it exactly as it looks frontmost (`TabManager`). */
function TabPeekSlot({ tabId, peek }: { tabId: string; peek: TabStripValue["peek"] }) {
  const slotRef = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (!slotRef.current) return
    peek({ id: tabId, slot: slotRef.current })
    return () => peek(null)
  }, [tabId, peek])
  return <div ref={slotRef} className="h-full w-full" />
}

/** Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open. */
export function TabPicker() {
  const strip = useContext(TabStripContext)
  const { tab, isActive } = useTab()
  const { projects } = useProject()
  const shownName = useDisplayName()
  const { rows } = useSessionRows()
  const repositories = usePiRepositories()
  const now = useNowMs()
  const [stayOpen, setStayOpen] = useState(false)
  const { open, close } = useSpaceToOpen(isActive && strip !== null, tab.id, stayOpen, () => setStayOpen(false))

  const projectName = (slug: string | null) => projects.find((project) => project.slug === slug)?.name ?? slug ?? GENERAL
  const threads = new Map(rows.map((row) => [row.key, row]))
  const describe = (tab: Tab): TabEntry => {
    const { category, file } = tabLocation(tab, shownName)
    const item = itemOf(tab, "pi")
    const row = threads.get(piThreadOf(tab) ?? "")
    const cwd = row?.cwd ?? item?.pi?.repo
    // An agent tab belongs to the checkout its thread ran in, other tabs to their project
    // Activity: the last message, model turn or edit in this session; an agent's thread also counts its turns from before it
    const at = Math.max(strip?.activityAt(tab.id) ?? 0, row ? Date.parse(row.updatedAt) : 0) || null
    if (cwd) return { tab, category, project: piSessionRepository({ cwd }, repositories)?.name ?? shortPath(cwd), title: row?.title ?? file, detail: shortPath(piSessionFolder({ cwd }, repositories)), at }
    const project = projectName(tab.projectSlug)
    return { tab, category, project, title: file, detail: `${project} · ${category}`, at }
  }
  const described = (strip?.tabs ?? []).map(describe)
  // Activity as of opening: picking or closing rows while open never reorders the list
  const [order, setOrder] = useState<Map<string, number> | null>(null)
  if (strip && open) {
    // The tab in front keeps its place by activity, the highlight starts on it (`initialKey`)
    if (order === null) setOrder(new Map(described.map((entry) => [entry.tab.id, entry.at ?? 0])))
  } else if (order !== null) setOrder(null)
  const entries = sortedByActivity(described, order)
  // Projects by last use: the list is newest first, so first appearance orders them
  const filter = useProjectFilter([...new Set(entries.map((entry) => entry.project))])
  if (!strip || !open) return null
  const shown = entries.filter((entry) => filter.active === null || entry.project === filter.active)

  return <FloatingPicker<TabEntry>
    label="Tabs"
    groups={[{ key: "tabs", items: shown }]}
    itemKey={(entry) => entry.tab.id}
    searchPlaceholder="Search tabs…"
    searchText={(entry) => `${entry.project} ${entry.title} ${entry.detail} ${strip.labelOf(entry.tab)}`}
    header={filter.bar ?? undefined}
    searchAction={(closePicker) => <button type="button" aria-label="New tab" onClick={() => { strip.add(); closePicker() }}
      className="rounded p-1 text-ink-faint hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <Plus aria-hidden className="h-3.5 w-3.5" />
    </button>}
    renderItem={(entry) => <>
      <span className="flex min-w-0 flex-1 flex-col py-0.5">
        <span className="flex min-w-0 items-center gap-2">
          <span className="flex w-1.5 shrink-0 justify-center"><UnreadMark threadId={piThreadOf(entry.tab)} /></span>
          <span className="truncate leading-5">{entry.title}</span>
        </span>
        <span className="ml-3.5 flex min-w-0 gap-2 text-[10px] tabular-nums text-ink-subtle">
          <span className="w-6 shrink-0">{entry.at ? compactElapsed(entry.at, now) : ""}</span>
          <span className="min-w-0 truncate">{entry.detail}</span>
          {entry.tab.id === strip.activeTabId && <span className="shrink-0">current</span>}
        </span>
      </span>
      {strip.isLoading(entry.tab) && <Spinner />}
      <button type="button" aria-label={`Close ${entry.project} / ${entry.category} / ${entry.title}`}
        onClick={(event) => { event.stopPropagation(); if (entry.tab.id === strip.activeTabId) setStayOpen(true); strip.close(entry.tab.id) }}
        className="rounded p-0.5 text-ink-faint opacity-0 hover:text-ink focus-visible:opacity-100 in-data-highlighted:opacity-100">
        <X aria-hidden className="h-3 w-3" />
      </button>
    </>}
    renderPreview={(entry) => entry.tab.id === strip.activeTabId ? null : <TabPeekSlot tabId={entry.tab.id} peek={strip.peek} />}
    previewAspect={strip.stackAspect()}
    initialKey={strip.activeTabId}
    onKeyDown={(event, entry, list) => {
      if (filter.onKeyDown(event)) return true
      const opensTab = event.key === "t" && isAltOnly(event)
      if (!opensTab && !isCloseTabKey(event)) return false
      // Handled here, so `TabManager`'s shortcut never switches away from the tab holding this picker
      event.preventDefault()
      event.stopPropagation()
      if (opensTab) {
        list.highlight(strip.add({ activate: false }))
        return true
      }
      // The front tab can close too: the start page takes its place, the picker stays open to pick another tab or Esc
      if (!entry) return true
      const neighbour = neighbourKey(list, entry.tab.id)
      if (neighbour) list.highlight(neighbour)
      if (entry.tab.id === strip.activeTabId) setStayOpen(true)
      strip.close(entry.tab.id)
      return true
    }}
    onPick={(entry) => { strip.select(entry.tab.id); return true }}
    onClose={close}
    panelClassName="w-96"
  />
}
