// The tab picker, opened by Space: lists the open tabs, most recently active first, to preview, switch to, close or add one.
"use client"

import { useContext, useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react"
import { Plus, X } from "lucide-react"
import { FloatingPicker, isRemoveRowKey, neighbourKey, useProjectFilter, useReportPreview } from "@/components/ui/CommandPicker"
import { SessionCard } from "@/components/ui/SessionCard"
import { itemOf, piThreadOf, useTab, type Tab } from "@/contexts/TabContext"
import { useDisplayName, useProject } from "@/contexts/ProjectContext"
import { useEventListener } from "@/hooks/useEventListener"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { useNowMs } from "@/hooks/useNowMs"
import { PATH_COLLATOR, shortPath } from "@/lib/paths"
import { isAltOnly, isEditableTarget } from "@/lib/utils"
import { PiStatusDot } from "@/features/pi/usePiSidebar"
import { piSessionFolder, piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useSessionStandings } from "@/features/threads/sessionStandings"
import { useSessionRows } from "@/features/threads/threadSessions"
import type { SessionRow } from "@/lib/client"
import { TabStripContext, tabLocation, type TabStripValue } from "./tabs"

const GENERAL = "general"

/** What takes a pressed Space itself. */
const SPACE_CONTROLS = "button, a[href], summary, select, [role='button'], [role='checkbox'], [role='switch'], [role='option'], [role='menuitem'], [role='tab'], [data-owns-keys]"

interface TabEntry {
  tab: Tab
  /** The session it shows, undefined without one. */
  session: SessionRow | undefined
  project: string
  category: string
  title: string
  /** The line under the title. */
  detail: string
  /** When the tab was last active (ms since the epoch), null when unknown. */
  activeAt: number | null
}

function TabCard({ entry, isCurrent, now }: { entry: TabEntry; isCurrent: boolean; now: number }) {
  const { session } = entry
  const { statusOf } = useSessionStandings(session ? [session] : [])
  const status = session && statusOf(session)
  return <SessionCard title={entry.title} isUnread={status?.unread} at={entry.activeAt} now={now}
    mark={status ? <PiStatusDot status={status} isSupervisor={session.thread.isSupervisor} /> : null}
    place={<>
      <span className="min-w-0 truncate">{entry.detail}</span>
      {isCurrent && <span className="shrink-0">current</span>}
    </>} />
}

/** Whether a bare Space was pressed that nothing else takes. */
function isPickerSpace(event: KeyboardEvent): boolean {
  const plain = !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey && !event.isComposing && !event.defaultPrevented
  const target = event.target instanceof Element ? event.target : null
  return plain && event.code === "Space" && !isEditableTarget(target, { includeSelect: true }) && !target?.closest(SPACE_CONTROLS)
}

function isCloseTabKey(event: ReactKeyboardEvent<HTMLInputElement>): boolean {
  return isRemoveRowKey(event) || (event.key === "w" && isAltOnly(event))
}

/**
 * Open state of the tab picker: a tapped Space opens it while its tab is in front, another tab in front closes it.
 * With `stayOpen` it outlives the next change of the tab in front, which then calls `clearStayOpen`.
 */
function useSpaceToOpen(isActive: boolean, tabId: string, stayOpen: boolean, clearStayOpen: () => void) {
  const [open, setOpen] = useState(false)
  const armed = useRef(false)
  useEventListener("window", "keydown", (event) => {
    if (event.repeat || !isPickerSpace(event)) return
    // Space would scroll the page
    event.preventDefault()
    armed.current = true
  }, { active: isActive && !open })
  // Space held while dragging pans the canvas, so only a release without a pointer press opens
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

/** The most recently active tab first, by `activityByTab` where it knows the tab; tabs without activity follow by project and title. */
function sortedByActivity(entries: TabEntry[], activityByTab: ReadonlyMap<string, number> | null): TabEntry[] {
  const activeAt = (entry: TabEntry) => activityByTab?.get(entry.tab.id) ?? entry.activeAt ?? 0
  return [...entries].sort((left, right) => activeAt(right) - activeAt(left)
    || Number(left.project === GENERAL) - Number(right.project === GENERAL)
    || PATH_COLLATOR.compare(left.project, right.project)
    || PATH_COLLATOR.compare(left.title, right.title)
    || left.tab.id.localeCompare(right.tab.id))
}

/** Fills the preview window with the live tab `tabId`, scaled down. */
function TabPeekSlot({ tabId, peek }: { tabId: string; peek: TabStripValue["peek"] }) {
  const slotRef = useRef<HTMLDivElement>(null)
  // Ready at once: the tab is already drawn
  useReportPreview(true)
  useLayoutEffect(() => {
    if (!slotRef.current) return
    peek({ id: tabId, slot: slotRef.current })
    return () => peek(null)
  }, [tabId, peek])
  return <div ref={slotRef} className="h-full w-full" />
}

/** Closing the tab in front keeps the picker open. */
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
    const threadActiveAt = row ? Date.parse(row.updatedAt) : 0
    const activeAt = Math.max(strip?.activityAt(tab.id) ?? 0, threadActiveAt) || null
    // An agent's tab belongs to the checkout its thread ran in
    if (cwd) return { tab, session: row, category, project: piSessionRepository({ cwd }, repositories)?.name ?? shortPath(cwd), title: row?.title ?? file, detail: shortPath(piSessionFolder({ cwd }, repositories)), activeAt }
    const project = projectName(tab.projectSlug)
    return { tab, session: row, category, project, title: file, detail: `${project} · ${category}`, activeAt }
  }
  const described = (strip?.tabs ?? []).map(describe)
  // Held while open, so picking or closing rows never reorders the list
  const [activityAtOpening, setActivityAtOpening] = useState<ReadonlyMap<string, number> | null>(null)
  if (strip && open) {
    if (activityAtOpening === null) setActivityAtOpening(new Map(described.map((entry) => [entry.tab.id, entry.activeAt ?? 0])))
  } else if (activityAtOpening !== null) setActivityAtOpening(null)
  const entries = sortedByActivity(described, activityAtOpening)
  const filter = useProjectFilter([...new Set(entries.map((entry) => entry.project))])
  if (!strip || !open) return null
  const shown = entries.filter((entry) => filter.active === null || entry.project === filter.active)

  return <FloatingPicker<TabEntry>
    label="Tabs"
    kind="tabs"
    groups={[{ key: "tabs", items: shown }]}
    itemKey={(entry) => entry.tab.id}
    searchPlaceholder="Search tabs…"
    searchText={(entry) => `${entry.project} ${entry.title} ${entry.detail}`}
    header={filter.bar ?? undefined}
    searchAction={(closePicker) => <button type="button" aria-label="New tab" onClick={() => { strip.add(); closePicker() }}
      className="rounded p-1 text-ink-faint hover:text-ink">
      <Plus aria-hidden className="h-3.5 w-3.5" />
    </button>}
    renderItem={(entry) => <>
      <TabCard entry={entry} isCurrent={entry.tab.id === strip.activeTabId} now={now} />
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
      // The app's own shortcut for these keys would switch tabs
      event.preventDefault()
      event.stopPropagation()
      if (opensTab) {
        list.highlight(strip.add({ activate: false }))
        return true
      }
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
