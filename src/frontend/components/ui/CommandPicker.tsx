// The list-and-preview picker behind every finder of the app, with its project filter and Alt+key open state.
// Its preview is a picture: the pointer passes through it, except on `PreviewControls`.
"use client"

import { Search } from "lucide-react"
import {
  createContext, useCallback, useContext, useEffect, useEffectEvent, useId, useLayoutEffect, useRef, useState,
  type KeyboardEvent, type ReactNode,
} from "react"
import { createPortal } from "react-dom"
import { useIsPresent } from "framer-motion"
import { useTabActive, useTabId } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { cancelInteraction, endInteraction, interactionPainted, startInteraction, type PickerKind, type SearchKind } from "@/lib/perf"
import { scrollForReader } from "@/lib/readerScroll"
import { cn, isAltOnly, isTerminalKeyEvent } from "@/lib/utils"
import { FLOATING_PANEL_CLASS, FloatingPanel } from "./FloatingWindow"
import { ModalBackdrop } from "./ModalBackdrop"
import { AmbientCopy } from "./AmbientCopy"
import { SIDEBAR_CARD_CLASS, SidePanelScroll } from "./SidePanel"
import { PillPopover, usePillPopover, type PillPopoverState } from "./PillPopover"

/** Corner radius of the preview window. */
export const PICKER_PANEL_RADIUS_PX = 16

/** Section of a picker list, headed by its `label`. */
export interface PickerGroup<T> { key: string; label?: string; items: T[] }

/** Whether a picker shows every row of its query. After a failed search it may still show rows found without it. */
export type PickerRowState = "unknown" | "loading" | "complete" | "failed"

interface PickerListProps<T> {
  /** Accessible name of the list. */
  label: string
  /** Groups without a shown item hide. */
  groups: PickerGroup<T>[]
  itemKey: (item: T) => string
  renderItem: (item: T) => ReactNode
  searchPlaceholder: string
  /** Text of a row that every typed word must be in; without it the caller filters `groups` by `query`. */
  searchText?: (item: T) => string
  query?: string
  onQueryChange?: (query: string) => void
  /** Row between the search field and the list. */
  header?: ReactNode
  emptyText?: string
  /** The highlighted row in a window over the dimmed page, null for no window. `neighbours` are the rows directly above and below. */
  renderPreview?: (item: T, neighbours: T[]) => ReactNode
  /** Width over height of the preview, by default that of the app window. */
  previewAspect?: number
  /** The preview holds `PreviewControls`: assistive technology sees it. */
  previewHasControls?: boolean
  /** Shown in place of a list without rows. */
  failure?: ReactNode
  /** Control at the end of the search row. */
  searchAction?: (close: () => void) => ReactNode
  /** Row highlighted on opening, the first by default. */
  initialKey?: string
  /** Handles a key before the list does; true keeps it from the list. */
  onKeyDown?: (event: KeyboardEvent<HTMLInputElement>, item: T | undefined, list: PickerKeyContext) => boolean
  /** Returning false keeps the picker open. */
  onPick: (item: T) => boolean
  /** Name under which openings and searches are recorded. */
  kind?: PickerKind
  rowState?: PickerRowState
}

const PreviewReportContext = createContext<() => void>(() => {})

/** Tell the picker around a preview that loads by itself that the preview shows its content. */
export function useReportPreview(hasContent: boolean): void {
  const report = useContext(PreviewReportContext)
  useEffect(() => { if (hasContent) report() }, [hasContent, report])
}

function isSearchKind(kind: PickerKind): kind is SearchKind {
  return kind !== "tabs" && kind !== "visuals" && kind !== "other"
}

/**
 * Record a picker's opening until its rows and preview show, and each search until its results show.
 * An empty list and a failed search are not recorded. `onQueryTyped` takes every change of the search field.
 */
function usePickerRecords({ kind, isOpen, query, rowState, rowCount, hasPreview }: {
  kind: PickerKind
  isOpen: boolean
  query: string
  rowState: PickerRowState
  rowCount: number
  /** The highlighted row shows a preview. */
  hasPreview: boolean
}) {
  const opening = `picker_${kind}` as const
  const search = isSearchKind(kind) ? `search_${kind}` as const : null

  // A layout effect runs while the opening press is still handled, so the record starts at that press
  useLayoutEffect(() => {
    if (!isOpen) return
    startInteraction(opening)
    return () => {
      cancelInteraction(opening)
      if (search) cancelInteraction(search)
    }
  }, [isOpen, opening, search])

  const hasRows = rowCount > 0
  const markShown = useEffectEvent(() => {
    interactionPainted(opening, "shown", { count: rowCount })
    if (!hasPreview) endInteraction(opening)
  })
  useEffect(() => { if (hasRows) markShown() }, [hasRows])
  const isEmpty = !hasRows && (rowState === "complete" || rowState === "failed")
  useEffect(() => { if (isEmpty) cancelInteraction(opening) }, [isEmpty, opening])
  // Marked here: a preview's own effects run before this picker's, and `preview` ends the opening, so it must follow `shown`
  const [hasPreviewContent, setHasPreviewContent] = useState(false)
  const reportPreview = useCallback(() => setHasPreviewContent(true), [])
  useEffect(() => { if (hasPreviewContent) interactionPainted(opening, "preview") }, [hasPreviewContent, opening])

  const finishSearch = useEffectEvent(() => {
    if (!search || !query.trim()) return
    if (rowState === "failed") cancelInteraction(search)
    else interactionPainted(search, "results", { key: query, count: rowCount })
  })
  useEffect(() => { if (rowState !== "loading") finishSearch() }, [query, rowState])

  const onQueryTyped = (typed: string) => {
    if (!search) return
    if (typed.trim()) startInteraction(search, { key: typed })
    else cancelInteraction(search)
  }
  return { onQueryTyped, reportPreview }
}

/** The shown rows of a picker for a key handler: their `keys` in order. */
export interface PickerKeyContext { keys: string[]; highlight: (key: string) => void }

/** A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row. */
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean {
  const input = event.currentTarget
  const caretAtEnd = input.selectionStart === input.value.length && input.selectionEnd === input.value.length
  return event.key === "Delete" && caretAtEnd && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey
}

/** The row after `key`, for the last one the row before it: where the highlight goes once `key`'s row is removed. */
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined {
  const index = list.keys.indexOf(key)
  return list.keys[index + 1] ?? list.keys[index - 1]
}

const PICKER_MARGIN = 24
const PICKER_GAP = 12
/** Kept free above the preview for the page's top bar. */
const TOP_CLEARANCE_PX = 44
const FINDER_WIDTH = 300
/** The preview's height as a share of the largest that fits, so the page behind stays visible around it. */
const PREVIEW_SHARE = 0.8
const FINDER_CARD_CLASS = cn("fixed flex flex-col overflow-hidden", SIDEBAR_CARD_CLASS)

function listPanelClass(hasPreview: boolean): string {
  return hasPreview ? FINDER_CARD_CLASS : FLOATING_PANEL_CLASS
}

export interface Box { left: number; top: number; width: number; height: number }

/** Where a picker with a preview goes: the preview of `aspect` centered in the window, the finder left of it and as tall. */
export function pickerLayout(viewport: { width: number; height: number }, aspect: number): { preview: Box; finder: Box } {
  const vertical = TOP_CLEARANCE_PX + PICKER_MARGIN / 2
  const side = FINDER_WIDTH + PICKER_GAP + PICKER_MARGIN
  const width = Math.max(0, Math.min(viewport.width - 2 * side, (viewport.height - 2 * vertical) * aspect * PREVIEW_SHARE))
  const height = width / aspect
  const left = (viewport.width - width) / 2
  const top = (viewport.height - height) / 2
  return {
    preview: { left, top, width, height },
    finder: { left: left - PICKER_GAP - FINDER_WIDTH, top, width: FINDER_WIDTH, height },
  }
}

function isInside(box: Box, x: number, y: number): boolean {
  return x >= box.left && x <= box.left + box.width && y >= box.top && y <= box.top + box.height
}

/** `root` or its first descendant that scrolls vertically, in document order. */
function firstScrollable(root: HTMLElement | null): HTMLElement | null {
  if (!root) return null
  const scrolls = (element: HTMLElement) => element.scrollHeight > element.clientHeight && /auto|scroll/.test(getComputedStyle(element).overflowY)
  return [root, ...root.querySelectorAll<HTMLElement>("*")].find(scrolls) ?? null
}

/** The clickable part of a picker's preview: a press on it keeps the picker open and its search focused. */
export function PreviewControls({ children }: { children: ReactNode }) {
  return <div className="pointer-events-auto" onClick={(event) => event.stopPropagation()}
    onMouseDown={(event) => { event.preventDefault(); event.stopPropagation() }}>{children}</div>
}

/** The dimmed page with the preview window, `finder` placed beside it. A click on the page runs `onClose`, a wheel over the window scrolls the preview. */
function PickerPreview({ finder, aspect, hasControls, onClose, children }: { finder: HTMLElement | null; aspect: number; hasControls?: boolean; onClose: () => void; children: ReactNode }) {
  const [box, setBox] = useState<Box | null>(null)
  useLayoutEffect(() => {
    const place = () => {
      const layout = pickerLayout({ width: window.innerWidth, height: window.innerHeight }, aspect)
      setBox(layout.preview)
      if (!finder) return
      const { left, top, width, height } = layout.finder
      Object.assign(finder.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px` })
    }
    place()
    window.addEventListener("resize", place)
    return () => window.removeEventListener("resize", place)
  }, [aspect, finder])
  // The window lets the pointer through to the dimmed page, so the wheel never reaches its content
  const content = useRef<HTMLDivElement>(null)
  useEventListener("window", "wheel", (event) => {
    if (!box || finder?.contains(event.target as Node) || !isInside(box, event.clientX, event.clientY)) return
    const scrollable = firstScrollable(content.current)
    if (scrollable) scrollForReader(scrollable, { top: event.deltaY, left: event.deltaX })
  }, { passive: true })
  const shown = children !== null && children !== undefined && children !== false
  // Instant: a picker is opened by key many times an hour, so a fade is only a wait
  return createPortal(<ModalBackdrop isInstant onClose={onClose} className="z-[var(--z-picker)] bg-paper/50 backdrop-blur-[14px]">
    {shown && box && <FloatingPanel isInstant data-picker-preview aria-hidden={!hasControls} className="pointer-events-none fixed"
      style={{ left: box.left, top: box.top, width: box.width, height: box.height, borderRadius: PICKER_PANEL_RADIUS_PX }}>
      <AmbientCopy left={box.left} top={box.top} />
      <div ref={content} className="contents">{children}</div>
    </FloatingPanel>}
  </ModalBackdrop>, document.body)
}

/**
 * The search field, list and preview of an open picker; mounted anew it starts unfiltered.
 * The search field holds the focus while arrows, Home, End and the pointer move the highlight; Enter or a click picks.
 */
function PickerList<T>({
  label, groups, itemKey, renderItem, searchPlaceholder, searchText, query: controlledQuery, onQueryChange, header, emptyText = "Nothing to select",
  renderPreview, previewAspect, previewHasControls, failure, searchAction, initialKey, onKeyDown, onPick, kind = "other", rowState = "unknown", close,
}: PickerListProps<T> & { close: () => void }) {
  // A closed list fades out in place: unreachable meanwhile, its preview and dimmed page gone at once
  const present = useIsPresent()
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
  const [ownQuery, setOwnQuery] = useState("")
  const query = controlledQuery ?? ownQuery
  // The list's height when filtering starts, kept while it is open so neither jumps as rows come and go
  const [listHeight, setListHeight] = useState<number | null>(null)
  const [root, setRoot] = useState<HTMLDivElement | null>(null)
  const listRef = useRef<HTMLElement>(null)
  // Set by a key or filter change that moved the highlight, so only those scroll the list
  const revealHighlight = useRef(false)
  // Scrolling the list under a resting pointer must not move the highlight, only a real pointer move does
  const lastPointer = useRef("")
  const baseId = useId()

  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const matches = (item: T) => {
    const text = searchText!(item).toLowerCase()
    return words.every((word) => text.includes(word))
  }
  const shownGroups = searchText && words.length > 0 ? groups.map((group) => ({ ...group, items: group.items.filter(matches) })) : groups
  const shownItems = shownGroups.flatMap((group) => group.items)
  const shownKeys = shownItems.map(itemKey)
  const indexOfKey = new Map(shownKeys.map((key, index) => [key, index]))
  const rowId = (key: string) => `${baseId}-row-${indexOfKey.get(key)}`
  // The row moved to last while it is shown, else `initialKey` while nothing is typed, else the first
  const restingKey = initialKey !== undefined && words.length === 0 && shownKeys.includes(initialKey) ? initialKey : shownKeys[0] ?? null
  const activeKey = highlightedKey !== null && shownKeys.includes(highlightedKey) ? highlightedKey : restingKey
  const activeItem = shownItems.find((item) => itemKey(item) === activeKey)
  const activeIndex = activeKey === null ? -1 : shownKeys.indexOf(activeKey)
  const neighbours = [shownItems[activeIndex - 1], shownItems[activeIndex + 1]].filter((item) => item !== undefined)
  const pick = (item: T) => { if (onPick(item)) close() }
  const preview = activeItem !== undefined ? renderPreview?.(activeItem, neighbours) : null
  const { onQueryTyped, reportPreview } = usePickerRecords({
    kind, isOpen: present, query, rowState, rowCount: shownItems.length, hasPreview: Boolean(preview),
  })

  useLayoutEffect(() => {
    if (!revealHighlight.current) return
    revealHighlight.current = false
    root?.querySelector<HTMLElement>("[data-highlighted]")?.scrollIntoView?.({ block: "nearest" })
  }, [activeKey, query, root])

  const onSearchKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return
    if (onKeyDown?.(event, activeItem, { keys: shownKeys, highlight: setHighlightedKey })) {
      revealHighlight.current = true
      return
    }
    if (event.key === "Enter") {
      if (activeItem === undefined) return
      event.preventDefault()
      pick(activeItem)
      return
    }
    const count = shownKeys.length
    const index = activeKey === null ? 0 : shownKeys.indexOf(activeKey)
    const next = event.key === "ArrowDown" ? (index + 1) % count
      : event.key === "ArrowUp" ? (index - 1 + count) % count
      : event.key === "Home" ? 0
      : event.key === "End" ? count - 1
      : null
    if (next === null || count === 0) return
    event.preventDefault()
    if (shownKeys[next] === activeKey) return
    revealHighlight.current = true
    setHighlightedKey(shownKeys[next])
  }

  const onSearchChange = (value: string) => {
    if (listHeight === null) {
      setListHeight(listRef.current?.offsetHeight ?? null)
    }
    onQueryTyped(value)
    if (onQueryChange) onQueryChange(value)
    else setOwnQuery(value)
    setHighlightedKey(null)
    revealHighlight.current = true
  }

  const itemRow = (item: T) => {
    const key = itemKey(item)
    const isHighlighted = key === activeKey
    return <div
      key={key}
      id={rowId(key)}
      role="option"
      aria-selected={isHighlighted}
      onClick={() => pick(item)}
      // The search field keeps focus while the pointer picks
      onMouseDown={(event) => event.preventDefault()}
      onMouseMove={(event) => {
        const at = `${event.clientX},${event.clientY}`
        if (at === lastPointer.current) return
        lastPointer.current = at
        setHighlightedKey(key)
      }}
      data-highlighted={isHighlighted || undefined}
      className={cn(
        // A long list lays out and paints only the rows in view
        "[content-visibility:auto] [contain-intrinsic-size:auto_2.25rem]",
        "group flex w-full cursor-default items-center gap-2 rounded-md px-2 py-1 text-left text-xs transition-colors",
        isHighlighted ? "bg-surface-elevated text-ink" : "text-ink-muted",
      )}
    >{renderItem(item)}</div>
  }

  const listId = `${baseId}-list`
  const lockedHeight = listHeight !== null ? { minHeight: listHeight } : undefined
  const list = shownItems.length > 0
    ? <div
      ref={(element) => { listRef.current = element }}
      id={listId}
      role="listbox"
      aria-label={label}
      style={lockedHeight}
      className={renderPreview ? "p-1" : "max-h-[60vh] min-h-0 overflow-y-auto p-1"}
    >{shownGroups.map((group, index) => group.items.length > 0 && <div key={group.key} role="group" aria-labelledby={group.label ? `${baseId}-${index}` : undefined}>
      {group.label && <p id={`${baseId}-${index}`} className="px-2 pb-0.5 pt-1.5 text-[10px] font-medium text-ink-subtle">{group.label}</p>}
      {group.items.map(itemRow)}
    </div>)}</div>
    : failure || <p ref={(element) => { listRef.current = element }} style={lockedHeight} className="px-3 py-3 text-xs text-ink-subtle">{words.length > 0 ? "No match" : emptyText}</p>

  return <div ref={setRoot} inert={!present} aria-hidden={!present || undefined} className="flex min-h-0 flex-1 flex-col">
    <div className="flex items-center gap-2 border-b border-divider px-3">
      <Search className={"h-3.5 w-3.5 shrink-0 text-ink-faint"} />
      <input
        autoFocus
        role="combobox"
        aria-label={searchPlaceholder}
        aria-expanded={shownItems.length > 0}
        aria-controls={shownItems.length > 0 ? listId : undefined}
        aria-activedescendant={activeKey !== null ? rowId(activeKey) : undefined}
        aria-autocomplete="list"
        placeholder={searchPlaceholder}
        value={query}
        onChange={(event) => onSearchChange(event.target.value)}
        onKeyDown={onSearchKeyDown}
        spellCheck={false}
        autoComplete="off"
        className="h-9 min-w-0 flex-1 bg-transparent text-xs text-ink outline-none placeholder:text-ink-faint"
      />
      {searchAction?.(close)}
    </div>
    {header && <div className="flex min-w-0 items-center gap-1.5 border-b border-divider px-3 py-1.5 text-[10px] text-ink-faint">{header}</div>}
    {renderPreview && shownItems.length > 0 ? <SidePanelScroll hasTopLine={false}>{list}</SidePanelScroll> : list}
    {renderPreview && present && <PreviewReportContext.Provider value={reportPreview}>
      <PickerPreview finder={root?.parentElement ?? null} aspect={previewAspect ?? window.innerWidth / window.innerHeight} hasControls={previewHasControls} onClose={close}>
        {preview}
      </PickerPreview>
    </PreviewReportContext.Provider>}
  </div>
}

/** Picker behind a pill trigger: the list opens at the trigger, with a preview beside that. */
export function CommandPicker<T>({ triggerLabel, triggerContent, triggerClassName, disabled, placement = "above", panelClassName, popover: controlledPopover, ...list }: PickerListProps<T> & {
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  disabled?: boolean
  placement?: "above" | "below"
  panelClassName?: string
  /** Set when the caller opens the picker itself, e.g. from a shortcut. */
  popover?: PillPopoverState
}) {
  const ownPopover = usePillPopover()
  const popover = controlledPopover ?? ownPopover
  // The list lies in a portal, outside the tab: it does not go to the background with it
  const tabActive = useTabActive()
  const { open, close } = popover
  useEffect(() => { if (!tabActive && open) close() }, [tabActive, open, close])
  return <PillPopover
    popover={popover}
    triggerLabel={triggerLabel}
    triggerContent={triggerContent}
    triggerClassName={triggerClassName}
    disabled={disabled}
    label={list.label}
    placement={placement}
    portal={list.renderPreview ? "docked" : "trigger"}
    panelClassName={cn(listPanelClass(Boolean(list.renderPreview)), panelClassName)}
  >
    {/* PillPopover mounts its panel only while open, its exit animation keeps the last list */}
    <PickerList {...list} close={popover.close} />
  </PillPopover>
}

/**
 * Filter of a picker that Tab / Shift+Tab cycles through "All", `projects` and `extras`, views that are no project.
 *
 * - `active`: the chosen project or extra, null for All
 * - `bar`: for the picker's `header`, null while there is nothing to choose
 * - `onKeyDown`: call it first in the picker's `onKeyDown`, true when it took the key
 */
export function useProjectFilter(projects: readonly string[], extras: readonly string[] = []) {
  const [selected, setSelected] = useState<string | null>(null)
  const stops = [null, ...projects, ...extras]
  const active = selected !== null && stops.includes(selected) ? selected : null
  const barRef = useRef<HTMLSpanElement>(null)
  const shown = projects.length > 1 || extras.length > 0
  useLayoutEffect(() => {
    const bar = barRef.current
    const chip = bar?.querySelector<HTMLElement>("[data-active]")
    if (bar && chip && typeof bar.scrollTo === "function") bar.scrollTo({ left: chip.offsetLeft - (bar.clientWidth - chip.offsetWidth) / 2, behavior: "smooth" })
  }, [active, shown])
  const onKeyDown = (event: KeyboardEvent): boolean => {
    if (event.key !== "Tab" || event.ctrlKey || event.altKey || event.metaKey) return false
    event.preventDefault()
    setSelected(stops[(stops.indexOf(active) + (event.shiftKey ? -1 : 1) + stops.length) % stops.length])
    return true
  }
  const bar = shown
    ? <span ref={barRef} className="relative flex min-w-0 gap-2 overflow-hidden whitespace-nowrap" title="Tab / Shift+Tab switches project">
      {stops.map((name) => <span key={name ?? "all"} data-active={name === active || undefined} className={cn(name === active && "text-ink")}>{name ?? "All"}</span>)}
    </span>
    : null
  return { active, bar, onKeyDown, reset: () => setSelected(null) }
}

/**
 * Open state of a `FloatingPicker` that Alt+`key` toggles in the active tab, except from a terminal.
 * Another tab coming to the front closes it.
 */
export function useAltKeyPicker(key: string, enabled = true): { open: boolean; show: () => void; close: () => void } {
  const tabActive = useTabActive()
  const tabId = useTabId()
  const [open, setOpen] = useState(false)
  const show = useCallback(() => setOpen(true), [])
  const close = useCallback(() => setOpen(false), [])
  useEventListener("window", "keydown", (event) => {
    if (!isAltOnly(event) || event.key.toLowerCase() !== key || isTerminalKeyEvent(event)) return
    event.preventDefault()
    setOpen((current) => !current)
  }, { active: tabActive && enabled, capture: true })
  useResetOnChange(tabActive && tabId, close)
  return { open: open && tabActive, show, close }
}

/** Picker without a trigger, open while mounted: the list docks under the top bar's left end, or beside its preview. */
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string }) {
  const panelRef = useRef<HTMLDivElement>(null)
  useEscapeLayer(onClose)
  useOutsidePress(panelRef, onClose)
  return createPortal(<div ref={panelRef} role="dialog" data-floating-picker aria-label={list.label}
    className={cn("z-[var(--z-picker-list)] w-80", !list.renderPreview && "fixed left-3 top-12", listPanelClass(Boolean(list.renderPreview)), panelClassName)}>
    <PickerList {...list} close={onClose} />
  </div>, document.body)
}
