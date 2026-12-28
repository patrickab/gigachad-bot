// The list-and-preview picker behind every finder of the app, with its project filter and Alt+key open state.
// - The preview lets the pointer through and is hidden from assistive technology, unless it holds `PreviewControls`
// - Records each opening and search (`@/lib/perf`) by the picker's `kind`: a preview that loads by itself calls `useReportPreview`
"use client"

import { Search } from "lucide-react"
import {
  createContext, useCallback, useContext, useEffect, useEffectEvent, useId, useLayoutEffect, useRef, useState,
  type CSSProperties, type KeyboardEvent, type ReactNode,
} from "react"
import { createPortal } from "react-dom"
import { useIsPresent } from "framer-motion"
import { useTabActive, useTabId } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { cancelInteraction, interactionPainted, startInteraction, type PickerKind, type SearchKind } from "@/lib/perf"
import { cn, isAltOnly, isTerminalKeyEvent } from "@/lib/utils"
import { FLOATING_PANEL_CLASS, FloatingPanel } from "./FloatingWindow"
import { ModalBackdrop } from "./ModalBackdrop"
import { AmbientCopy } from "./AmbientCopy"
import { SIDEBAR_CARD_CLASS, SidePanelScroll } from "./SidePanel"
import { PillPopover, usePillPopover, type PillPopoverState } from "./PillPopover"

/** Look of the list and the preview window alike: the floating window's panel. */
const PICKER_PANEL_CLASS = FLOATING_PANEL_CLASS
/** Corner radius of `PICKER_PANEL_CLASS` (rounded-2xl), a tab previewed in the window is clipped to it. */
export const PICKER_PANEL_RADIUS_PX = 16

/** Headed section of a picker list, `label` omitted for a list without headings. */
export interface PickerGroup<T> { key: string; label?: string; items: T[] }

/**
 * List and preview of every picker: a search field over one list of headed groups, the highlighted row's preview in a floating window.
 *
 * The search field takes focus as the list opens and keeps it. One row is always highlighted, `initialKey` or the first on open,
 * the first on every filter change. ArrowDown/ArrowUp move it across groups, wrapping, Home/End jump to the ends, the pointer
 * moves it too, Enter or a click picks it.
 *
 * Attributes
 * ----------
 * label : string
 *     Accessible name of the list.
 * groups : PickerGroup<T>[]
 *     Sections of the list, in order. Groups without a shown item hide.
 * searchPlaceholder : string
 *     Placeholder and accessible name of the search field.
 * searchText : ((item: T) => string) | undefined
 *     Set -> rows show while every word typed is in it.
 *     Unset -> `groups` are already filtered by the caller, who owns the search through `query` and `onQueryChange`.
 * header : ReactNode | undefined
 *     Row between the search field and the list, e.g. the folder shown.
 * renderPreview : ((item: T, neighbours: T[]) => ReactNode) | undefined
 *     Set -> the page dims while the list is open and the highlighted row shows in a floating window at `previewAspect`.
 *     The list becomes a sidebar-shaped floating card left of the window, as tall as it. Returning null shows no window.
 *     `neighbours` are the shown rows directly above and below `item`.
 * previewHasControls : boolean | undefined
 *     Set -> the preview holds `PreviewControls`, so it is not hidden from assistive technology.
 * failure : ReactNode | undefined
 *     Set -> shown in place of a list without rows, e.g. why it could not be loaded.
 * previewAspect : number | undefined
 *     Width over height of the preview window, the window's own by default: a tab or file previews as the page it opens.
 * searchAction : ((close: () => void) => ReactNode) | undefined
 *     Set -> a control at the end of the search row, e.g. a create button.
 * onKeyDown : ((event, item: T | undefined, list: PickerKeyContext) => boolean) | undefined
 *     Keys the list does not handle, with the highlighted item and the shown row keys in order. Returning true stops the list's own handling.
 * onPick : (item: T) => boolean
 *     Runs the picked item, returning false keeps the list open, e.g. a folder that opened inside it.
 * kind : PickerKind | undefined
 *     Name under which openings and searches are recorded, "other" by default.
 * isLoading : boolean | undefined
 *     true -> rows of the query are still being read, so there are no search results yet.
 *     false -> a list without rows is empty, its opening is not recorded.
 *     undefined -> unknown, rows may still arrive.
 * hasSearchFailed : boolean | undefined
 *     true -> the query's search failed, so it is not recorded.
 */
interface PickerListProps<T> {
  label: string
  groups: PickerGroup<T>[]
  itemKey: (item: T) => string
  renderItem: (item: T) => ReactNode
  searchPlaceholder: string
  searchText?: (item: T) => string
  query?: string
  onQueryChange?: (query: string) => void
  header?: ReactNode
  emptyText?: string
  renderPreview?: (item: T, neighbours: T[]) => ReactNode
  previewAspect?: number
  previewHasControls?: boolean
  failure?: ReactNode
  searchAction?: (close: () => void) => ReactNode
  initialKey?: string
  onKeyDown?: (event: KeyboardEvent<HTMLInputElement>, item: T | undefined, list: PickerKeyContext) => boolean
  onPick: (item: T) => boolean
  kind?: PickerKind
  isLoading?: boolean
  hasSearchFailed?: boolean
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

/** Cancel `name` once a step just marked is recorded: cancelling now would drop that step too. Returns what calls it off. */
function cancelAfterPaint(name: `picker_${PickerKind}`): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined
  const frame = requestAnimationFrame(() => { timer = setTimeout(() => cancelInteraction(name)) })
  return () => {
    cancelAnimationFrame(frame)
    clearTimeout(timer)
  }
}

/**
 * Record a picker's opening, from its mount to its rows, and each search, from the typed query to its results.
 * The preview is reported by `useReportPreview`. `onQueryTyped` takes every change of the search field.
 */
function usePickerRecords({ kind, isOpen, query, isLoading, hasSearchFailed, rowCount, hasPreview }: {
  kind: PickerKind
  isOpen: boolean
  query: string
  isLoading: boolean | undefined
  hasSearchFailed: boolean | undefined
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
    if (!hasPreview) return cancelAfterPaint(opening)
  })
  // Strict Mode starts the opening anew: the cancelling of the first one must not reach it
  useEffect(() => hasRows ? markShown() : undefined, [hasRows])
  const isEmpty = !hasRows && isLoading === false
  useEffect(() => { if (isEmpty) cancelInteraction(opening) }, [isEmpty, opening])
  // Marked here: a preview's own effects run before this picker's, and `preview` ends the opening, so it must follow `shown`
  const [hasPreviewContent, setHasPreviewContent] = useState(false)
  const reportPreview = useCallback(() => setHasPreviewContent(true), [])
  useEffect(() => { if (hasPreviewContent) interactionPainted(opening, "preview") }, [hasPreviewContent, opening])

  // Before the results are marked: a failed search has rows too, those the caller filters by itself
  useEffect(() => { if (search && hasSearchFailed) cancelInteraction(search) }, [search, hasSearchFailed])
  const markResults = useEffectEvent(() => {
    if (search && query.trim()) interactionPainted(search, "results", { key: query, count: rowCount })
  })
  useEffect(() => { if (!isLoading) markResults() }, [query, isLoading])

  const onQueryTyped = (typed: string) => {
    if (!search) return
    if (typed.trim()) startInteraction(search, { key: typed })
    else cancelInteraction(search)
  }
  return { onQueryTyped, reportPreview }
}

/** The shown rows of a picker for a key handler: `keys` in order, `highlight` moves the highlight to one of them. */
export interface PickerKeyContext { keys: string[]; highlight: (key: string) => void }

/** A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row. */
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean {
  const input = event.currentTarget
  const caretAtEnd = input.selectionStart === input.value.length && input.selectionEnd === input.value.length
  return event.key === "Delete" && caretAtEnd && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey
}

/** The row after `key` in `list`, the one before it at the end: where the highlight goes once `key`'s row is removed. */
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined {
  const index = list.keys.indexOf(key)
  return list.keys[index + 1] ?? list.keys[index - 1]
}

/** Margin of a picker's preview to the window edges, the gap between finder and preview. */
const PICKER_MARGIN = 24
const PICKER_GAP = 12
/** The top bar (h-11) stays clear of the preview. */
const TOP_BAR_PX = 44
/** Width of the finder card beside a preview. */
const FINDER_WIDTH = 300
/** The preview's height is this share of the largest that fits, so the page behind stays visible around it. */
const PREVIEW_SHARE = 0.8
/** The finder of a picker with a preview: a sidebar card floating beside the preview, placed by `PickerPreview`. */
const FINDER_CARD_CLASS = cn("fixed flex flex-col overflow-hidden", SIDEBAR_CARD_CLASS)

/** The list's panel: a sidebar card beside a preview, else a small floating window at its trigger. */
function listPanelClass(hasPreview: boolean): string {
  return hasPreview ? FINDER_CARD_CLASS : PICKER_PANEL_CLASS
}

export interface Box { left: number; top: number; width: number; height: number }

/**
 * Where a picker with a preview goes: the preview of `aspect` centered on the window, the finder card beside it on its left.
 *
 * - The preview is the box of `aspect` within symmetric margins that keep the top bar and the finder clear, its height scaled by `PREVIEW_SHARE`
 * - The finder is `FINDER_WIDTH` wide, `PICKER_GAP` left of the preview, as tall as it
 */
export function pickerLayout(viewport: { width: number; height: number }, aspect: number): { preview: Box; finder: Box } {
  const vertical = TOP_BAR_PX + PICKER_MARGIN / 2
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

/** The clickable part of a picker's preview, which lets the pointer through elsewhere: a press on it keeps the picker open and its search focused. */
export function PreviewControls({ children }: { children: ReactNode }) {
  return <div className="pointer-events-auto" onClick={(event) => event.stopPropagation()}
    onMouseDown={(event) => { event.preventDefault(); event.stopPropagation() }}>{children}</div>
}

/** The dimmed page and the floating preview window centered on it, the `finder` card placed left of it, the window backed by `AmbientCopy`, so no page content shows through it. A click on the dimmed page runs `onClose`. */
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
  // The window lets clicks through to the dimmed page, so a wheel over it scrolls its first scrollable content instead.
  // The content also gets the wheel event itself: a transcript holds its view at the end until it sees the reader's wheel.
  const content = useRef<HTMLDivElement>(null)
  useEventListener("window", "wheel", (event) => {
    if (!box || finder?.contains(event.target as Node) || !isInside(box, event.clientX, event.clientY)) return
    const scrollable = firstScrollable(content.current)
    if (!scrollable) return
    scrollable.dispatchEvent(new WheelEvent("wheel", { deltaX: event.deltaX, deltaY: event.deltaY, deltaMode: event.deltaMode }))
    scrollable.scrollBy({ top: event.deltaY, left: event.deltaX })
  }, { passive: true })
  const shown = children !== null && children !== undefined && children !== false
  // The page washes out in its own paper color and blurs, a modal's dark scrim would turn a light page grey.
  // Both appear at once: a picker is opened by key many times an hour, so a fade is only a wait
  return createPortal(<ModalBackdrop isInstant onClose={onClose} className="z-[var(--z-picker)] bg-paper/50 backdrop-blur-[14px]">
    {shown && box && <FloatingPanel isInstant data-picker-preview aria-hidden={!hasControls} className={cn(PICKER_PANEL_CLASS, "pointer-events-none fixed")}
      style={{ left: box.left, top: box.top, width: box.width, height: box.height } as CSSProperties}>
      <AmbientCopy left={box.left} top={box.top} />
      <div ref={content} className="contents">{children}</div>
    </FloatingPanel>}
  </ModalBackdrop>, document.body)
}

/** The search field, list and preview of an open picker, `close` ends it. Remounted per opening, so each starts unfiltered. */
function PickerList<T>({
  label, groups, itemKey, renderItem, searchPlaceholder, searchText, query: controlledQuery, onQueryChange, header, emptyText = "Nothing to select",
  renderPreview, previewAspect, previewHasControls, failure, searchAction, initialKey, onKeyDown, onPick, kind = "other", isLoading, hasSearchFailed, close,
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
    kind, isOpen: present, query, isLoading, hasSearchFailed, rowCount: shownItems.length, hasPreview: Boolean(preview),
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

/** Picker behind a pill trigger: the list opens at the trigger, the preview floats over the page. See `PickerList` for the rest. */
export function CommandPicker<T>({ triggerLabel, triggerContent, triggerClassName, disabled, placement = "above", panelClassName, popover: controlledPopover, ...list }: PickerListProps<T> & {
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  /** The trigger opens nothing. */
  disabled?: boolean
  placement?: "above" | "below"
  panelClassName?: string
  /** Set when the caller opens the picker itself, e.g. from a shortcut. */
  popover?: PillPopoverState
}) {
  const ownPopover = usePillPopover()
  const popover = controlledPopover ?? ownPopover
  // The list lies in a portal, outside the tab: a tab sent to the background takes its open list along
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
 * Project filter of a picker: "All", then `projects` in the order given (most recently used first), then `extras` (views that are no
 * project, e.g. an archive), Tab / Shift+Tab cycles it.
 *
 * - `active`: the chosen project or extra, null for All (also when the chosen one is gone)
 * - `bar`: the row to pass as the picker's `header`, its active entry kept centered; null while there is only one project and no extra
 * - `onKeyDown`: handles Tab / Shift+Tab, call it from the picker's `onKeyDown`
 * - `reset`: back to All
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
 * Open state of a `FloatingPicker`: Alt+`key` (only modifier, not from a terminal) toggles it in the active tab while `enabled`.
 * A tab sent to the background closes it, and so does another tab coming to the front of the app's chrome.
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
  // The list lies in a portal, a tab sent to the background takes its open list along
  useResetOnChange(tabActive && tabId, close)
  return { open: open && tabActive, show, close }
}

/** Picker opened without a trigger (a shortcut): the list docks under the top bar's left end, `onClose` ends it. See `PickerList`. */
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string }) {
  const panelRef = useRef<HTMLDivElement>(null)
  // Escape above every layer underneath, a press outside the list (the preview's dimmed page too) closes it
  useEscapeLayer(onClose)
  useOutsidePress(panelRef, onClose)
  return createPortal(<div ref={panelRef} role="dialog" data-floating-picker aria-label={list.label}
    className={cn("z-[var(--z-picker-list)] w-80", !list.renderPreview && "fixed left-3 top-12", listPanelClass(Boolean(list.renderPreview)), panelClassName)}>
    <PickerList {...list} close={onClose} />
  </div>, document.body)
}
