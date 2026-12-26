// One tab of the store window: search row, list of entries and the selected entry's `Detail`.
// - Holds the tab's text, filter, sort and selection, so the window keeps it mounted while another tab shows
// - No `ink-faint` text: it is unreadable on the window's glass in the light theme
// - The list is one stop in the Tab order: arrows, Home and End move the selection, ArrowDown in the search field enters it
"use client"

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type Ref } from "react"
import { Check, CircleArrowUp, Search } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { Skeleton } from "@/components/ui/Skeleton"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { cn } from "@/lib/utils"
import type { StoreEntry, StoreTab } from "./defineStoreTab"
import { compactNumber } from "./StoreDetail"
import { useCatalogue } from "./useCatalogue"

const SEARCH_DELAY_MS = 250
const SKELETON_ROW_COUNT = 8
const FILTER_CLASS = "w-52 shrink-0"
const SORT_CLASS = "w-40 shrink-0"
const LIST_NOTE_CLASS = "shrink-0 break-words border-b border-divider/50 px-4 py-2 text-[11px] text-ink-muted"
const QUIET_BUTTON_CLASS = "rounded-md px-2 py-1.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-60"

/** `autoFocus` puts the focus into the search field as the tab first shows. */
export function StoreTabView({ tab, autoFocus }: { tab: StoreTab; autoFocus: boolean }) {
  const { sorts, filters, Detail, Action } = tab
  const [input, setInput] = useState({ text: "", filter: filters?.[0]?.value })
  const settled = useDebouncedValue(input, SEARCH_DELAY_MS)
  const { catalogue, isUpdating, refresh, loadMore } = useCatalogue(tab.search, settled.text.trim(), settled.filter)
  const [sortValue, setSortValue] = useState(sorts?.[0]?.value)
  const [pickedId, setPickedId] = useState<string | null>(null)
  const listRef = useRef<HTMLDivElement>(null)

  const entries = catalogue?.entries
  const compare = sorts?.find((sort) => sort.value === sortValue)?.compare
  const shown = useMemo(() => entries && compare ? [...entries].sort(compare) : entries ?? [], [entries, compare])
  const selected = shown.find((entry) => entry.id === pickedId) ?? shown.at(0)
  const filterNote = filters?.find((filter) => filter.value === input.filter)?.note

  const selectedId = useRef<string | undefined>(undefined)
  useEffect(() => { selectedId.current = selected?.id }, [selected?.id])
  const onChanged = useCallback(() => {
    // An entry selected only for being the first stays selected when the repeated search moves it
    if (selectedId.current !== undefined) setPickedId(selectedId.current)
    refresh()
  }, [refresh])

  const enterList = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "ArrowDown" || event.nativeEvent.isComposing) return
    event.preventDefault()
    listRef.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.focus()
  }

  return (
    <>
      <div className="flex shrink-0 items-center gap-2 border-b border-divider/50 px-4 py-2">
        <Search className="h-3.5 w-3.5 shrink-0 text-ink-subtle" aria-hidden="true" />
        <input
          autoFocus={autoFocus}
          value={input.text}
          onChange={(event) => setInput({ ...input, text: event.target.value })}
          onKeyDown={enterList}
          aria-label={`Search ${tab.label}`}
          placeholder={`Search ${tab.label}`}
          spellCheck={false}
          autoComplete="off"
          className="h-8.5 min-w-0 flex-1 bg-transparent text-xs text-ink outline-none placeholder:text-ink-subtle"
        />
        {catalogue?.total !== undefined && <span className="shrink-0 text-[11px] tabular-nums text-ink-subtle">{compactNumber(catalogue.total)}</span>}
        {Action && <Action onChanged={onChanged} />}
        {filters && input.filter !== undefined && <div className={FILTER_CLASS}>
          <StyledSelect quiet ariaLabel="Filter" options={[...filters]} value={input.filter} onChange={(filter) => setInput({ ...input, filter })} />
        </div>}
        {sorts && sortValue !== undefined && <div className={SORT_CLASS}>
          <StyledSelect quiet ariaLabel="Sort" options={[...sorts]} value={sortValue} onChange={setSortValue} />
        </div>}
      </div>

      <div className="flex min-h-0 flex-1">
        <div className="flex w-88 shrink-0 flex-col">
          {filterNote && <p className={LIST_NOTE_CLASS}>{filterNote}</p>}
          {catalogue?.notice && <p role="status" className={LIST_NOTE_CLASS}>{catalogue.notice}</p>}
          {catalogue?.error && <div className="flex shrink-0 items-start gap-2 py-2 pl-4 pr-2">
            <ErrorText className="min-w-0 flex-1 break-words py-1.5">{catalogue.error}</ErrorText>
            <button type="button" onClick={refresh} disabled={isUpdating} className={QUIET_BUTTON_CLASS}>Try again</button>
          </div>}
          <div className="min-h-0 flex-1 overflow-y-auto p-2">
            {!catalogue && <LoadingRows />}
            {catalogue && !catalogue.error && shown.length === 0 && <p className="py-12 text-center text-xs text-ink-muted">Nothing found</p>}
            {shown.length > 0 && <EntryList ref={listRef} label={tab.label} entries={shown} selectedId={selected?.id} onSelect={setPickedId} />}
            {catalogue?.hasMore && <button type="button" onClick={loadMore} disabled={isUpdating} className={cn(QUIET_BUTTON_CLASS, "mt-1 w-full")}>
              {isUpdating ? "Loading…" : "Load more"}
            </button>}
          </div>
        </div>
        <div key={selected?.id} className="mb-2 mr-2 mt-2 min-w-0 flex-1 overflow-y-auto rounded-lg bg-surface">
          {selected && <Detail entry={selected} onChanged={onChanged} />}
        </div>
      </div>
    </>
  )
}

function LoadingRows() {
  return (
    <div role="status" aria-label="Loading" className="flex flex-col gap-2 p-1">
      {Array.from({ length: SKELETON_ROW_COUNT }, (_, index) => <Skeleton key={index} className="h-11 rounded-md" />)}
    </div>
  )
}

function EntryList({ ref, label, entries, selectedId, onSelect }: {
  ref: Ref<HTMLDivElement>
  label: string
  entries: StoreEntry[]
  selectedId: string | undefined
  onSelect: (id: string) => void
}) {
  const moveSelection = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = entries.findIndex((entry) => entry.id === selectedId)
    const last = entries.length - 1
    const targets: Record<string, number> = { ArrowDown: Math.min(index + 1, last), ArrowUp: Math.max(index - 1, 0), Home: 0, End: last }
    const target = targets[event.key]
    if (target === undefined) return
    event.preventDefault()
    onSelect(entries[target].id)
    event.currentTarget.querySelectorAll<HTMLElement>('[role="option"]')[target].focus()
  }

  return (
    <div ref={ref} role="listbox" aria-label={label} onKeyDown={moveSelection} className="flex flex-col gap-0.5">
      {entries.map((entry) => {
        const isSelected = entry.id === selectedId
        return (
          <button
            key={entry.id}
            type="button"
            role="option"
            aria-selected={isSelected}
            tabIndex={isSelected ? 0 : -1}
            onClick={() => onSelect(entry.id)}
            className={cn(
              "flex w-full flex-col gap-0.5 rounded-md px-2 py-1.5 text-left text-xs transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted",
              isSelected ? "bg-surface-elevated" : "hover:bg-hover",
            )}
          >
            <span className="flex w-full items-center gap-2">
              <span className="min-w-0 flex-1 truncate font-medium text-ink">{entry.name}</span>
              {entry.state === "installed" && <Check role="img" aria-label="Installed" className="h-3 w-3 shrink-0 text-ink-muted" />}
              {entry.state === "update_available" && <CircleArrowUp role="img" aria-label="Update available" className="h-3 w-3 shrink-0 text-ink-muted" />}
              {entry.meta && <span className="shrink-0 text-[11px] tabular-nums text-ink-subtle">{entry.meta}</span>}
            </span>
            {entry.description && <span className="line-clamp-2 text-[11px] text-ink-muted">{entry.description}</span>}
            {entry.source && <span className="w-full truncate text-[11px] text-ink-subtle">{entry.source}</span>}
          </button>
        )
      })}
    </div>
  )
}
