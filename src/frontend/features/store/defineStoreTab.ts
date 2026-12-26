// What a tab of the store window has to provide (contract store-window): a catalogue to search and a view of one entry.
// - The window hands `Detail` and `compare` the very objects `search` returned, so entries may carry fields of the tab's own
// - The window calls `search` again at any time: it must change nothing
import type { ComponentType } from "react"
import type { LucideIcon } from "lucide-react"

export interface StoreEntry {
  /** Unique within the tab. */
  id: string
  name: string
  description: string
  /** Where it comes from, shown in the list. */
  source: string | null
  /** One short figure, e.g. `12K/mo`. */
  meta?: string
  state: "available" | "installed" | "update_available"
}

export interface StoreRequest {
  /** Trimmed; empty for the whole catalogue. */
  query: string
  filter?: string
  cursor?: string
  signal: AbortSignal
}

export interface StorePage<Entry extends StoreEntry = StoreEntry> {
  entries: Entry[]
  /** Opaque to the window, null: no more. */
  nextCursor: string | null
  /** Only when meaningful. */
  total?: number
  /** One sentence shown above the list, e.g. that one of several sources could not be read. */
  notice?: string
}

export interface StoreOption {
  value: string
  label: string
}

export interface StoreSort<Entry extends StoreEntry = StoreEntry> extends StoreOption {
  /** As `Array.sort` takes it; absent: the order `search` answered, e.g. relevance. */
  compare?: (first: Entry, second: Entry) => number
}

export interface StoreFilter extends StoreOption {
  /** Shown while the filter is chosen, e.g. `Not curated`. */
  note?: string
}

export interface StoreTab<Entry extends StoreEntry = StoreEntry> {
  id: string
  label: string
  icon: LucideIcon
  /** Rejects with an `Error` whose message is shown. */
  search: (request: StoreRequest) => Promise<StorePage<Entry>>
  /** The first is the default; absent: no sort control. */
  sorts?: readonly StoreSort<Entry>[]
  /** The first is the default; absent: no filter control. */
  filters?: readonly StoreFilter[]
  /** The right side for the selected entry; calls `onChanged` after each install, update or removal. */
  Detail: ComponentType<{ entry: Entry; onChanged: () => void }>
  /** A control beside the search field. */
  Action?: ComponentType<{ onChanged: () => void }>
}

/** A tab whose entries have fields of their own, as an element of the window's list of tabs. */
export function defineStoreTab<Entry extends StoreEntry>(tab: StoreTab<Entry>): StoreTab {
  // Sound because `Detail` and `compare` only ever get entries this tab's own `search` returned
  return tab as unknown as StoreTab
}
