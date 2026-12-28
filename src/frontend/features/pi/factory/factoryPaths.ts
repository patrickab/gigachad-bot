// The `path` of a factory entry's page: which record or node, of which repository, and the thread it is changed and discussed from.
// - The thread is part of it, not the one in front: a page left open in a window must not change plans as another thread's session
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { OVERVIEW_TAB, type DocumentTab, type DocumentTarget, type DocumentView } from "@/features/factory/panel/brainstormDocument"

export interface FactoryItem {
  brainstormRef: BrainstormRef
  /** Null for a chat that was not started yet. */
  threadId: string | null
  /** A record or node, or `ALL_PLANS`. */
  itemId: string
  tab: DocumentTab
  view: DocumentView
}

/** The `itemId` of the graph of all plans. */
export const ALL_PLANS = "all-plans"

export const itemPath = ({ brainstormRef: { repo, store }, threadId }: Pick<FactoryItem, "brainstormRef" | "threadId">, { documentId, tab, view }: DocumentTarget): string =>
  JSON.stringify([repo, store, threadId, documentId, tab, ...(view === "work" ? [view] : [])])

/** What stays the same while the page of an entry shows another part of it. */
export const itemKey = (item: FactoryItem): string => itemPath(item, { documentId: item.itemId, tab: OVERVIEW_TAB })

export function parseItemPath(path: string): FactoryItem {
  const [repo, store, threadId, itemId, tab, view] = JSON.parse(path) as [string, string, string | null, string, DocumentTab | undefined, DocumentView | undefined]
  return { brainstormRef: { repo, store }, threadId, itemId, tab: tab ?? OVERVIEW_TAB, view: view ?? "details" }
}

/** The record or node a page is about: the part of a plan it shows, else the entry itself. */
export const shownItemId = ({ itemId, tab }: FactoryItem): string => tab === OVERVIEW_TAB ? itemId : tab
