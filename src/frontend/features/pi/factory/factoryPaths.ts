// The `path` of a factory entry's page: which record or node, of which repository, and the thread it is changed from.
// The thread is in the path: a page left open must not change plans as the session of whatever thread is in front.
import type { BrainstormRef } from "@/lib/domain/brainstorm"

export interface FactoryItem {
  brainstormRef: BrainstormRef
  /** Null for a chat that was not started yet. */
  threadId: string | null
  /** The id of a plan, idea, goal, wave or task. */
  itemId: string
}

export const itemPath = ({ brainstormRef: { repo, store }, threadId, itemId }: FactoryItem): string =>
  JSON.stringify([repo, store, threadId, itemId])

/** A path of before a goal had its own page named the goal as the part of its plan that showed. */
const WHOLE_PLAN = "overview"

export function parseItemPath(path: string): FactoryItem {
  const [repo, store, threadId, documentId, part = WHOLE_PLAN] = JSON.parse(path) as [string, string, string | null, string, string?]
  return { brainstormRef: { repo, store }, threadId, itemId: part === WHOLE_PLAN ? documentId : part }
}
