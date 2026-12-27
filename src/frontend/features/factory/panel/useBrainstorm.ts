// The brainstorm of a factory session, loading what hangs under an ended plan, and the owner's edits: add (e.g. the answer
// field's decision), edit and purge.
// Consumes `brainstorm.get` through `useFactoryRead` (contract factory-read-client) and the core's `brainstorm.call`
// (contract brainstorm-graph), provides `useBrainstorm`.
// - The answer is shared by every view of the repo and outlives them, so the purged ids do too: kept per view, a remounted
//   panel would show a purged item again from the held answer
import { useCallback, useMemo } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { useStore } from "@/hooks/useStore"
import { callFactory, factoryRead, FACTORY_VIEWS, onResourcesReset } from "@/lib/client"
import type { BrainstormRecordName } from "agent-factory/answers"
import {
  type Brainstorm, type BrainstormFields, type BrainstormItem, type BrainstormRef,
  type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import type { WorkGraph } from "agent-factory/answers"
import { createStore } from "@/lib/store"

export interface BrainstormData {
  /** Null until `brainstorm.get` answered, and for a null ref. */
  brainstorm: Brainstorm | null
  /** Why the last `brainstorm.get`, or the reload of changed parts of ended plans already loaded, failed; null once a read succeeds. */
  readError: string | null
  /** No session to change it as, e.g. in a chat not started yet: every add, edit and purge would be refused, so none is offered. */
  isReadOnly: boolean
  /** The repository has no brainstorm yet, which is no error. */
  isMissing: boolean
  /** `reason`: why, stored on the log line; sent only when not blank. */
  add<R extends EditableRecordKind>(record: R, data: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** `reason`: as for `add`. */
  edit<R extends BrainstormRecordName>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Delete: the item leaves `brainstorm` at once and returns if the call is refused. */
  purge(record: BrainstormRecordName, id: string): Promise<void>
  /**
   * Loads what hangs under the ended plan `planId`: then it is in `brainstorm` and `settledPlans` lacks it. Nothing for a plan
   * that is loaded, being loaded or not ended; rejects with the read's failure, and a later call tries again.
   */
  loadPlan(planId: string): Promise<void>
}

/** An item hidden from every answer; its repo tells it apart, as two repos' brainstorms number their items alike. */
interface PurgedItem { repo: string; id: string }

const NO_PURGED_ITEMS: readonly PurgedItem[] = []
const purgedItems = createStore(NO_PURGED_ITEMS)
onResourcesReset(() => purgedItems.set(NO_PURGED_ITEMS))

/**
 * The brainstorm of `brainstormRef`; null until the first answer and for a null ref.
 *
 * - Kept current only while `isShown`, the app tab is in front and the page is visible; else the last answer stays
 * - The factory's own changes show within the declared read's rest, an edit made here at once
 * - A failed read keeps the last answer and sets `readError`
 * - Every add, edit and purge runs as the session `origin`: the core refuses one without it
 * - Every add and edit re-reads after it settles, then rejects with the call's error if it failed
 * - A purged item is hidden before the call and stays hidden from every later answer: a read started before the purge still carries it.
 *   Only a failed purge shows it again; purge settles with the call, its re-read runs behind it
 */
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null, isShown = true): BrainstormData {
  const repo = brainstormRef?.repo ?? null
  const { answer, error, errorCode, refresh } = useFactoryRead(repo === null ? null : FACTORY_VIEWS.plansPanel.brainstorm(repo), { isShown })
  const isMissing = errorCode === "not_found"
  const readError = isMissing ? null : error
  const purged = useStore(purgedItems)
  const brainstorm = useMemo(() => {
    if (answer === undefined) return null
    const purgedIds = purged.filter((item) => item.repo === repo).map(({ id }) => id)
    return withoutItems(answer, new Set(purgedIds))
  }, [answer, purged, repo])

  /** Sends one `brainstorm.call`, re-reads after it settles, then rejects as the call did. */
  const callRecord = useCallback(async (record: BrainstormRecordName, op: "add" | "edit", params: Record<string, unknown>) => {
    if (repo === null) throw new Error("No brainstorm to change")
    const failure = await callFactory("brainstorm.call", { repo, record, op, ...params }, origin === null ? {} : { origin }).then(
      () => null,
      (cause: unknown) => ({ cause }),
    )
    await refresh()
    if (failure) throw failure.cause
  }, [repo, origin, refresh])

  const purge = useCallback(async (record: BrainstormRecordName, id: string) => {
    if (repo === null) throw new Error("No brainstorm to change")
    const purgedItem = { repo, id }
    purgedItems.set([...purgedItems.get(), purgedItem])
    try {
      await callFactory("brainstorm.call", { repo, record, op: "purge", id }, origin === null ? {} : { origin })
    } catch (failure) {
      purgedItems.set(purgedItems.get().filter((item) => item !== purgedItem))
      throw failure
    } finally {
      void refresh()
    }
  }, [repo, origin, refresh])

  const loadPlan = useCallback(async (planId: string) => {
    if (repo !== null) await factoryRead(FACTORY_VIEWS.plansPanel.brainstorm(repo)).loadPart(planId)
  }, [repo])

  return useMemo<BrainstormData>(() => ({
    brainstorm,
    readError, isMissing, isReadOnly: origin === null,
    add: (record, data, reason) => callRecord(record, "add", { data, ...reasonParam(reason) }),
    edit: (record, item, changes, reason) =>
      callRecord(record, "edit", { id: item.id, based_on_seq: item.seq, data: changes, ...reasonParam(reason) }),
    purge,
    loadPlan,
  }), [brainstorm, readError, isMissing, origin, callRecord, purge, loadPlan])
}

/** `brainstorm` without the log items of `ids` and without them in `work`; their nodes in `graph` stay, a card or line needs both. */
function withoutItems(brainstorm: Brainstorm, ids: ReadonlySet<string>): Brainstorm {
  if (ids.size === 0) return brainstorm
  const logs = Object.fromEntries(Object.entries(brainstorm.logs).map(
    ([record, log]) => [record, { ...log, items: log.items.filter((item) => !ids.has(item.id)) }],
  ))
  // SAFETY: the same records with the same item types, fewer items.
  const remaining = { ...brainstorm, logs: logs as unknown as Brainstorm["logs"] }
  return brainstorm.work === undefined ? remaining : { ...remaining, work: withoutPlans(brainstorm.work, ids) }
}

/** `work` without the plans of `ids`, their waves and tasks, and the links to them. */
function withoutPlans(work: WorkGraph, ids: ReadonlySet<string>): WorkGraph {
  const parentById = new Map(work.nodes.map((node) => [node.id, node.parent]))
  const isRemoved = (id: string | null): boolean => id !== null && (ids.has(id) || isRemoved(parentById.get(id) ?? null))
  const keptNodes = work.nodes.filter((node) => !isRemoved(node.id))
  return { nodes: keptNodes.map((node) => ({ ...node, after: node.after.filter((link) => !ids.has(link.id)) })) }
}

/** The `reason` param of a call: only when not blank, trimmed. */
function reasonParam(reason: string | undefined): { reason?: string } {
  const trimmedReason = reason?.trim()
  return trimmedReason ? { reason: trimmedReason } : {}
}
