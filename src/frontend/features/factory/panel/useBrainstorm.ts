// The brainstorm of a repository as its views show it, and the owner's changes of its records.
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
  /** Null until the first answer, and for a null ref. */
  brainstorm: Brainstorm | null
  /** Why the last read failed; null once one succeeds. */
  readError: string | null
  /** No session to change it as, e.g. in a chat not started yet: the factory would refuse every change. */
  isReadOnly: boolean
  /** The repository has no brainstorm yet, which is no error. */
  isMissing: boolean
  /** `reason` is stored in the record's log; a blank one is left out. */
  add<R extends EditableRecordKind>(record: R, data: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  edit<R extends BrainstormRecordName>(record: R, item: BrainstormItem<R>, changes: Partial<BrainstormFields[R]>, reason?: string): Promise<void>
  /** Deletes the item: it leaves `brainstorm` at once and returns if the call is refused. */
  purge(record: BrainstormRecordName, id: string): Promise<void>
  /** Cancels the open waves of the plan `planId` being built, which makes it an unapproved plan again. */
  stop(planId: string): Promise<void>
  /** Loads what the answer left out of the ended plan `planId`, if anything. Rejects with the read's failure; a later call tries again. */
  loadPlan(planId: string): Promise<void>
}

/** Two repositories number their items alike. */
interface PurgedItem { repo: string; id: string }

// Kept for good and for every view: a held answer, and a plan's part, which is read apart from the answer, may still name the item
const NO_PURGED_ITEMS: readonly PurgedItem[] = []
const purgedItems = createStore(NO_PURGED_ITEMS)
onResourcesReset(() => purgedItems.set(NO_PURGED_ITEMS))

/**
 * The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays.
 *
 * - Changes run as the session `origin`; the factory refuses one without it
 * - An add or edit settles once the brainstorm was read again, a purge with its call; each rejects as its call did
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

  const stop = useCallback(async (planId: string) => {
    if (repo === null) throw new Error("No brainstorm to change")
    try {
      await callFactory("plans.stop", { repo, plan: planId }, origin === null ? {} : { origin })
    } finally {
      await refresh()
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
    stop,
    loadPlan,
  }), [brainstorm, readError, isMissing, origin, callRecord, purge, stop, loadPlan])
}

/** `brainstorm` without the items `ids`; their nodes in `graph` stay, as nothing shows a node without its item. */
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

function reasonParam(reason: string | undefined): { reason?: string } {
  const trimmedReason = reason?.trim()
  return trimmedReason ? { reason: trimmedReason } : {}
}
