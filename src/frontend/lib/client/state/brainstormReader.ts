// Reads a repository's brainstorm in parts, as the whole answer takes megabytes: a slim answer first, and what hangs under
// an ended plan once a view asks for it.
import { callFactory } from "../api"
import { ApiError } from "../http/request"
import type { Brainstorm, BrainstormDetails, BrainstormPlanPart } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer, type FactoryAnswers } from "@/lib/domain/factoryAnswers"

/** The reads of one repository's brainstorm. */
export interface BrainstormReader {
  /** The slim answer with every loaded part, the same object while nothing changed. Ended plans not loaded stand in `settledPlans`. */
  read: () => Promise<Brainstorm>
  /** Load the changed parts of loaded plans again; rejects when a load failed, the next call tries again. */
  loadMissing: () => Promise<void>
  /** Load what hangs under the ended plan `planId`; nothing for one that is loaded or not ended. Rejects with the load's failure. */
  loadPlan: (planId: string) => Promise<void>
}

/** A plan's part as it was at `key`. */
type HeldPart = BrainstormDetails["plans"][string]

interface PartSource {
  /** The key the last answer names for the plan, undefined when it names none. */
  currentKey: (planId: string) => string | undefined
  fetch: (planIds: string[]) => Promise<BrainstormDetails["plans"]>
  onArrival: () => void
}

/** Holds plan parts by plan id; the ones asked for in one task load in one call. */
function createParts({ currentKey, fetch, onArrival }: PartSource) {
  const held = new Map<string, HeldPart>()
  const loading = new Map<string, { key: string | undefined; load: Promise<void> }>()
  let nextBatch: { planIds: string[]; load: Promise<void> } | null = null

  const isCurrent = (planId: string) => held.get(planId)?.key === currentKey(planId)

  const loadBatch = async (planIds: string[]) => {
    nextBatch = null
    const answered = Object.entries(await fetch(planIds))
    // An answer that a newer one overtook must not replace it
    const arrived = answered.filter(([planId, { key }]) => !isCurrent(planId) && held.get(planId)?.key !== key)
    if (arrived.length === 0) return
    arrived.forEach(([planId, part]) => held.set(planId, part))
    onArrival()
  }
  const createBatch = () => {
    const planIds: string[] = []
    return { planIds, load: Promise.resolve().then(() => loadBatch(planIds)) }
  }
  /** Load the plan's current part, joining a load of it. */
  const load = (planId: string): Promise<void> => {
    const key = currentKey(planId)
    const running = loading.get(planId)
    if (running && running.key === key) return running.load
    nextBatch ??= createBatch()
    nextBatch.planIds.push(planId)
    const started = { key, load: nextBatch.load }
    loading.set(planId, started)
    const finish = () => { if (loading.get(planId) === started) loading.delete(planId) }
    void started.load.then(finish, finish)
    return started.load
  }
  return { held, isCurrent, load }
}

/** The answer of `action` if this frontend understands it, else throws the parser's problem line. */
function checked<A extends "brainstorm.get" | "brainstorm.details">(action: A, value: unknown): FactoryAnswers[A] {
  const parsed = parseFactoryAnswer(action, value)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

/** `live` and `loaded`, each id once: the slim answer keeps some nodes that a plan's part holds too. */
function joinedById<T extends { id: string }>(live: readonly T[], loaded: readonly T[]): T[] {
  const liveIds = new Set(live.map(({ id }) => id))
  return [...live, ...loaded.filter(({ id }) => !liveIds.has(id))]
}

/** `live`, each item that `loaded` holds too replaced by it, whole: its texts go with its own `seq`, the base of an edit. */
function replacedById<T extends { id: string }>(live: readonly T[], loaded: readonly T[]): T[] {
  const loadedById = new Map(loaded.map((item) => [item.id, item]))
  return live.map((item) => loadedById.get(item.id) ?? item)
}

/** `brainstorm` with what hangs under its loaded plans. */
function withParts(brainstorm: Brainstorm, parts: readonly BrainstormPlanPart[]): Brainstorm {
  const { logs, graph, work } = brainstorm
  return {
    ...brainstorm,
    logs: {
      ...logs,
      specification: {
        ...logs.specification,
        items: replacedById(logs.specification.items, parts.flatMap((part) => part.specifications ?? [])),
      },
      point: { ...logs.point, items: joinedById(logs.point.items, parts.flatMap((part) => part.points)) },
      feedback: { ...logs.feedback, items: joinedById(logs.feedback.items, parts.flatMap((part) => part.feedback)) },
    },
    graph: { ...graph, nodes: joinedById(graph.nodes, parts.flatMap((part) => part.graphNodes)) },
    work: { nodes: joinedById(work?.nodes ?? [], parts.flatMap((part) => part.workNodes)) },
  }
}

/** The reader of the repository `params` names; `show` takes each brainstorm that gained loaded parts. */
export function createBrainstormReader(
  params: Readonly<Record<string, unknown>>, show: (brainstorm: Brainstorm) => void,
): BrainstormReader {
  let answer: { text: string; value: Brainstorm } | null = null
  /** `answer` with the held parts. */
  let brainstorm: Brainstorm | null = null

  const parts = createParts({
    currentKey: (planId) => answer?.value.settledPlans?.[planId]?.key,
    fetch: async (plans) =>
      checked("brainstorm.details", await callFactory<unknown>("brainstorm.details", { ...params, plans })).plans,
    onArrival: () => {
      if (answer === null) return
      brainstorm = withHeldParts(answer.value)
      show(brainstorm)
    },
  })

  const withHeldParts = (answered: Brainstorm): Brainstorm => {
    const { settledPlans } = answered
    if (settledPlans === undefined) return answered
    // Outdated parts too: they show until the plan's new one arrives
    const heldParts = Object.keys(settledPlans).flatMap((planId) => parts.held.get(planId)?.part ?? [])
    const unloadedPlans = Object.entries(settledPlans).filter(([planId]) => !parts.held.has(planId))
    return { ...withParts(answered, heldParts), settledPlans: Object.fromEntries(unloadedPlans) }
  }

  const fetchSlim = async () => {
    const slimParams = { ...params, foldEnded: true }
    try {
      return await callFactory<unknown>("brainstorm.get", { ...slimParams, foldSpecificationTexts: true })
    } catch (error) {
      // A factory release before `foldSpecificationTexts` refuses the unknown param
      if (!(error instanceof ApiError && error.code === "invalid")) throw error
      return callFactory<unknown>("brainstorm.get", slimParams)
    }
  }

  const read = async () => {
    const answered = await fetchSlim()
    const text = JSON.stringify(answered)
    if (brainstorm !== null && answer?.text === text) return brainstorm
    const value = checked("brainstorm.get", answered)
    answer = { text, value }
    brainstorm = withHeldParts(value)
    return brainstorm
  }

  const isEnded = (planId: string) => answer?.value.settledPlans?.[planId] !== undefined

  const loadMissing = async () => {
    const changedPlanIds = [...parts.held.keys()].filter((planId) => isEnded(planId) && !parts.isCurrent(planId))
    await Promise.all(changedPlanIds.map(parts.load))
  }
  const loadPlan = async (planId: string) => {
    if (!isEnded(planId) || parts.held.has(planId)) return
    await parts.load(planId)
    if (isEnded(planId) && !parts.held.has(planId)) throw new Error(`The factory no longer lists ${planId} as an ended plan`)
  }
  return { read, loadMissing, loadPlan }
}
