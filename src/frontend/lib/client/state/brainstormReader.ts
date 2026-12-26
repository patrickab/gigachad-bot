// Reads a repository's brainstorm in parts, as the whole answer takes megabytes (contract plans-view-slim): the slim answer
// first, then the texts it leaves out, and what hangs under an ended plan once a view asks for it.
// Consumes `brainstorm.get` with `slim` and `brainstorm.details`, provides `createBrainstormReader` for `./factoryReads.ts`.
// - A held text counts for its item's `seq` alone; what is not loaded stands in `unloadedTextIds` and `settledPlans`
// - A held plan part is shown while the one for the plan's new `key` loads
// - Texts and parts are asked for in calls of their own: one with plans builds the factory's graph and is several times slower
// - A factory that does not know `slim` refuses it and is asked for the whole answer until the page loads again
// - Nothing changed: the same object is answered, which spares comparing and drawing it
import { callFactory } from "../api"
import { BRAINSTORM_TEXT_FIELDS } from "agent-factory/answers"
import type { Brainstorm, BrainstormDetails, BrainstormPlanPart } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer, type FactoryAnswers } from "@/lib/domain/factoryAnswers"

type TextRecord = keyof typeof BRAINSTORM_TEXT_FIELDS
const TEXT_RECORDS = Object.keys(BRAINSTORM_TEXT_FIELDS) as TextRecord[]

/** The reads of one repository's brainstorm. */
export interface BrainstormReader {
  /** The slim answer with every held text and part. */
  read: () => Promise<Brainstorm>
  /** Load the texts and the changed parts of loaded plans that the last answer lacks; rejects when a load failed, the next call tries again. */
  loadMissing: () => Promise<void>
  /** Load what hangs under the ended plan `planId`; nothing for one that is loaded or not ended. Rejects with the load's failure. */
  loadPlan: (planId: string) => Promise<void>
}

/** A detail as it was at `version`: an item's `seq` or a plan's `key`. */
interface VersionedDetail<T> { version: string | number; detail: T }

interface DetailSource<T> {
  /** The version the last answer names for `id`, undefined when it names none. */
  currentVersion: (id: string) => string | number | undefined
  fetch: (ids: string[]) => Promise<[id: string, detail: VersionedDetail<T>][]>
  onArrival: () => void
}

/** Holds details by id; the ones asked for in one task load in one call. */
function createDetails<T>({ currentVersion, fetch, onArrival }: DetailSource<T>) {
  const held = new Map<string, VersionedDetail<T>>()
  const loading = new Map<string, { version: string | number | undefined; load: Promise<void> }>()
  let nextBatch: { ids: string[]; load: Promise<void> } | null = null

  const isCurrent = (id: string) => held.get(id)?.version === currentVersion(id)

  const loadBatch = async (ids: string[]) => {
    nextBatch = null
    const answered = await fetch(ids)
    // An answer that a newer one overtook must not replace it
    const arrived = answered.filter(([id, { version }]) => !isCurrent(id) && held.get(id)?.version !== version)
    if (arrived.length === 0) return
    arrived.forEach(([id, detail]) => held.set(id, detail))
    onArrival()
  }
  const createBatch = () => {
    const ids: string[] = []
    return { ids, load: Promise.resolve().then(() => loadBatch(ids)) }
  }
  /** Load `id`'s current version, joining a load of it. */
  const load = (id: string): Promise<void> => {
    const version = currentVersion(id)
    const running = loading.get(id)
    if (running && running.version === version) return running.load
    nextBatch ??= createBatch()
    nextBatch.ids.push(id)
    const started = { version, load: nextBatch.load }
    loading.set(id, started)
    const finish = () => { if (loading.get(id) === started) loading.delete(id) }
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

/** `brainstorm` with what hangs under its loaded plans. */
function withParts(brainstorm: Brainstorm, parts: readonly BrainstormPlanPart[]): Brainstorm {
  const { logs, graph, work } = brainstorm
  return {
    ...brainstorm,
    logs: {
      ...logs,
      point: { ...logs.point, items: joinedById(logs.point.items, parts.flatMap((part) => part.points)) },
      feedback: { ...logs.feedback, items: joinedById(logs.feedback.items, parts.flatMap((part) => part.feedback)) },
    },
    graph: { ...graph, nodes: joinedById(graph.nodes, parts.flatMap((part) => part.graphNodes)) },
    work: { nodes: joinedById(work?.nodes ?? [], parts.flatMap((part) => part.workNodes)) },
  }
}

/** The reader of the repository `params` names; `show` takes each brainstorm that gained loaded texts or parts. */
export function createBrainstormReader(
  params: Readonly<Record<string, unknown>>, show: (brainstorm: Brainstorm) => void,
): BrainstormReader {
  let isSlimRefused = false
  let answer: { text: string; value: Brainstorm } | null = null
  /** `answer` with the held texts and parts. */
  let brainstorm: Brainstorm | null = null
  /** The `seq` of each item whose texts `answer` leaves out. */
  let textSeqs: ReadonlyMap<string, number> = new Map()

  const askDetails = async (wanted: { plans: string[] } | { texts: string[] }): Promise<BrainstormDetails> =>
    checked("brainstorm.details", await callFactory<unknown>("brainstorm.details", { ...params, ...wanted }))
  const onArrival = () => {
    if (answer === null) return
    brainstorm = withDetails(answer.value)
    show(brainstorm)
  }
  const texts = createDetails<Record<string, unknown>>({
    currentVersion: (id) => textSeqs.get(id),
    fetch: async (ids) => {
      const details = await askDetails({ texts: ids })
      return Object.entries(details.texts).map(([id, { seq, fields }]) => [id, { version: seq, detail: fields }])
    },
    onArrival,
  })
  const parts = createDetails<BrainstormPlanPart>({
    currentVersion: (planId) => answer?.value.settledPlans?.[planId]?.key,
    fetch: async (planIds) => {
      const details = await askDetails({ plans: planIds })
      return Object.entries(details.plans).map(([id, { key, part }]) => [id, { version: key, detail: part }])
    },
    onArrival,
  })

  const withTexts = <T extends { id: string }>(log: { seq: number; items: T[] }) => ({
    ...log, items: log.items.map((item) => texts.isCurrent(item.id) ? { ...item, ...texts.held.get(item.id)?.detail } : item),
  })
  const withDetails = (answered: Brainstorm): Brainstorm => {
    const { settledPlans, logs } = answered
    if (settledPlans === undefined) return answered
    const textLogs: Pick<Brainstorm["logs"], TextRecord> = {
      idea: withTexts(logs.idea), decision: withTexts(logs.decision), specification: withTexts(logs.specification),
    }
    const loadedParts = Object.keys(settledPlans).flatMap((planId) => parts.held.get(planId)?.detail ?? [])
    const unloadedPlans = Object.entries(settledPlans).filter(([planId]) => !parts.held.has(planId))
    const unloadedTextIds = [...textSeqs.keys()].filter((id) => !texts.isCurrent(id))
    return {
      ...withParts({ ...answered, logs: { ...logs, ...textLogs } }, loadedParts),
      settledPlans: Object.fromEntries(unloadedPlans),
      unloadedTextIds: new Set(unloadedTextIds),
    }
  }

  const ask = async (): Promise<unknown> => {
    if (isSlimRefused) return callFactory("brainstorm.get", params)
    try {
      return await callFactory("brainstorm.get", { ...params, slim: true })
    } catch (refusal) {
      if (!(refusal instanceof Error && refusal.message.includes("unknown field slim"))) throw refusal
      isSlimRefused = true
      return callFactory("brainstorm.get", params)
    }
  }
  const read = async () => {
    const answered = await ask()
    const text = JSON.stringify(answered)
    if (brainstorm !== null && answer?.text === text) return brainstorm
    const value = checked("brainstorm.get", answered)
    const isSlim = value.settledPlans !== undefined
    const itemsWithTexts = isSlim ? TEXT_RECORDS.flatMap((record): { id: string; seq: number }[] => value.logs[record].items) : []
    answer = { text, value }
    textSeqs = new Map(itemsWithTexts.map(({ id, seq }) => [id, seq]))
    brainstorm = withDetails(value)
    return brainstorm
  }

  const isEnded = (planId: string) => answer?.value.settledPlans?.[planId] !== undefined

  const loadMissing = async () => {
    const missingTextIds = [...textSeqs.keys()].filter((id) => !texts.isCurrent(id))
    const changedPlanIds = [...parts.held.keys()].filter((planId) => isEnded(planId) && !parts.isCurrent(planId))
    await Promise.all([...missingTextIds.map(texts.load), ...changedPlanIds.map(parts.load)])
  }
  const loadPlan = async (planId: string) => {
    if (!isEnded(planId) || parts.held.has(planId)) return
    await parts.load(planId)
    if (isEnded(planId) && !parts.held.has(planId)) throw new Error(`The factory no longer lists ${planId} as an ended plan`)
  }
  return { read, loadMissing, loadPlan }
}
