// The agent factory's lists as shared reads: views of equal action and params share one answer, which is read again after a
// change notice only while one of them is visible.
import { callFactory } from "../api"
import type { FactoryViewRead } from "./factoryViews"
import { observeFactoryChanges, type FactoryTopic } from "../streams/factoryChanges"
import { pacedRuns } from "../streams/pacedRuns"
import { createResource, onResourcesReset } from "./resource"
import { KEEP_EQUAL } from "./resources"
import type { WavesListPart } from "agent-factory/answers"
import { parseFactoryAnswer, type FactoryAnswers } from "@/lib/domain/factoryAnswers"
import { createBrainstormReader } from "./brainstormReader"

/** The factory reads views share, by action, with the answer each gives. */
export type FactoryReadAnswers = Pick<FactoryAnswers, "tasks.list" | "waves.list" | "brainstorm.get" | "release.status">

export type FactoryReadAction = keyof FactoryReadAnswers

/** One shared read of a factory list. */
export interface FactoryRead<T> {
  /** The last good answer, kept through failed reads and while nobody shows it; undefined before the first. */
  answer: () => T | undefined
  /** When the last good answer arrived, equal to the held one or not, in ms since the epoch; 0 before the first. */
  readAtMs: () => number
  /** What the last read, or the load of what its answer lacked, failed with; null after a good read. */
  failure: () => unknown
  /** Follow the change notices for a mounted reader, visible or not. Returns the stop. */
  watch: () => () => void
  /** Count a visible reader that wants `restMs` between the reads notices cause; the least of all visible readers holds. Reads at once when a notice may have been missed. Returns the stop. */
  show: (restMs: number) => () => void
  /** Read again, settling once a read begun after this call ended. Never rejects. */
  refresh: () => Promise<void>
  /** `refresh` while a visible reader shows the read, else nothing. */
  refreshIfShown: () => void
  /** Load the part `id` the answer left out, in a brainstorm an ended plan: `answer` then holds it. Rejects with the load's failure. */
  loadPart: (id: string) => Promise<void>
}

/** Every read asked for so far, by action and then by params. */
const reads: { [A in FactoryReadAction]: Map<string, FactoryRead<FactoryReadAnswers[A]>> } = {
  "tasks.list": new Map(),
  "waves.list": new Map(),
  "brainstorm.get": new Map(),
  "release.status": new Map(),
}
const listeners = new Set<() => void>()

const notifyListeners = () => listeners.forEach((listener) => listener())

/** The core's answer; one the parser rejects throws its problem line. */
async function readListAnswer<A extends FactoryReadAction>(action: A, params: Readonly<Record<string, unknown>>): Promise<FactoryReadAnswers[A]> {
  const value = await callFactory<unknown>(action, params)
  const waveListParts = action === "waves.list" ? params.parts as readonly WavesListPart[] | undefined : undefined
  const parsed = parseFactoryAnswer(action, value, waveListParts)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

/** How an action's answer is read and when two are the same. */
interface AnswerReader<T> {
  read: () => Promise<T>
  same: (current: T, next: T) => boolean
  /** Loads what the answer just shown lacks; absent for answers that are whole. */
  loadMissing?: () => Promise<void>
  loadPart?: (id: string) => Promise<void>
}
/** Creates the reader of one read; `show` puts an answer that gained loaded parts in place of the shown one. */
type CreateAnswerReader<T> = (params: Readonly<Record<string, unknown>>, show: (answer: T) => void) => AnswerReader<T>

/** Reads a task list, whole from a factory that refuses `rows`: a whole task holds its row's fields. */
function createTaskListReader(params: Readonly<Record<string, unknown>>): AnswerReader<FactoryReadAnswers["tasks.list"]> {
  const { rows, ...wholeParams } = params
  let isRowsRefused = rows === undefined
  const read = async () => {
    if (isRowsRefused) return readListAnswer("tasks.list", wholeParams)
    try {
      return await readListAnswer("tasks.list", params)
    } catch (refusal) {
      if (!(refusal instanceof Error && refusal.message.includes("unknown field rows"))) throw refusal
      isRowsRefused = true
      return readListAnswer("tasks.list", wholeParams)
    }
  }
  return { read, same: KEEP_EQUAL.same }
}

const answerReaders: { [A in FactoryReadAction]?: CreateAnswerReader<FactoryReadAnswers[A]> } = {
  "tasks.list": createTaskListReader,
  "brainstorm.get": (params, show) => {
    const { read, loadMissing, loadPlan } = createBrainstormReader(params, show)
    // It answers the held object while nothing changed, which spares comparing megabytes as text
    return { read, same: Object.is, loadMissing, loadPart: loadPlan }
  },
}
function createAnswerReader<A extends FactoryReadAction>(
  action: A, params: Readonly<Record<string, unknown>>, show: (answer: FactoryReadAnswers[A]) => void,
): AnswerReader<FactoryReadAnswers[A]> {
  return answerReaders[action]?.(params, show) ?? { read: () => readListAnswer(action, params), same: KEEP_EQUAL.same }
}

function createFactoryRead<A extends FactoryReadAction>(
  action: A, params: Readonly<Record<string, unknown>>, topics?: readonly FactoryTopic[],
): FactoryRead<FactoryReadAnswers[A]> {
  const { read, same, loadMissing, loadPart } = createAnswerReader(action, params, (answer) => resource.set(answer))
  let readAtMs = 0
  // Stamped before the value is stored, so listeners of a new answer already rank it
  const resource = createResource(async () => {
    const answer = await read()
    readAtMs = Date.now()
    return answer
  }, { same })
  resource.subscribe(notifyListeners)
  let failure: unknown = null
  /** A notice may have come since the last read began, or that read failed. */
  let isOutdated = true
  let reading: Promise<void> | null = null
  /** The one more read that every ask during `reading` shares. */
  let queued: Promise<void> | null = null
  let mountedReaderCount = 0
  let stopNotices: (() => void) | null = null
  /** The rest each visible reader wants. */
  const visibleReaders = new Set<{ restMs: number }>()

  /** Note how a read or the load of its missing parts ended; null: well. */
  const recordOutcome = (cause: unknown) => {
    if (cause !== null) isOutdated = true
    if (cause === failure) return
    failure = cause
    notifyListeners()
  }
  const settle = (cause: unknown) => {
    reading = null
    recordOutcome(cause)
  }
  const begin = (): Promise<void> => {
    queued = null
    isOutdated = false
    reading = resource.load().then(() => {
      settle(null)
      // Not awaited: the answer shows without its missing parts
      loadMissing?.().catch(recordOutcome)
    }, settle)
    return reading
  }
  const refresh = (): Promise<void> => {
    if (queued) return queued
    if (!reading) return begin()
    queued = reading.then(begin)
    return queued
  }

  const leastRestMs = () => visibleReaders.size === 0 ? 0 : Math.min(...[...visibleReaders].map((reader) => reader.restMs))
  const readMissedNotice = () => isOutdated && visibleReaders.size > 0 ? refresh() : undefined
  const noticeReads = pacedRuns(readMissedNotice, leastRestMs)
  /** Answers this read's promise, which the stream waits for before the next notice; undefined when none began. */
  const onNotice = () => {
    isOutdated = true
    return visibleReaders.size > 0 ? noticeReads.ask() : undefined
  }

  const watch = () => {
    mountedReaderCount += 1
    stopNotices ??= observeFactoryChanges(onNotice, topics)
    return () => {
      mountedReaderCount -= 1
      if (mountedReaderCount > 0) return
      stopNotices?.()
      stopNotices = null
      // Nobody observes from here on
      isOutdated = true
    }
  }
  const show = (restMs: number) => {
    const reader = { restMs }
    visibleReaders.add(reader)
    void readMissedNotice()
    return () => { visibleReaders.delete(reader) }
  }

  const refreshIfShown = () => { if (visibleReaders.size > 0) void refresh() }

  return {
    answer: resource.get, readAtMs: () => readAtMs, failure: () => failure, watch, show, refresh, refreshIfShown,
    loadPart: loadPart ?? (() => Promise.resolve()),
  }
}

/** One key for equal content, whatever the order of the params; an undefined param counts as absent. */
function paramsKey(params: Readonly<Record<string, unknown>>): string {
  const given = Object.entries(params).filter(([, value]) => value !== undefined)
  const sorted = given.sort(([left], [right]) => left < right ? -1 : 1)
  return JSON.stringify(sorted)
}

/** The shared read of a view's declaration: equal action and params give the same one. */
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]> {
  const key = paramsKey(params)
  const known = reads[action].get(key)
  if (known) return known
  const created = createFactoryRead(action, params, topics)
  reads[action].set(key, created)
  return created
}

/** Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. */
export function refreshShownFactoryReads(action: FactoryReadAction): void {
  reads[action].forEach((read) => read.refreshIfShown())
}

/** The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. */
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][] {
  const newestFirst = [...reads[action].values()].sort((left, right) => right.readAtMs() - left.readAtMs())
  return newestFirst.map((read) => read.answer()).filter((answer) => answer !== undefined)
}

/** Run `listener` when the value or failure of any factory read changed. */
export function subscribeFactoryReads(listener: () => void): () => void {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

onResourcesReset(() => Object.values(reads).forEach((readsOfAction) => readsOfAction.clear()))
