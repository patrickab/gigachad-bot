// Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory (contract browser-records).
// - Frames are counted only while an answer streams or something scrolls: a frame callback makes the browser draw at full rate
// - What a minute brings is collected and leaves together, which bounds the records of a busy hour: per kind of frames one
//   record per view, of long frames and of slow inputs the longest `MAX_PER_MINUTE`
// - The display's rate is read from the frames themselves: a minute in which nearly every second frame drops passes for a
//   display of half the rate
// - An area whose API the browser lacks is left out
import { appPath } from "@/lib/paths"
import { isRecording } from "./recording"
import { addPageRecord, bufferRecord, type RecordContent } from "./records"
import { roundMs } from "./requestTimings"
import { whenIdle } from "./sending"
import { isStreaming, viewDetail } from "./view"

type FrameKind = "stream" | "scroll"

/** Frames of one kind in one view; an interval is the time between two of them. */
interface FrameTally {
  kind: FrameKind
  view: ReturnType<typeof viewDetail>
  intervalsMs: number[]
}

interface TimedRecord {
  /** On the clock of `performance.now()`. */
  endedAt: number
  content: RecordContent & { ms: number }
}

/** TypeScript's DOM types do not know long animation frames yet. */
interface ScriptTiming {
  duration: number
  invokerType: string
  sourceURL: string
  sourceFunctionName: string
}
interface LongFrameTiming extends PerformanceEntry {
  blockingDuration: number
  scripts: ScriptTiming[]
}

const MINUTE_MS = 60_000
const MAX_PER_MINUTE = 20
const MEMORY_INTERVAL_MS = 10 * MINUTE_MS
const SLOW_INPUT_MS = 100
/** Scrolling counts as over this long after its last event. */
const SCROLL_SETTLE_MS = 100
/** No display is faster; keeps a browser's doubled time stamps from passing for a display rate. */
const MIN_DISPLAY_INTERVAL_MS = 1
/** The events a user acts with; the others of the same press (`keypress`, `mousedown`, `pointerover`) would repeat its wait. */
const USER_INPUTS: ReadonlySet<string> = new Set(["keydown", "keyup", "pointerdown", "pointerup", "click"])
/** The backend refuses the whole batch for a string that does not match. */
const DETAIL_STRING = /^[A-Za-z0-9_.$+-]{1,80}$/

const FRAME_KINDS: FrameKind[] = ["stream", "scroll"]
const frameTallies = new Map<string, FrameTally>()
/** The interval each active kind is in: when its frame came and the tally it belongs to. */
const openIntervals = new Map<FrameKind, { startedAt: number; tally: FrameTally }>()
let isFollowingFrames = false
let lastScrollAt = -Infinity

let longFrames: TimedRecord[] = []
let slowInputs: TimedRecord[] = []
let minuteTimer: ReturnType<typeof setTimeout> | undefined

/** Observe from now on; call it before `startSending`, so that a page that gets hidden hands over its minute before it sends. */
export function startSmoothnessRecording(): void {
  observe("long-animation-frame", (entry) => noteLongFrame(entry as LongFrameTiming))
  observe("event", (entry) => noteInput(entry as PerformanceEventTiming), { durationThreshold: SLOW_INPUT_MS })
  // Scroll events do not bubble, but the capture phase brings those of every scroller here
  window.addEventListener("scroll", noteScroll, { capture: true, passive: true })
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) recordMinute()
  })
  planMemorySample()
}

function observe(type: string, note: (entry: PerformanceEntry) => void, options: { durationThreshold?: number } = {}): void {
  const isSupported = typeof PerformanceObserver !== "undefined" && PerformanceObserver.supportedEntryTypes?.includes(type)
  if (!isSupported) return
  const observer = new PerformanceObserver((list) => list.getEntries().forEach(note))
  observer.observe({ type, buffered: true, ...options })
}

function planMinuteEnd(): void {
  minuteTimer ??= setTimeout(recordMinute, MINUTE_MS)
}

function recordMinute(): void {
  clearTimeout(minuteTimer)
  minuteTimer = undefined
  recordFrameTallies()
  for (const { endedAt, content } of [...longFrames, ...slowInputs]) bufferRecord({ endedAt, build: () => content })
  longFrames = []
  slowInputs = []
}

/** Add `record` to those of this minute; a full list loses its shortest. */
function keepLongest(records: TimedRecord[], record: TimedRecord): void {
  records.push(record)
  if (records.length > MAX_PER_MINUTE) {
    const shortest = records.reduce((a, b) => (b.content.ms < a.content.ms ? b : a))
    records.splice(records.indexOf(shortest), 1)
  }
  planMinuteEnd()
}

/** The browser rounds durations, so that an entry can seem to end in the future. */
function endOf({ startTime, duration }: PerformanceEntry): number {
  return Math.min(startTime + duration, performance.now())
}

function noteLongFrame(frame: LongFrameTiming): void {
  const view = viewDetail()
  keepLongest(longFrames, {
    endedAt: endOf(frame),
    content: {
      area: "browser.long_frame",
      name: view.surface,
      ms: roundMs(frame.duration),
      detail: { ...view, blocking_ms: roundMs(frame.blockingDuration), ...longestScriptDetail(frame.scripts) },
    },
  })
}

/** Only the app's own scripts are named, by file and function: another one, e.g. of a notebook, may hold the user's text. */
function longestScriptDetail(scripts: ScriptTiming[]): Record<string, string> {
  if (scripts.length === 0) return {}
  const longest = scripts.reduce((a, b) => (b.duration > a.duration ? b : a))
  const ownFile = ownScriptFile(longest.sourceURL)
  const detail = {
    script: ownFile ?? "other",
    function: ownFile === undefined ? "" : longest.sourceFunctionName,
    invoker: longest.invokerType,
  }
  return Object.fromEntries(Object.entries(detail).filter(([, value]) => DETAIL_STRING.test(value)))
}

function ownScriptFile(url: string): string | undefined {
  const ownScripts = `${window.location.origin}${appPath("/_next/")}`
  return url.startsWith(ownScripts) ? new URL(url).pathname.split("/").at(-1) : undefined
}

function noteInput(input: PerformanceEventTiming): void {
  if (!USER_INPUTS.has(input.name) || input.duration < SLOW_INPUT_MS) return
  keepLongest(slowInputs, {
    endedAt: endOf(input),
    content: {
      area: "browser.slow_input",
      name: input.name,
      ms: roundMs(input.duration),
      detail: {
        ...viewDetail(),
        input_delay_ms: roundMs(input.processingStart - input.startTime),
        processing_ms: roundMs(input.processingEnd - input.processingStart),
      },
    },
  })
}

function noteScroll(): void {
  lastScrollAt = performance.now()
  followFrames()
}

function isActive(kind: FrameKind): boolean {
  return kind === "stream" ? isStreaming() : performance.now() - lastScrollAt < SCROLL_SETTLE_MS
}

/** Count frames until nothing streams or scrolls any more; call it when one of them begins. */
export function followFrames(): void {
  if (isFollowingFrames || !isRecording()) return
  isFollowingFrames = true
  requestAnimationFrame(countFrame)
}

function countFrame(frameAt: number): void {
  for (const kind of FRAME_KINDS) {
    const open = openIntervals.get(kind)
    open?.tally.intervalsMs.push(frameAt - open.startedAt)
    if (isActive(kind)) openIntervals.set(kind, { startedAt: frameAt, tally: tallyInFront(kind) })
    else openIntervals.delete(kind)
  }
  isFollowingFrames = openIntervals.size > 0
  if (isFollowingFrames) requestAnimationFrame(countFrame)
}

function tallyInFront(kind: FrameKind): FrameTally {
  const view = viewDetail()
  const key = `${kind} ${view.surface} ${view.size}`
  const known = frameTallies.get(key)
  if (known) return known
  const tally = { kind, view, intervalsMs: [] }
  frameTallies.set(key, tally)
  planMinuteEnd()
  return tally
}

function recordFrameTallies(): void {
  const endedAt = performance.now()
  for (const tally of frameTallies.values()) {
    if (tally.intervalsMs.length > 0) bufferRecord({ endedAt, build: () => framesRecord(tally) })
  }
  frameTallies.clear()
  // Also drops the interval a hidden page is in, which lasts until it is shown again
  openIntervals.clear()
}

function framesRecord({ kind, view, intervalsMs }: FrameTally): RecordContent {
  const observedMs = intervalsMs.reduce((total, interval) => total + interval, 0)
  return {
    area: "browser.frames",
    name: kind,
    ms: roundMs(observedMs),
    detail: { ...view, frames: intervalsMs.length, dropped: droppedFrames(intervalsMs) },
  }
}

/** The display's frames that passed without a new one; a low percentile of the intervals stands for the display's own. */
function droppedFrames(intervalsMs: number[]): number {
  const ascending = intervalsMs.toSorted((a, b) => a - b)
  const displayIntervalMs = Math.max(ascending[Math.floor(ascending.length / 10)], MIN_DISPLAY_INTERVAL_MS)
  return intervalsMs.reduce((dropped, interval) => dropped + Math.max(0, Math.round(interval / displayIntervalMs) - 1), 0)
}

function planMemorySample(): void {
  setTimeout(() => {
    if (!document.hidden) whenIdle(sampleMemory)
    planMemorySample()
  }, MEMORY_INTERVAL_MS)
}

function sampleMemory(): void {
  // Chromium only, and not in TypeScript's DOM types
  const { memory } = performance as Performance & { memory?: { usedJSHeapSize: number } }
  addPageRecord({
    area: "browser.memory",
    name: "page",
    ...(memory && { bytes: Math.round(memory.usedJSHeapSize) }),
    detail: {
      dom_nodes: document.getElementsByTagName("*").length,
      page_age_minutes: Math.round(performance.now() / MINUTE_MS),
    },
  })
}
