// @vitest-environment node
// What a frame batch of streamed events costs the main thread in a long agent session, and how much of it the transcript's length
// causes ("long minus short"). Command and how to read it: perf/README.md, "Benchmarks".
// - A Pi tab on a thread of `fakeThreadBackend`: this file holds the frame `liveThread` schedules and runs it inside the timer, so a
//   figure covers the reducer, the store's selectors and React's commit with its effects, not the frame's or the network's wait
// - Needs React's production build, which has no `act`: `@testing-library/react` is replaced for `fakeThreadBackend`
// - Starts jsdom itself: with NODE_ENV=production Vite resolves no Node module (vitest.setup.ts imports one) in vitest's own jsdom
// - An upper bound, to compare commits and not to read the absolute cost: the app's build applies the React Compiler, vitest does
//   not, so components memoize less here
// - Stubbed, as their work does not depend on the transcript's length: markdown, app-wide settings, the file panel, `useResource`
// - The transcripts have the item counts, turn sizes and median text lengths of a real session and none of its content
// - A plain `test`, not `bench`: vitest.runner.ts replaces the runner that `bench` needs
import os from "node:os"
import { flushSync, version as reactVersion } from "react-dom"
import { createRoot } from "react-dom/client"
import { expect, test, vi } from "vitest"
import { browserClientPlatform } from "@/lib/clientSetup"
import { configureClient, liveThread } from "@/lib/client"
import type { TranscriptItem, UiPart } from "@/lib/domain/threads"
import { TabContext } from "@/contexts/TabContext"
import { PiTab } from "../PiTab"
import { assistantItem, backend, type EventBody, installFakeThreadBackend, PI_HARNESS, PI_MODEL_PROPS, PI_TAB, resetFakeThreadBackend, socket, threadSummary } from "./fakeThreadBackend"

// Before the imports: React looks for the page as it loads
await vi.hoisted(async () => {
  const { builtinEnvironments } = await import("vitest/runtime")
  await builtinEnvironments.jsdom.setup(globalThis, {})
})
const { reducer, markdown, stable } = vi.hoisted(() => ({
  reducer: { durationMs: 0 },
  markdown: { lastRendered: "" },
  // Stable identities, like the real providers'
  stable: { settings: { ocrModel: "" }, neovim: { available: false, enabled: false, setPreferred: () => {} } },
}))

vi.mock("@testing-library/react", () => ({ act: (run: () => void) => run() }))
vi.mock("@/lib/client/state/transcript", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/client/state/transcript")>()
  const applyThreadEvents: typeof actual.applyThreadEvents = (...args) => {
    const startedAt = performance.now()
    const state = actual.applyThreadEvents(...args)
    reducer.durationMs = performance.now() - startedAt
    return state
  }
  return { ...actual, applyThreadEvents }
})
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => {
    markdown.lastRendered = content
    return <div>{content}</div>
  },
}))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
  useQuietResource: () => undefined,
  useQuietResourceFamily: () => ({}),
}))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => stable.settings,
  useNeovimSetting: () => stable.neovim,
}))
vi.mock("@/features/editor/FilePanel", () => ({ usePanelView: () => ({ isShown: false, open: () => {}, close: () => {}, toggle: () => {} }), useFreePanelFront: () => () => {}, useOpenFile: () => () => {}, useRevealPanelTab: () => () => {}, usePanelTabShown: () => false, PanelLauncher: () => null }))

// ---- The transcripts

type ItemBody = TranscriptItem extends infer Item ? (Item extends unknown ? Omit<Item, "id" | "turn" | "at"> : never) : never

/** How many of each a stretch of transcript holds; a call counts for itself and its result. */
interface ItemMix {
  calls: number
  reasoning: number
  answers: number
  scripts?: number
  factoryNotices?: number
  otherNotices?: number
  prunes?: number
}

const EARLIER_TURN_COUNT = 193
/** With the newest turn, the prompts and the folds 4575 engine items in 194 turns. */
const EARLIER_ITEMS: ItemMix = { calls: 1107, reasoning: 915, answers: 314, scripts: 40, factoryNotices: 186, otherNotices: 84, prunes: 81 }
const LARGEST_TURNS = [296, 289, 214, 165, 149, 94, 87, 76, 69, 67, 64, 62]
const TURNS_BETWEEN_LARGEST = 16
const OTHER_TURN_SIZES = [4, 8, 11, 14, 43]
/** First and last turn of each fold. */
const FOLDED_TURNS = [[0, 11], [12, 39], [40, 65], [66, 74], [75, 100], [101, 133], [134, 167], [168, 178]]
/** Scripts that made only two calls; the others made four. */
const SHORT_SCRIPTS = 3

const NEWEST_TURN: ItemMix = { calls: 10, reasoning: 7, answers: 2 }
const LARGE_NEWEST_TURN: ItemMix = { calls: 102, reasoning: 71, answers: 24 }
const FEW_ITEMS: ItemMix = { calls: 10, reasoning: 7, answers: 3 }
const FEW_TURN_SIZES = [11, 11, 11]
const UI_PART_COUNT = 50

const SESSION_START_MS = Date.parse("2025-12-19T00:00:00Z")
const ITEM_INTERVAL_MS = 60_000

/** Filler of `length` characters. */
const textOf = (length: number) => "lorem ipsum ".repeat(Math.ceil(length / 12)).slice(0, length)
const listOf = <T,>(count: number | undefined, create: (index: number) => T): T[] => Array.from({ length: count ?? 0 }, (_, index) => create(index))

function callUnit(callId: string, name = "bash"): ItemBody[] {
  return [
    { type: "tool_call", callId, name, input: { command: textOf(350) } },
    { type: "tool_result", callId, output: textOf(900), isError: false },
  ]
}

function scriptUnit(callId: string, nestedCallCount: number): ItemBody[] {
  const [call, result] = callUnit(callId, "codemode")
  const nested = listOf(nestedCallCount, (index) => callUnit(`${callId}-${index}`).map((item) => ({ ...item, parentCallId: callId })))
  return [call, ...nested.flat(), result]
}

function factoryNotice(index: number): ItemBody {
  const card = {
    v: 1, kind: "wave", tone: "quiet", title: `Wave ${index}`, id: `wave-${index}`, state: "running", progress: { done: 1, total: 3 },
    rows: listOf(3, (row) => ({ label: `row ${row}`, text: textOf(60) })), text: textOf(1000),
  }
  const data = { content: textOf(1200), display: true, details: { key: `notice-${index}`, card } }
  return { type: "native", harness: "pi", kind: "custom/factory-notice", data } as ItemBody
}

/** The prune of the calls between the previous prune and this one. */
function pruneUnit(index: number, mix: ItemMix, callIdOf: (index: number) => string): ItemBody[] {
  const callsBefore = (prune: number) => Math.floor((Math.max(0, prune) * mix.calls) / mix.prunes!)
  const callIds = listOf(callsBefore(index) - callsBefore(index - 1), (offset) => callIdOf(callsBefore(index - 1) + offset))
  return [...callUnit(`prune-${index}`, "context_prune"), { type: "context_pruned", callIds, summary: textOf(1500), freedTokens: 4000 }]
}

/** The items of `mix` in one list, each kind spread evenly over it. */
function itemsOf(mix: ItemMix, callPrefix: string): ItemBody[] {
  const callIdOf = (index: number) => `${callPrefix}-${index}`
  const kinds: ItemBody[][][] = [
    listOf(mix.reasoning, () => [{ type: "reasoning", text: textOf(500) }]),
    listOf(mix.calls, (index) => callUnit(callIdOf(index))),
    listOf(mix.answers, () => [{ type: "assistant", text: textOf(1400) }]),
    listOf(mix.scripts, (index) => scriptUnit(`script-${index}`, index < SHORT_SCRIPTS ? 2 : 4)),
    listOf(mix.factoryNotices, (index) => [factoryNotice(index)]),
    listOf(mix.otherNotices, () => [{ type: "native", harness: "pi", kind: "custom/note", data: { content: textOf(1000), display: true } } as ItemBody]),
    listOf(mix.prunes, (index) => pruneUnit(index, mix, callIdOf)),
  ]
  const placedUnits = kinds.flatMap((units) => units.map((unit, index) => ({ unit, position: (index + 0.5) / units.length })))
  return placedUnits.sort((first, second) => first.position - second.position).flatMap(({ unit }) => unit)
}

/** The sizes of the long transcript's earlier turns, prompts included. */
const LONG_TURN_SIZES = listOf(EARLIER_TURN_COUNT, (turn) => {
  const isLargest = turn % TURNS_BETWEEN_LARGEST === 5
  return isLargest ? LARGEST_TURNS[Math.floor(turn / TURNS_BETWEEN_LARGEST)] : OTHER_TURN_SIZES[turn % OTHER_TURN_SIZES.length]
})

/** `earlier` cut into turns of `turnSizes` (the last takes the rest), its `folds`, and the newest turn. */
function transcriptOf(earlier: ItemMix, turnSizes: number[], folds: number[][], newest: ItemMix): TranscriptItem[] {
  const items: TranscriptItem[] = []
  const add = (turn: number, body: ItemBody) => {
    const at = new Date(SESSION_START_MS + items.length * ITEM_INTERVAL_MS).toISOString()
    items.push({ ...body, id: `item-${items.length}`, turn: `turn-${turn}`, at } as TranscriptItem)
  }
  const prompt: ItemBody = { type: "user", content: [{ type: "text", text: textOf(275) }] }
  const earlierItems = itemsOf(earlier, "call")
  let taken = 0
  turnSizes.forEach((size, turn) => {
    add(turn, prompt)
    const foldedTurns = folds.find(([, lastTurn]) => lastTurn === turn - 1)
    if (foldedTurns) add(turn, foldOf(items, foldedTurns))
    const isLastTurn = turn === turnSizes.length - 1
    const end = isLastTurn ? earlierItems.length : taken + size - 1
    for (const body of earlierItems.slice(taken, end)) add(turn, body)
    taken = end
  })
  add(turnSizes.length, prompt)
  for (const body of itemsOf(newest, "newest-call")) add(turnSizes.length, body)
  return items
}

function foldOf(items: TranscriptItem[], [firstTurn, lastTurn]: number[]): ItemBody {
  const first = items.find(({ turn }) => turn === `turn-${firstTurn}`)!
  // A result or a nested call shows inside its call and is no place to end a fold
  const last = items.findLast((item) => item.turn === `turn-${lastTurn}` && item.type !== "tool_result" && !("parentCallId" in item))!
  return { type: "context_folded", from: first.id, to: last.id, summary: textOf(1300), freedTokens: 20_000, title: "Folded", ledger: listOf(6, () => textOf(100)) }
}

interface BenchmarkTranscript {
  name: string
  items: TranscriptItem[]
  uiParts: UiPart[]
}

const LONG_ITEMS = transcriptOf(EARLIER_ITEMS, LONG_TURN_SIZES, FOLDED_TURNS, NEWEST_TURN)
const SPREAD_UI_PARTS = listOf(UI_PART_COUNT, (index): UiPart => (
  { callId: `part-${index}`, tool: "benchmark-part", at: LONG_ITEMS[Math.floor((index * LONG_ITEMS.length) / UI_PART_COUNT)].at, content: textOf(200) } as UiPart
))

const SHORT: BenchmarkTranscript = { name: "short", items: transcriptOf(FEW_ITEMS, FEW_TURN_SIZES, [], NEWEST_TURN), uiParts: [] }
const LONG: BenchmarkTranscript = { name: "long", items: LONG_ITEMS, uiParts: [] }
const TRANSCRIPTS: BenchmarkTranscript[] = [
  SHORT,
  LONG,
  { name: "long, newest turn of 300 items", items: transcriptOf(EARLIER_ITEMS, LONG_TURN_SIZES, FOLDED_TURNS, LARGE_NEWEST_TURN), uiParts: [] },
  { name: "long, 50 UI-only parts", items: LONG_ITEMS, uiParts: SPREAD_UI_PARTS },
]

// ---- The stream

type BatchKind = "delta" | "tool update"

interface Batch {
  kind: BatchKind
  events: EventBody[]
  /** Fails unless the committed frame holds what the events changed, so that no batch is timed that did nothing. */
  expectApplied: () => void
}

/** The item of tool call `callId` in thread `threadId`. */
const toolCallOf = (threadId: string, callId: string) =>
  liveThread(threadId).store.get().thread.transcript.items.find((item) => item.kind === "toolCall" && item.callId === callId)

/** One cycle: an answer grows, then a call is added, prints and ends. The next cycle's answer is a new item. */
const DELTAS_PER_CYCLE = 27
const TOOL_STEPS = 3
const BATCHES_PER_CYCLE = DELTAS_PER_CYCLE + TOOL_STEPS
const DELTA_CHARS = 40

function streamedBatch(index: number, threadId: string, turn: string): Batch {
  const cycle = Math.floor(index / BATCHES_PER_CYCLE)
  const step = index % BATCHES_PER_CYCLE
  const at = new Date().toISOString()
  if (step < DELTAS_PER_CYCLE) {
    const answer = `Answer ${cycle}: ${textOf((step + 1) * DELTA_CHARS)}`
    return {
      kind: "delta",
      events: [{ type: step === 0 ? "item.added" : "item.updated", item: assistantItem(`live-answer-${cycle}`, turn, answer) }],
      expectApplied: () => expect(markdown.lastRendered).toBe(answer),
    }
  }
  const callId = `live-call-${cycle}`
  const [call, result] = callUnit(callId)
  const liveOutput = textOf(400)
  const toolSteps = [
    {
      events: [
        { type: "item.added", item: { ...call, id: callId, turn, at } as TranscriptItem },
        { type: "activity", activity: { kind: "tools", since: at, callIds: [callId], startedAt: { [callId]: at } } },
      ] satisfies EventBody[],
      shown: { startedAt: at },
    },
    { events: [{ type: "tool.output", callId, output: liveOutput } as EventBody], shown: { liveOutput } },
    {
      events: [
        { type: "item.added", item: { ...result, id: `${callId}:result`, turn, at } as TranscriptItem },
        { type: "activity", activity: { kind: "waiting", since: at } },
      ] satisfies EventBody[],
      shown: { result: { content: textOf(900) } },
    },
  ]
  const { events, shown } = toolSteps[step - DELTAS_PER_CYCLE]
  return { kind: "tool update", events, expectApplied: () => expect(toolCallOf(threadId, callId)).toMatchObject(shown) }
}

// ---- The tab

const noop = () => {}

/** The flush `liveThread` wants run at the next display frame. */
let heldFrame: (() => void) | null = null

function setUpPage() {
  installFakeThreadBackend()
  const answerFetch = globalThis.fetch
  // Checkpoints and UI-only parts, which `fakeThreadBackend` answers empty
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input instanceof Request ? input.url : input)).pathname
    const answer = extraAnswers.get(path.split("/").at(-1)!)
    return answer ? Promise.resolve(Response.json(answer)) : answerFetch(input, init)
  })
  configureClient({
    ...browserClientPlatform,
    scheduleFrame: (flush) => {
      heldFrame = flush
      return () => { heldFrame = null }
    },
  })
  backend.harnesses = [PI_HARNESS]
  Element.prototype.scrollIntoView = noop
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
}

/** Answers of the mounted thread's routes, by the route's last segment. */
const extraAnswers = new Map<string, unknown>()

/** A Pi tab on running thread `threadId`, loaded; answers its unmount. */
async function mountTab(threadId: string, { items, uiParts }: BenchmarkTranscript): Promise<() => void> {
  backend.threads.set(threadId, { summary: threadSummary(threadId, { status: "running" }), items })
  const settledTurns = [...new Set(items.map(({ turn }) => turn))].slice(0, -1)
  extraAnswers.set("checkpoints", settledTurns.map((turn) => ({ id: `checkpoint-${turn}`, turn, at: items[0].at })))
  extraAnswers.set("ui-parts", { parts: uiParts })
  const page = document.body.appendChild(document.createElement("div"))
  const slotOf = () => document.body.appendChild(document.createElement("div"))
  const slots = { thinking: slotOf(), model: slotOf(), usage: slotOf(), brainstorm: null, panels: null }
  const root = createRoot(page)
  flushSync(() => root.render(
    <TabContext.Provider value={PI_TAB}>
      <PiTab onFolder={noop} onOpenThread={noop} view={{ repo: "/w/repo", threadId }} onViewChange={noop} modelProps={PI_MODEL_PROPS} slots={slots} />
    </TabContext.Provider>,
  ))
  socket()
  await vi.waitFor(() => {
    const { isLoaded, thread } = liveThread(threadId).store.get()
    expect(isLoaded).toBe(true)
    expect(thread.uiParts).toHaveLength(uiParts.length)
    expect(page.querySelectorAll("[data-turn-key]").length).toBeGreaterThan(1)
  })
  return () => {
    root.unmount()
    resetFakeThreadBackend()
    document.body.replaceChildren()
  }
}

// ---- The measurement

/** Every round measures each transcript once on a fresh tab, so a drift of the machine or the compiled code meets all of them. */
const ROUNDS = 3
const WARM_UP_BATCHES = 3 * BATCHES_PER_CYCLE
const MEASURED_BATCHES = 7 * BATCHES_PER_CYCLE

interface BatchTiming {
  kind: BatchKind
  totalMs: number
  reducerMs: number
}

/** Runs the held frame until React committed what it changed. */
function commitHeldFrame(): number {
  const flush = heldFrame!
  const startedAt = performance.now()
  flushSync(flush)
  return performance.now() - startedAt
}

const nextTask = () => new Promise((resolve) => setTimeout(resolve))

async function measureStream(threadId: string, transcript: BenchmarkTranscript): Promise<BatchTiming[]> {
  const unmount = await mountTab(threadId, transcript)
  const thread = socket()
  const newestTurn = transcript.items.at(-1)!.turn
  const timings: BatchTiming[] = []
  for (let index = 0; index < WARM_UP_BATCHES + MEASURED_BATCHES; index++) {
    const { kind, events, expectApplied } = streamedBatch(index, threadId, newestTurn)
    for (const event of events) thread.emit(threadId, event)
    const totalMs = commitHeldFrame()
    expectApplied()
    if (index >= WARM_UP_BATCHES) timings.push({ kind, totalMs, reducerMs: reducer.durationMs })
    await nextTask()
  }
  unmount()
  return timings
}

function percentile(values: number[], share: number): number {
  const sorted = [...values].sort((first, second) => first - second)
  return sorted[Math.ceil(share * sorted.length) - 1]
}

interface Figures {
  "total p50": number
  "total p95": number
  "reducer p50": number
  "reducer p95": number
}

function figuresOf(timings: BatchTiming[], kind: BatchKind): Figures {
  const ofKind = timings.filter((timing) => timing.kind === kind)
  const totals = ofKind.map(({ totalMs }) => totalMs)
  const reducers = ofKind.map(({ reducerMs }) => reducerMs)
  return {
    "total p50": percentile(totals, 0.5), "total p95": percentile(totals, 0.95),
    "reducer p50": percentile(reducers, 0.5), "reducer p95": percentile(reducers, 0.95),
  }
}

function differenceOf(figures: Figures, subtracted: Figures): Figures {
  const names = Object.keys(figures) as (keyof Figures)[]
  return Object.fromEntries(names.map((name) => [name, figures[name] - subtracted[name]])) as unknown as Figures
}

function tableRow(name: string, kind: BatchKind, figures: Figures): string {
  return [name.padEnd(32), kind.padEnd(12), ...Object.values(figures).map((figure: number) => figure.toFixed(2).padStart(12))].join("")
}

function report(timingsOf: ReadonlyMap<BenchmarkTranscript, BatchTiming[]>): string {
  const header = ["ms per batch".padEnd(44), ...["total p50", "total p95", "reducer p50", "reducer p95"].map((name) => name.padStart(12))].join("")
  const rows = (["delta", "tool update"] as const).flatMap((kind) => {
    const figures = (transcript: BenchmarkTranscript) => figuresOf(timingsOf.get(transcript)!, kind)
    return [
      ...TRANSCRIPTS.map((transcript) => tableRow(transcript.name, kind, figures(transcript))),
      tableRow("long minus short", kind, differenceOf(figures(LONG), figures(SHORT))),
    ]
  })
  const load = os.loadavg().map((average) => average.toFixed(1)).join(" ")
  return [`React ${reactVersion} production, Node ${process.version}, ${os.cpus()[0].model}, load average ${load}`, header, ...rows].join("\n")
}

test("a frame batch of streamed events", { timeout: 600_000 }, async () => {
  if (process.env.NODE_ENV !== "production") throw new Error(`Run it with NODE_ENV=production, got ${process.env.NODE_ENV}: React's development build is slower`)
  setUpPage()
  const timingsOf = new Map(TRANSCRIPTS.map((transcript) => [transcript, [] as BatchTiming[]]))
  for (let round = 0; round < ROUNDS; round++) {
    for (const [index, transcript] of TRANSCRIPTS.entries()) {
      timingsOf.get(transcript)!.push(...await measureStream(`bench-${round}-${index}`, transcript))
    }
  }
  console.log(report(timingsOf))
})
