// Runs many test files in one worker, each as if it had the worker for itself: every file gets fresh modules of the app, its own
// mocks and an unchanged browser, while jsdom, React and the other packages stay loaded, which is most of what a file costs.
// - vitest.config.ts turns `isolate` off, so that vitest keeps the worker. Set here for the loop inside the worker, it makes
//   vitest drop the mocks and evaluated modules before each file. Node keeps the packages, which vitest does not evaluate
// - What a file changes on the globals, on their classes and prototypes or on the objects of `CHANGEABLE_OBJECTS` is undone after
//   it, also what it adds; its listeners on window, document and the page's elements are removed: a module of the app that listens has no end of its own
// - A step of this that fails fails the file it belongs to, and the others still run
// - Tested by __tests__/sharedWorker.test.ts
// - Not undone: state inside a package, and work still running when its file ends. A file must await what it starts
import { TestRunner, vi } from "vitest"

type RunnerFile = Parameters<TestRunner["onCollectStart"]>[0]
type RunnerSuite = Parameters<TestRunner["onAfterRunSuite"]>[0]
type Undo = () => void

const MAX_FRAME_ROUNDS = 20
const IMPORTS_END_WITHIN_MS = 30_000

export default class SharedWorkerRunner extends TestRunner {
  private undoFile: Undo[] | null = null
  /** Of the environment: a file in the node environment may stub a `document`. */
  private hasPage = false

  constructor(config: ConstructorParameters<typeof TestRunner>[0]) {
    super(config)
    config.isolate = true
  }

  override onCollectStart(file: RunnerFile) {
    this.hasPage = typeof document !== "undefined"
    if (this.hasPage) waitingFrames()
    this.undoFile = [undoAssignments(), ...changeableObjects().map(undoChangesOf), ...recordListeners(), ...recordTimers()]
    return super.onCollectStart(file)
  }

  /** The last moment at which an error still counts for its file. */
  override async onAfterRunSuite(suite: RunnerSuite) {
    if (suite.file === suite) {
      const errors = await this.endFile()
      if (errors.length > 0) {
        suite.result = { ...suite.result, state: "fail", errors: [...(suite.result?.errors ?? []), ...errors.map(reported)] }
      }
    }
    await super.onAfterRunSuite(suite)
  }

  override async onAfterRunFiles() {
    super.onAfterRunFiles()
    // Only a file that ran no test is still open here: it did not load, or all of it is skipped
    for (const error of await this.endFile()) console.error(error)
  }

  /** Undoes what the file left behind, once. Returns the errors of the steps that failed. */
  private async endFile(): Promise<unknown[]> {
    const undoFile = this.undoFile
    if (!undoFile) return []
    this.undoFile = null
    const steps = [
      () => vi.restoreAllMocks(),
      () => vi.useRealTimers(),
      // An import that ends after the next file's reset would hand it this file's module instead of its mock
      importsEnd,
      () => vi.unstubAllEnvs(),
      () => vi.unstubAllGlobals(),
      ...(this.hasPage ? [() => runWaitingFrames(waitingFrames())] : []),
      ...undoFile.reverse(),
      ...(this.hasPage ? [emptyPage] : []),
    ]
    const errors: unknown[] = []
    for (const step of steps) {
      try {
        await step()
      } catch (error) {
        errors.push(...(error instanceof AggregateError ? error.errors : [error]))
      }
    }
    return errors
  }
}

/** No test's time limit counts any more here: an import that never ends would stop the worker without naming the file. */
async function importsEnd() {
  let timer: ReturnType<typeof setTimeout> | undefined
  const limit = new Promise<never>((_resolve, reject) => {
    const error = new Error(`An import of this test file did not end within ${IMPORTS_END_WITHIN_MS / 1000} s`)
    timer = setTimeout(() => reject(error), IMPORTS_END_WITHIN_MS)
  })
  try {
    await Promise.race([vi.dynamicImportSettled(), limit])
  } finally {
    clearTimeout(timer)
  }
}

function reported(error: unknown) {
  const { name, message, stack } = error instanceof Error ? error : new Error(String(error))
  return { name, message, stack }
}

const CHANGEABLE_OBJECTS = ["document", "navigator", "performance", "crypto", "history", "location", "screen"]

/** The objects a test may change to stand in for a browser: also all classes, for their static members, and their prototypes. */
function changeableObjects(): object[] {
  const values = globalThis as Record<string, unknown>
  const isObject = (value: unknown): value is object => (typeof value === "object" && value !== null) || typeof value === "function"
  const classes = Object.getOwnPropertyNames(globalThis)
    .filter((name) => /^[A-Z]/.test(name))
    .map((name) => values[name])
    .filter(isObject)
  const prototypes = classes.map((value) => (value as { prototype?: unknown }).prototype).filter(isObject)
  const objects = CHANGEABLE_OBJECTS.map((name) => values[name]).filter(isObject)
  return [...new Set([globalThis, ...objects, ...pageElements(), ...classes, ...prototypes])]
}

/** The elements that live as long as the worker. */
function pageElements(): HTMLElement[] {
  return typeof document === "undefined" ? [] : [document.documentElement, document.head, document.body]
}

function undoChangesOf(object: object): Undo {
  const before = Object.getOwnPropertyDescriptors(object) as Record<PropertyKey, PropertyDescriptor>
  return () => restore(object, before)
}

function restore(object: object, before: Record<PropertyKey, PropertyDescriptor>) {
  const kept: PropertyKey[] = []
  for (const key of Reflect.ownKeys(object)) {
    if (!Object.hasOwn(before, key) && !Reflect.deleteProperty(object, key)) kept.push(key)
  }
  for (const key of Reflect.ownKeys(before)) {
    const now = Object.getOwnPropertyDescriptor(object, key)
    const { value, get, set } = before[key]
    const isSame = now && Object.is(now.value, value) && now.get === get && now.set === set
    if (!isSame && !Reflect.defineProperty(object, key, before[key])) kept.push(key)
  }
  if (kept.length > 0) {
    throw new Error(`This test file changed ${kept.map(String).join(", ")} for good, also for the files after it: define it with \`configurable: true\``)
  }
}

/** For the window's properties: vitest keeps what is assigned to one behind its getter, where the descriptor does not change. */
function undoAssignments(): Undo {
  const names = Object.entries(Object.getOwnPropertyDescriptors(globalThis)).filter(([, { get, set }]) => get && set).map(([name]) => name)
  const values = globalThis as Record<string, unknown>
  const before = names.map((name) => values[name])
  return () => names.forEach((name, index) => {
    if (!Object.is(values[name], before[index])) values[name] = before[index]
  })
}

/** Records what is added to window, document and the page's elements from now on. The functions put in place go with the file's other changes. */
function recordListeners(): Undo[] {
  if (typeof document === "undefined") return []
  return [window, document, ...pageElements()].map((target: EventTarget) => {
    const add = target.addEventListener
    const remove = target.removeEventListener
    const added: Parameters<typeof add>[] = []
    target.addEventListener = (...listener: Parameters<typeof add>) => {
      added.push(listener)
      add.apply(target, listener)
    }
    return () => added.forEach((listener) => remove.apply(target, listener))
  })
}

type Frames = Map<number, FrameRequestCallback>

/**
 * The animation frames that wait, recorded from the worker's first file on: a package keeps the function it found when loaded.
 */
function waitingFrames(): Frames {
  const worker = globalThis as { __waitingFrames?: Frames }
  if (worker.__waitingFrames) return worker.__waitingFrames

  const waiting: Frames = new Map()
  const { requestAnimationFrame, cancelAnimationFrame } = globalThis
  globalThis.requestAnimationFrame = (onFrame) => {
    const frame = requestAnimationFrame((time) => {
      waiting.delete(frame)
      onFrame(time)
    })
    waiting.set(frame, onFrame)
    return frame
  }
  globalThis.cancelAnimationFrame = (frame) => {
    waiting.delete(frame)
    cancelAnimationFrame(frame)
  }
  return (worker.__waitingFrames = waiting)
}

/**
 * Runs the frames that still wait, and those they ask for, instead of dropping them.
 *
 * - jsdom has one timer for all frames, possibly a fake one of the file, and starts it anew only once no frame waits
 * - framer-motion asks for no further frame while it waits for one
 */
function runWaitingFrames(waiting: Frames) {
  const errors: unknown[] = []
  for (let round = 0; round < MAX_FRAME_ROUNDS && waiting.size > 0; round++) {
    const frames = [...waiting]
    frames.forEach(([frame]) => cancelAnimationFrame(frame))
    for (const [, onFrame] of frames) {
      try {
        onFrame(performance.now())
      } catch (error) {
        errors.push(error)
      }
    }
  }
  if (waiting.size > 0) {
    for (const frame of [...waiting.keys()]) cancelAnimationFrame(frame)
    errors.push(new Error("This test file leaves an animation that never stops asking for frames: end it in the test"))
  }
  if (errors.length > 0) throw new AggregateError(errors)
}

/** Records the timers started from now on: a stream of the app that reconnects would do so in the next file's fake backend. */
function recordTimers(): Undo[] {
  const { setTimeout, setInterval, clearTimeout, clearInterval } = globalThis
  const timeouts = new Set<ReturnType<typeof setTimeout>>()
  const intervals = new Set<ReturnType<typeof setInterval>>()
  globalThis.setTimeout = recording(setTimeout, timeouts)
  globalThis.setInterval = recording(setInterval, intervals)
  return [() => timeouts.forEach((timer) => clearTimeout(timer)), () => intervals.forEach((timer) => clearInterval(timer))]
}

function recording<Start extends typeof setTimeout | typeof setInterval>(start: Start, started: Set<ReturnType<Start>>): Start {
  const record = (...args: Parameters<Start>) => {
    const timer = Reflect.apply(start, globalThis, args) as ReturnType<Start>
    started.add(timer)
    return timer
  }
  // Also what hangs on the function, such as its promisified form
  return Object.defineProperties(record, Object.getOwnPropertyDescriptors(start)) as unknown as Start
}

function emptyPage() {
  for (const element of pageElements()) {
    for (const { name } of [...element.attributes]) element.removeAttribute(name)
  }
  document.head.replaceChildren()
  document.body.replaceChildren()
  window.localStorage?.clear()
  window.sessionStorage?.clear()
  window.history.replaceState(null, "", "/")
}
