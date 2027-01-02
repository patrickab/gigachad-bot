// What each view reads of the agent factory: the action, its params, the least rest between reads and the notice topics.
// A new read is declared here, `factoryRead` takes no other.
import type { WavesListPart } from "agent-factory/answers"
import type { FactoryTopic } from "../streams/factoryChanges"
import type { FactoryReadAction } from "./factoryReads"

/** The least time between the end of a read a factory notice caused and the next one: a running factory notices all the time. */
const LEAST_REST_MS = 10_000
const ENDED_AGENTS_REST_MS = 30_000
/** A release status changes rarely. */
const RELEASE_REST_MS = 30_000

/** The part of `waves.list` the board and the inbox show. */
const WAVE_ROW_PARTS = ["waveRows"] as const satisfies readonly WavesListPart[]
/** The parts of `waves.list` a session's readers show. */
export const SESSION_WAVE_PARTS = ["waveRows", "activeAgents", "cost", "brainstormRef"] as const satisfies readonly WavesListPart[]
const SESSION_AGENT_PARTS = ["agents"] as const satisfies readonly WavesListPart[]

declare const IS_DECLARED: unique symbol

/** One read a view declares in `FACTORY_VIEWS`. */
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction> {
  readonly action: A
  readonly params: Readonly<Record<string, unknown>>
  readonly restMs: number
  /** The notice topics that outdate the answer; absent, every notice does. */
  readonly topics?: readonly FactoryTopic[]
  readonly [IS_DECLARED]: true
}

function declareRead<A extends FactoryReadAction>(
  action: A,
  params: Record<string, unknown>,
  restMs = LEAST_REST_MS,
  topics?: readonly FactoryTopic[],
): FactoryViewRead<A> {
  return { action, params, restMs, topics } as FactoryViewRead<A>
}

export const FACTORY_VIEWS = {
  /** The board, the task view and the phone's factory, wave and task screens, task starts included: rows, no details. */
  board: {
    tasks: (repo: string) => declareRead("tasks.list", { repo, rows: true }),
    waves: (repo: string) => declareRead("waves.list", { repo, parts: WAVE_ROW_PARTS }),
  },
  /** The older finished tasks, once the user asked for them. */
  olderTasks: {
    tasks: (repo: string) => declareRead("tasks.list", { repo, all: true, rows: true }),
  },
  plansPanel: {
    brainstorm: (repo: string) => declareRead("brainstorm.get", { repo }),
    fastLaneTasks: (repo: string) => declareRead("tasks.list", { repo, rows: true }),
  },
  /** A session's factory work: its top bar, panel and phone view. */
  sessionWork: {
    waves: (sessionId: string) => declareRead("waves.list", { origin: sessionId, parts: SESSION_WAVE_PARTS }),
    /** The session's agents of the last 24 hours, ended ones included: up to hundreds, so read only where they show. */
    agents: (sessionId: string) => declareRead("waves.list", { origin: sessionId, parts: SESSION_AGENT_PARTS }, ENDED_AGENTS_REST_MS),
  },
  /** The inbox's supervisor sessions: every session's waves in one read, as rows that name their session. */
  inbox: {
    waves: () => declareRead("waves.list", { parts: WAVE_ROW_PARTS }),
  },
  releaseIndicator: {
    // Without a `repo` the factory takes the backend's checkout, wherever it lies on this machine.
    status: () => declareRead("release.status", {}, RELEASE_REST_MS, ["release"]),
  },
  /** An agent's page, read on opening: the whole history of its `scope`, e.g. `{ id: waveId }`. */
  agentWindow: {
    waves: (scope: Record<string, string>) => declareRead("waves.list", { ...scope, all: true }),
  },
}
