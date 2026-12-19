// The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost and one
// duration formatter of every factory view (contract gigachad-factory-formatters), shared here because `features/pi` must not
// import `features/factory`.
// - Unknown numbers: the factory answers an unknown cost, time or token count as null or absent, never 0; every formatter
//   takes it and renders `UNKNOWN_MARK` through `formatKnown`, never 0 and never a crash
// - `waves.list`, `plans.get` and their parts (waves, reviews, scouts, points, usage, tree, agents) and their enumerations are the
//   factory release's (`agent-factory/answers`, the committed copy in `lib/factory-answers`, contract factory-answer-types): the `Factory*` names here are aliases, never copies
// - Type imports only, so the bundle carries none of the release; a runtime list of an enumeration is a record keyed by its type
// - Hand-written: what the release does not publish (the action catalogue, error codes, tasks, settings, config, timeline,
//   contexts, `waves.get`, `waves.message` and `release.status`), the backend's task preview, stage labels and the formatters

import type {
  AgentLaunch, AgentRow, AgentTable, ArchitectTurnView, ArchitectView, BrainstormAnswer, FactoryTree as FactoryTreeAnswer, ModelRole,
  OrchestratorView, PlanAnswer, PlanMap, PlanView, PointsSummary, Roles, ScoutRow, State, Tier, TreeCount, TreeHeader, TreeMark, TreeRow,
  TreeRowKind, TreeRowType, TaskRole, Usage, WaveReview, WaveStage, WaveState, WaveView, WavesListAnswer,
} from "agent-factory/answers"

/** Every action of the core, called as `callFactory(action, params)`. */
export type FactoryActionName =
  | "repos.list" | "repos.add"
  | "branches.list"
  | "settings.get" | "settings.set"
  | "models.get" | "models.set"
  | "config.get" | "config.write"
  | "tasks.list" | "tasks.get" | "tasks.wait" | "tasks.timeline" | "tasks.diff" | "tasks.start"
  | "tasks.retry" | "tasks.cancel" | "tasks.remove" | "tasks.message"
  | "waves.start" | "waves.add" | "waves.get" | "waves.list" | "waves.table"
  | "waves.retry" | "waves.cancel" | "waves.remove"
  | "decisions.list" | "sessions.cost"
  | "plans.get" | "waves.message"
  | "brainstorm.open" | "brainstorm.get" | "brainstorm.call" | "brainstorm.flush"
  | "contexts.get" | "scouts.get" | "insights"
  | "release.status" | "release.promote"
  | "map.agentView"

/** Codes of a failed call, in its `detail.code`: the core's refusals and pi-host's own `factory_plugin_missing`. */
export type FactoryErrorCode =
  | "invalid" | "not_found" | "busy" | "refused" | "failed"
  | "factory_plugin_missing"

/** The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. */
export type FactoryTaskAction = "tasks.retry" | "tasks.cancel" | "tasks.remove" | "tasks.message"

/** A JSON schema of one parameter of an action, the keys the core uses. */
export interface FactoryParamSchema {
  type?: string
  description?: string
  enum?: string[]
  minimum?: number
  maximum?: number
  properties?: Record<string, FactoryParamSchema>
}

/** One action of the core's `ACTIONS`: what it does, its parameters, whether it changes anything. */
export interface FactoryActionSpec {
  summary: string
  params: { type: "object"; required: string[]; properties: Record<string, FactoryParamSchema> }
  mutates: boolean
  hostOnly: boolean
}

/** `GET /api/factory/actions`: the core's `ACTIONS`. */
export interface FactoryActions {
  actions: Partial<Record<FactoryActionName, FactoryActionSpec>>
}

/** The factory's own repository: `release.status` and `release.promote` compare and promote its master. */
export const FACTORY_REPO = "/home/noob/git/agent-factory"

/** A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). */
export interface FactoryPromotion {
  repo: string
  /** The release current when it started, null without one. */
  from: string | null
  /** The master head it promotes. */
  to: string
  state: "running" | "ok" | "failed"
  startedAt: string
  endedAt: string | null
  /** Path of the promotion's output. */
  log: string
  error: string | null
}

/** `release.status`: the release the factory runs against its master, what runs, the last promotion. */
export interface FactoryReleaseStatus {
  /** The release's commit, null before the first promotion. */
  current: string | null
  promotedAt: string | null
  master: string
  behind: boolean
  /** Commits of master not in `current`; `commits` holds the subjects of the newest ten. */
  ahead: number
  commits: string[]
  running: { tasks: number; waves: number }
  promoting: boolean
  /** Behind, nothing running and no promotion running. */
  canPromote: boolean
  lastPromotion: FactoryPromotion | null
}

/** `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. */
export interface FactoryRepoAdd {
  repo: string
  repos: string[]
}

/** `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. */
export interface FactoryModelList {
  models: string[]
}

/** The settings a task runs with (the core's `Settings`); each launch's model is recorded on its agent, not here. */
export interface FactorySettings {
  maxRounds: number
}

export type FactoryTier = Tier

/** The factory's tiers, smallest first; keyed by `Tier` so a tier the factory adds or drops fails the type check. */
const TIER_ORDER: Record<FactoryTier, true> = { mini: true, small: true, big: true, huge: true }
export const FACTORY_TIERS = Object.keys(TIER_ORDER) as FactoryTier[]

/** The model (`provider/model`) of each tier. */
export type FactoryTierModels = Record<FactoryTier, string>

export type FactoryRole = ModelRole

/** The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. */
export type FactoryRoles = Roles

/** A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). */
export interface FactoryResolvedSettings extends Pick<FactorySettings, "maxRounds"> {
  preview: boolean
  models: FactoryTierModels
  roles: FactoryRoles
}

/** What a repo's settings file holds: only the keys set (the core's `StoredSettings`). */
export type FactoryStoredSettings = Partial<Pick<FactorySettings, "maxRounds">> & {
  models?: Partial<FactoryTierModels>
  roles?: Partial<FactoryRoles>
  preview?: boolean
  fixMinors?: boolean
}

/** `settings.get` and `settings.set`. */
export interface FactoryRepoSettings {
  stored: FactoryStoredSettings
  resolved: FactoryResolvedSettings
  defaults: FactoryResolvedSettings
}

/** `config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from. */
export interface FactoryConfig {
  exists: boolean
  text: string | null
  draft: string | null
  source: string[]
}

export type FactoryTaskState = State

/** Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. */
export type FactoryUsage = Usage

/** An agent's recorded launch: the tier picked, the model it resolved to, the thinking level. */
export type FactoryAgentLaunch = AgentLaunch

/** A task as every client sees it (the core's `TaskView`). */
export interface FactoryTask {
  id: string
  /** `contexts.get` handles of the task's agents: coder `<role>:<id>` (e.g. `documenter:<id>`), reviewer `reviewer:<wave or id>`. */
  contextHandles: { coder: string; reviewer: string }
  /** Path of the repo's primary checkout. */
  repo: string
  worktree: string
  /** The task's branch. */
  branch: string
  title: string
  /** Segments joined by `/`: a login or system user alone, or, in a wave, the wave's tag (`plugin/m1/w1`). */
  tag: string
  /** The memory_store of the plan the task belongs to, null without one. */
  plan: string | null
  /** The id of the wave the task belongs to, null outside a wave. */
  wave: string | null
  /** The coder's open question while the state is `waiting_answer`, else null. */
  question: string | null
  createdAt: string
  sessionId: string
  sessionPath: string | null
  /** Null before the task's first `factory-state` entry. */
  state: FactoryTaskState | null
  round: number | null
  reason: string | null
  /** Timestamp of the last `factory-state` entry. */
  at: string | null
  /** A live runner holds the task. */
  running: boolean
  /** The state is `running` or `merging` but no runner lives. */
  interrupted: boolean
  /** The task actions the core would accept now: a client offers exactly these. */
  actions: FactoryTaskAction[]
  settings: FactorySettings | null
  usage: FactoryUsage | null
  /** The commit the task's last merge landed, null before one: deleting the task reverts it. */
  merged: string | null
}

/** The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`). */
export type FactoryListedTask = Pick<
  FactoryTask, "id" | "title" | "plan" | "wave" | "question" | "createdAt" | "state" | "reason" | "at" | "running" | "interrupted" | "usage" | "merged"
> & {
  role: TaskRole
  contextHandles: Pick<FactoryTask["contextHandles"], "coder">
  /** The coder's recorded launch; null before the task's first `factory-task` entry. */
  agents: { coder: FactoryAgentLaunch } | null
}

/** `tasks.list`. */
export interface FactoryTaskList {
  tasks: FactoryListedTask[]
}

/** Settings over the repo's stored ones for one new task. */
export type FactoryTaskOverrides = Partial<Pick<FactorySettings, "maxRounds">> & { models?: Partial<FactoryTierModels> }

/** The params of `tasks.start`. */
export interface FactoryTaskStart {
  repo: string
  title: string
  request: string
  overrides?: FactoryTaskOverrides
  /** Omitted: the backend tags the task with the requesting login. */
  tag?: string
}

/** Transitions the core takes with the task id alone (`tasks.<command>`). */
export type FactoryTaskCommand = "retry" | "cancel"

/** The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it branched off its target. */
export interface FactoryTaskDiff {
  base: string
  diff: string
  files: { path: string; added: number; removed: number }[]
}

/** `tasks.remove`: the removed id and, under `force`, what work it dropped. */
export interface FactoryTaskRemoval {
  removed: string
  dropped: string | null
}

export interface FactoryPreview {
  state: "starting" | "ready" | "failed" | "stopped"
  url: string | null
  error: string | null
}

export type FactoryRoundTrigger = "start" | "hooks" | "gates" | "review" | "protected" | "message" | "retry" | "conflict" | "tests"

export type FactoryGatePhase = "hooks" | "gates" | "merge_gates" | "after_merge"

export type FactoryReviewStatus = "ok" | "malformed" | "timeout" | "aborted" | "failed" | "no_diff"

export interface FactoryReviewFinding {
  file: string
  line: number | null
  severity: "blocker" | "major" | "minor"
  text: string
}

export interface FactoryReviewUsage {
  input: number
  output: number
  cacheRead: number
  cacheWrite: number
  cost: number
}

/** `data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text. */
export interface FactoryTimelineData {
  task: {
    title: string
    request: string
    settings: FactorySettings
    branch: string
    mainBranch: string
    baseSha: string
  }
  round: { round: number; trigger: FactoryRoundTrigger }
  gate: {
    round: number
    phase: FactoryGatePhase
    argv: string[]
    exitCode: number | null
    killed: boolean
    durationMs: number
    outputTail: string
  }
  review: {
    round: number
    status: FactoryReviewStatus
    approved: boolean
    findings: FactoryReviewFinding[]
    model: string | null
    sessionFile: string | null
    usage: FactoryReviewUsage
    wallMs: number
  }
  merge: { ok: boolean; commit: string | null; error: string | null; depsSynced: boolean }
  state: { state: FactoryTaskState; round: number; reason: string }
  coder: { text: string }
  user: { text: string }
  /** The coder asked the user (`factory_ask_supervisor`); the next message answers it. */
  question: { text: string }
}

export type FactoryTimelineKind = keyof FactoryTimelineData

/** One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`. */
export type FactoryTimelineEntry = {
  [Kind in FactoryTimelineKind]: { at: string; kind: Kind; data: FactoryTimelineData[Kind] }
}[FactoryTimelineKind]

/** `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. */
export interface FactoryTimeline {
  entries: FactoryTimelineEntry[]
  next: number
}

/** Where a wave is: a rejected wave is `blocked` with reason `rejected`. */
export type FactoryWaveStage = WaveStage
/** A wave's open points: minors fixed and left, open points of the wave and of its plan. */
export type FactoryPointsSummary = PointsSummary
/** One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). */
export type FactoryWaveTask = WaveView["tasks"][number]
/** One review of a wave's whole diff; its model is `agent.model`. */
export type FactoryWaveReview = WaveReview
/** A scout of a wave as a row of its view. */
export type FactoryScout = ScoutRow
/** A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. */
export type FactoryWave = WaveView

export type FactoryTreeRowKind = TreeRowKind
export type FactoryTreeRowType = TreeRowType
export type FactoryTreeMark = TreeMark
/** How many of a row's tasks or a plan's specifications are done. */
export type FactoryTreeCount = TreeCount
/** A plan's map report: pages its stores delivered, hold and cited, and the overview writes. */
export type FactoryPlanMap = PlanMap
/** What a click on a tree row opens. */
export type FactoryTreeDetail = NonNullable<TreeRow["detail"]>
/** One row of the factory tree, computed by the factory; its `id` starts with its group and keys its open state. */
export type FactoryTreeRow = TreeRow
/** The tree's sums: dollars and ms per done task of the averaged plans. */
export type FactoryTreeHeader = TreeHeader
/**
 * The factory tree, grouped by the factory.
 *
 * - `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
 * - `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
 * - `history`: closed rows, newest end first
 */
export type FactoryTree = FactoryTreeAnswer
/** The groups of tree rows; `unknown` lists what the tree's numbers could not know. */
export type FactoryTreeGroup = Exclude<keyof FactoryTree, "header" | "unknown">

/** The tree's groups in the order the panel shows them; keyed by every group so one the factory adds fails the type check. */
const TREE_GROUP_ORDER: Record<FactoryTreeGroup, true> = { now: true, plans: true, history: true }
export const FACTORY_TREE_GROUPS = Object.keys(TREE_GROUP_ORDER) as FactoryTreeGroup[]

/** One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. */
export type FactoryAgentRow = AgentRow
/** One sum per agent type of the agents table; `cost` in dollars, `time` in ms. */
export type FactoryAgentFoot = AgentTable["foot"][number]
/** `rows` oldest `started` first; `foot` one per type present. */
export type FactoryAgentTable = AgentTable
/** A wave's orchestrator; `wave` (its wave's id) is its key. */
export type FactoryOrchestrator = OrchestratorView
/** One turn of a plan's architect. */
export type FactoryArchitectTurn = ArchitectTurnView
/** A plan's architect. */
export type FactoryArchitect = ArchitectView
/** A plan's own agents: its architect and its scouts. */
export type FactoryPlanAgents = PlanView
/** An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored before it. */
export type FactoryVersioned<Answer extends { version: number }> = Omit<Answer, "version"> & { version?: number }
/** `waves.list`; `brainstorm` is null outside a factory session. */
export type FactoryWaveList = FactoryVersioned<Omit<WavesListAnswer, "brainstorm">> & { brainstorm: FactoryVersioned<BrainstormAnswer> | null }

/** A review of one task of a wave. */
export type FactoryWaveTaskReview = FactoryWaveReview & { key: string; taskId: string }

/** `waves.get` answers `{ wave: FactoryWaveDetail }`. */
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks"> {
  tasks: (FactoryWaveTask & { request: string; files?: string[] })[]
  /** Oldest first, beside `reviews` (the wave's own passes). */
  taskReviews: FactoryWaveTaskReview[]
  contracts: string[]
}

/** `plans.get {plan: <store>}`. */
export type FactoryPlan = FactoryVersioned<PlanAnswer>
/** A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. */
export type FactoryPlanSpecification = PlanAnswer["specifications"][number]
/** A declared wave of a plan; `cost` in dollars. */
export type FactoryPlanWave = WaveState

/** `waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open. */
export interface FactoryWaveMessage {
  wave: FactoryWave
  question: string | null
}

const WAVE_STAGE_LABELS: Record<FactoryWaveStage, string> = {
  queued: "queued",
  orchestrating: "orchestrating",
  building: "building",
  reviewing: "reviewing",
  merging: "merging",
  merged: "merged",
  blocked: "blocked",
  cancelled: "cancelled",
}

/** A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. */
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string {
  if (wave.interrupted) return "interrupted"
  return wave.stage === "blocked" && wave.reason ? `blocked · ${wave.reason}` : WAVE_STAGE_LABELS[wave.stage]
}

/**
 * Whether a pi-host `sessions_changed` notice may concern the factory: one of its paths lies under a `/factory/`
 * directory (task and wave records, runner locks, task sessions), or it names none (pi-host could not tell what changed).
 */
export function concernsFactory(event: { type: string; sessionPaths?: unknown }): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = event.sessionPaths
  if (!Array.isArray(paths) || paths.length === 0) return true
  return paths.some((path) => typeof path === "string" && path.includes("/factory/"))
}

/** One part of a recorded first context: `stable` = system prompt part, else first message part; `tokens` = ceil(chars / 4). */
export interface FactoryContextPart {
  name: string
  source: string
  stable: boolean
  chars: number
  tokens: number
  text: string
}

/** One recorded launch of an agent; `cacheShare` 0..1 of its first request's input read from cache, null when unknown. */
export interface FactoryAgentContext {
  role: string
  at: string
  parts: FactoryContextPart[]
  cacheShare: number | null
}

/** `contexts.get` (params `{agent: "<type>:<id>"}`): the agent's launches oldest first, [] when none was recorded. */
export interface FactoryContexts {
  agent: string
  contexts: FactoryAgentContext[]
}

/** What a view shows for a number the factory does not know: never 0. */
export const UNKNOWN_MARK = "?"

/** A cost, time or token count as the factory answers it: null or absent while unknown. */
export type MaybeKnown = number | null | undefined

/** `format(value)`, or `UNKNOWN_MARK` for an unknown value. */
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string {
  return value === null || value === undefined ? UNKNOWN_MARK : format(value)
}

const TEN_CENTS = 0.1

/** Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. */
export function formatCost(dollars: MaybeKnown): string {
  return formatKnown(dollars, (known) => `$${known.toFixed(known < TEN_CENTS ? 3 : 2)}`)
}

/** `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. */
export function formatDuration(ms: MaybeKnown): string {
  return formatKnown(ms, (known) => {
    const totalSeconds = Math.max(0, Math.floor(known / 1000))
    const seconds = totalSeconds % 60
    const totalMinutes = Math.floor(totalSeconds / 60)
    const minutes = totalMinutes % 60
    const hours = Math.floor(totalMinutes / 60)
    if (totalMinutes === 0) return `${seconds}s`
    if (hours === 0) return `${minutes}m${String(seconds).padStart(2, "0")}s`
    return `${hours}h${String(minutes).padStart(2, "0")}m`
  })
}
