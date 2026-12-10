// The factory core's JSON shapes (the plugin's `core.ts`) with its field names, as `POST /api/factory/call` answers
// them, and the backend's task preview; also the one cost and one duration formatter of every factory view
// (contract gigachad-factory-formatters), shared here because `features/pi` must not import `features/factory`.

import type { Brainstorm } from "./brainstorm"

/** Every action of the core, called as `callFactory(action, params)`. */
export type FactoryActionName =
  | "repos.list" | "repos.add"
  | "branches.list"
  | "settings.get" | "settings.set"
  | "models.get" | "models.set"
  | "config.get" | "config.write"
  | "tasks.list" | "tasks.get" | "tasks.wait" | "tasks.timeline" | "tasks.diff" | "tasks.start"
  | "tasks.approve" | "tasks.retry" | "tasks.cancel" | "tasks.remove" | "tasks.message"
  | "waves.start" | "waves.add" | "waves.get" | "waves.list"
  | "waves.retry" | "waves.approve" | "waves.cancel" | "waves.remove"
  | "decisions.list" | "sessions.cost"
  | "plans.get" | "waves.message"
  | "brainstorm.open" | "brainstorm.get" | "brainstorm.call" | "brainstorm.flush"
  | "contexts.get"

/** Codes of the core's refusals, in the `detail.code` of a failed call. */
export type FactoryErrorCode =
  | "invalid" | "not_found" | "busy" | "refused" | "failed"
  | "factory_plugin_missing" | "factory_restart_required"

/** The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. */
export type FactoryTaskAction = "tasks.approve" | "tasks.retry" | "tasks.cancel" | "tasks.remove" | "tasks.message"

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

/** `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. */
export interface FactoryRepoAdd {
  repo: string
  repos: string[]
}

export type FactoryMergeMode = "auto" | "review"

/** `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. */
export interface FactoryModelList {
  models: string[]
}

/** A started task's role models (`provider/model`), Pi's default where one is missing. */
export interface FactoryModels {
  coder?: string
  reviewer?: string
}

/** The settings a task runs with (the core's `Settings`). */
export interface FactorySettings {
  merge: FactoryMergeMode
  maxRounds: number
  review: boolean
  models: FactoryModels
}

/** The factory's model tiers, smallest first (its `settings.ts` `TIERS`). */
export const FACTORY_TIERS = ["small", "big", "huge"] as const
export type FactoryTier = (typeof FACTORY_TIERS)[number]

/** The model (`provider/model`) of each tier. */
export type FactoryTierModels = Record<FactoryTier, string>

/** The factory's agent roles (its `settings.ts` `ModelRole`). */
export const FACTORY_ROLES = ["coder", "reviewer", "orchestrator", "scout", "architect"] as const
export type FactoryRole = (typeof FACTORY_ROLES)[number]

/** The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. */
export interface FactoryRoles {
  coder: FactoryTier[]
  reviewer: FactoryTier
  orchestrator: FactoryTier
  scout: FactoryTier
  architect: FactoryTier
}

/** A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). */
export interface FactoryResolvedSettings extends Pick<FactorySettings, "merge" | "maxRounds" | "review"> {
  preview: boolean
  models: FactoryTierModels
  roles: FactoryRoles
}

/** What a repo's settings file holds: only the keys set (the core's `StoredSettings`). */
export type FactoryStoredSettings = Partial<Pick<FactorySettings, "merge" | "maxRounds" | "review">> & {
  models?: Partial<FactoryTierModels>
  roles?: Partial<FactoryRoles>
  preview?: boolean
  squash?: boolean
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

/** The factory's task states (its `state.ts`); `reviewing`: gates passed, waiting for the wave's reviewer. */
export type FactoryTaskState = "running" | "waiting_approve" | "waiting_answer" | "blocked" | "merging" | "done" | "cancelled" | "reviewing"

/** Tokens and dollars (rounded to cents) of the coder and the reviews; `input` is uncached input tokens. */
export interface FactoryUsage {
  input: number
  output: number
  cost: number
  cacheRead?: number
  cacheWrite?: number
}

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

/** Settings over the repo's stored ones for one new task. */
export type FactoryTaskOverrides = Partial<Pick<FactorySettings, "merge" | "maxRounds" | "review">> & { models?: Partial<FactoryTierModels> }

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
export type FactoryTaskCommand = "approve" | "retry" | "cancel"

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

/** Where a wave is (the factory's `waves.ts`): waiting for other waves, orchestrating (its orchestrator writes its contracts and tasks), building its tasks, in review, merging, or resting in one of the others. */
export type FactoryWaveStage = "queued" | "orchestrating" | "building" | "reviewing" | "rejected" | "merging" | "waiting_approve" | "merged" | "blocked" | "cancelled"

/** A wave's open points (the core's `PointsSummary`): minors fixed and left, open points of the wave and of its plan. */
export interface FactoryPointsSummary {
  fixed: number
  left: number
  open: number
  planOpen: number
}

/** One declared task of a wave and, once started, its task (`taskId`) and state ("pending" before the start). */
export interface FactoryWaveTask {
  /** The task's id, a pending one's too. */
  id: string
  key: string
  title: string
  after: string[]
  /** Keys of the tasks a started, unfinished task's branch was started on, else []. */
  stackedOn: string[]
  taskId: string | null
  sessionId: string | null
  state: string
  interrupted: boolean
  usage: FactoryUsage | null
  /** Its wall time so far in ms, 0 before it started. */
  time: number
  /** Which of the wave's models its coder runs with. */
  model?: FactoryTier
  /** The tokens its coder's session holds now, null before it has one. */
  context: number | null
}

/** One review of a wave's whole diff. */
export interface FactoryWaveReview {
  round: number
  at: string
  sessionId: string | null
  model: string | null
  verdict: "approved" | "rejected" | "failed"
  status: string
  findings: { severity: "blocker" | "major" | "minor"; file: string; line: number | null; text: string }[]
  usage: FactoryUsage | null
  wallMs: number
}

/** A scout of a wave as a row of its view (the core's `ScoutRow`). */
export interface FactoryScout {
  id: string
  concern: string
  state: "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted"
  usage: FactoryUsage | null
  /** The tokens its session holds now. */
  context: number | null
}

/** A wave as every client sees it (the core's `WaveView`): tasks on one branch, reviewed and merged as a whole. */
export interface FactoryWave {
  id: string
  repo: string
  /** Segments joined by `/`: the prefixes are its track and milestone, the last one the wave (`plugin/m1/w1`). */
  tag: string
  /** The memory_store of the plan the wave belongs to, null without one. */
  plan: string | null
  title: string
  /** The reviewer's instructions. */
  request: string
  /** The declaring Pi session's id. */
  origin: string | null
  createdAt: string
  /** The ids of the waves it waits for while `queued`, `[]` when none. */
  after: string[]
  /** The ids of the unmerged `after` waves whose change its branch was started on, else []. */
  stackedOn: string[]
  stage: FactoryWaveStage
  /** Every stage active now, in the order to show them, several at once possible; `stage` is the stored one. */
  stages: string[]
  /** Only when blocked. */
  reason: "conflict" | "gates" | "dirty" | "infra" | "review_failed" | null
  /** Why the wave is at its stage, when its last stage event says; null otherwise. */
  detail: string | null
  /** Ids of the waves holding files of tasks its orchestrator could not add: it does not review while not empty. */
  heldBy: string[]
  running: boolean
  /** Not resting and no runner. */
  interrupted: boolean
  /** It builds with tasks that can never start, or is queued after a cancelled or removed wave: it rests. */
  stuck: boolean
  /** It waits for the supervisor: interrupted, stuck, or in a stage that needs the user. */
  attention: boolean
  /** The slot its runner waits for (a test slot or an agent slot); absent otherwise. */
  waitingForSlot?: string
  /** The ids of the plan specifications it serves. */
  specifications?: string[]
  tasks: FactoryWaveTask[]
  /** Its scouts while one runs or the wave is orchestrating, else `[]`. */
  scouts: FactoryScout[]
  /** Cancelled tasks are in neither. */
  counts: { total: number; done: number }
  reviews: FactoryWaveReview[]
  gates: { at: string; phase: "review" | "merge"; passed: boolean; wallMs: number; log: string | null }[]
  /** The commit range that reached the target. */
  merge: { at: string; from: string; to: string; ref?: string; commits?: number; subjects?: string[] } | null
  points: FactoryPointsSummary | null
  /** Reviews and tasks, summed; `cost` in dollars. */
  usage: FactoryUsage | null
  /** While its reviewer is at work: the reviewer's last write (ISO), null otherwise. */
  silentSince: string | null
  /** The `waves.*` actions valid now. */
  actions: string[]
}

export type FactoryTreeRowKind = "architect" | "plan" | "wave" | "finished" | "orchestrator" | "reviewer" | "task" | "scout" | "why" | "brainstorm" | "brainstorm-item"
export type FactoryTreeRowType = FactoryRole | "plan" | "wave"
export type FactoryTreeMark = "working" | "done" | "cancelled" | "attention" | "question" | "waiting"

/** How many of a row's tasks or a plan's specifications are done. */
export interface FactoryTreeCount {
  done: number
  total: number
  of: "tasks" | "specifications"
}

/** A plan's map report: pages its stores delivered, hold and cited, and the overview writes. */
export interface FactoryPlanMap {
  pagesDelivered: number
  pagesCurrent: number
  pagesCited: number
  confirms: number
  replacements: number
  refusedWrites: number
}

/** What a click on a tree row opens. */
export interface FactoryTreeDetail {
  kind: "task" | "orchestrator" | "reviewer" | "architect"
  id: string
}

/** One row of the factory tree (the core's `TreeRow`), computed by the factory. */
export interface FactoryTreeRow {
  /** Unique in the whole tree and stable across reads, starting with its group (`now/`, `plans/`, `history/`): open state is keyed on it. */
  id: string
  kind: FactoryTreeRowKind
  mark: FactoryTreeMark | null
  /** In ms. */
  time: number | null
  /** Tokens; null on a row that is no single agent. */
  context: number | null
  tier: FactoryTier | null
  /** On a row that is no single agent, shown where context and tier are. */
  count: FactoryTreeCount | null
  type: FactoryTreeRowType | null
  /** Whole, never cut by the data. */
  name: string
  /** On a titled row (wave, task): the title's text after `prefix`. */
  description: string
  /** The conventional `type(scope)` prefix of a wave's or task's title, `!` kept, colon dropped; "" without one. */
  prefix: string
  /** What moves a wave of `now` or why it waits; "" on every other row. */
  step: string
  facts: string[]
  /** In dollars. */
  cost: number | null
  /** "" = none. */
  status: string
  /** The default open state. */
  open: boolean
  detail: FactoryTreeDetail | null
  /** Only on plan rows whose stores have a map report. */
  map: FactoryPlanMap | null
  rows: FactoryTreeRow[]
}

/** The tree's sums (the core's `TreeHeader`). */
export interface FactoryTreeHeader {
  /** Agents at work now. */
  active: number
  /** In dollars: the session's total. */
  cost: number
  /** In dollars: mean own cost of the done tasks of the averaged plans; null: no done task. */
  costPerTask: number | null
  /** In ms: mean own time of the same tasks; null: none. */
  timePerTask: number | null
  /** In dollars: the averaged plans' whole cost (every agent) over the same tasks; null: none. */
  allInCostPerTask: number | null
  /** In ms, throughput: the averaged plans' durations over the same tasks; null: none. */
  planTimePerTask: number | null
  /** Ended plans the per-task numbers span, up to the factory's window (its size is the factory's choice). */
  averagedPlans: number
}

/** The tree's groups, in the order the panel shows them. */
export const FACTORY_TREE_GROUPS = ["now", "plans", "history"] as const
export type FactoryTreeGroup = (typeof FACTORY_TREE_GROUPS)[number]

/**
 * The factory tree (the core's `factoryTree`), grouped by the factory.
 *
 * - `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
 * - `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
 * - `history`: closed rows, newest end first
 */
export interface FactoryTree {
  header: FactoryTreeHeader
  now: FactoryTreeRow[]
  plans: FactoryTreeRow[]
  history: FactoryTreeRow[]
}

/** One agent of the agents table (the core's `AgentRow`). */
export interface FactoryAgentRow {
  /** `<type>:<id>`. */
  id: string
  type: FactoryRole
  /** ISO, its first call. */
  started: string
  /** Its own working time in ms. */
  time: number
  tier: FactoryTier
  /** Its wave's tag; null outside a wave. */
  wave: string | null
  /** Its own model calls; `cost` in dollars is the cost column. */
  usage: FactoryUsage | null
  context: number | null
  /** Rate 0..1. */
  cacheHit: number | null
  status: string
  active: boolean
  name: string
  description: string
}

/** One sum per agent type of the agents table; `cost` in dollars, `time` in ms. */
export interface FactoryAgentFoot {
  type: FactoryRole
  count: number
  cost: number
  time: number
}

/** `rows` oldest `started` first; `foot` one per type present. */
export interface FactoryAgentTable {
  rows: FactoryAgentRow[]
  foot: FactoryAgentFoot[]
}

/** A wave's orchestrator (the core's `OrchestratorView`). */
export interface FactoryOrchestrator {
  /** The id of the wave it orchestrates: the key of an orchestrator. */
  wave: string
  tag: string
  plan: string
  tier: FactoryTier
  /** `cost` in dollars. */
  usage: FactoryUsage | null
  context: number | null
  /** In ms. */
  time: number
  /** What its running turn does, or the task whose question it answers; null while idle. */
  doing: "orchestrating" | "ruling" | { task: string } | null
  contracts: { name: string; op: unknown }[]
  tasks: { key: string; title: string }[]
  /** Coders' questions; `answer` is "" until answered. */
  questions: { task: string; question: string; answer: string }[]
}

/** One turn of a plan's architect. */
export interface FactoryArchitectTurn {
  id: string
  at: string
  origin: string | null
  state: "running" | "done" | "failed" | "interrupted"
  error: string | null
}

/** A plan's architect (the core's `ArchitectView`). */
export interface FactoryArchitect {
  /** `cost` in dollars. */
  usage: FactoryUsage | null
  context: number | null
  /** In ms. */
  time: number
  /** Oldest first. */
  turns: FactoryArchitectTurn[]
}

/** A plan's own agents: its architect and its scouts (the core's `PlanView`). */
export interface FactoryPlanAgents {
  /** The plan's store. */
  plan: string
  /** Null before the architect's first turn. */
  architect: FactoryArchitect | null
  /** `cost` in dollars. */
  usage: FactoryUsage
  agents: FactoryAgentRow[]
}

/** `waves.list`. */
export interface FactoryWaveList {
  waves: FactoryWave[]
  orchestrators: FactoryOrchestrator[]
  plans: FactoryPlanAgents[]
  tree: FactoryTree
  agents: FactoryAgentTable
  /** The session's brainstorm as `brainstorm.get` answers it; null = not a factory session. */
  brainstorm?: Brainstorm | null
}

/** A review of one task of a wave. */
export type FactoryWaveTaskReview = FactoryWaveReview & { key: string; taskId: string }

/** `waves.get` answers `{ wave: FactoryWaveDetail }`. */
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks"> {
  tasks: (FactoryWaveTask & { request: string; files?: string[] })[]
  /** Oldest first, beside `reviews` (the wave's own passes). */
  taskReviews: FactoryWaveTaskReview[]
  contracts: string[]
}

/** A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. */
export interface FactoryPlanSpecification {
  id: string
  title: string
  /** The primary checkout of its repository. */
  repo: string
  today: string[]
  requirements: string[]
  constraints: string[]
  /** Brainstorm ids; a specification of the same plan here means its wave waits for that one. */
  from: string[]
  cost: number
  waves: string[]
}

/** A declared wave of a plan; `cost` in dollars. */
export interface FactoryPlanWave {
  id: string
  tag: string
  title: string
  stage: FactoryWaveStage
  specifications: string[]
  cost: number
  tasks: { key: string; title: string; state: string; commit: string | null; files: string[] }[]
}

/** `plans.get {plan: <store>}`. */
export interface FactoryPlan {
  plan: string
  stage: "open" | "landed" | "landing_failed"
  /** The last landing; kept until a later one replaces it. */
  landed: { target: string; commit: string; at: string } | null
  /** The last failed landing; cleared by a landing. */
  landingFailure: { reason: string; at: string } | null
  minorsWaves: string[]
  specifications: FactoryPlanSpecification[]
  waves: FactoryPlanWave[]
}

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
  rejected: "rejected",
  merging: "merging",
  waiting_approve: "ready for review",
  merged: "merged",
  blocked: "blocked",
  cancelled: "cancelled",
}

/** A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. */
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string {
  if (wave.interrupted) return "interrupted"
  return wave.stage === "blocked" && wave.reason ? `blocked · ${wave.reason}` : WAVE_STAGE_LABELS[wave.stage]
}

/** Whether a wave cannot move without the user: `rejected`, `blocked`, `waiting_approve` or interrupted. */
export function waveNeedsUser(wave: Pick<FactoryWave, "stage" | "interrupted">): boolean {
  return wave.interrupted || wave.stage === "rejected" || wave.stage === "blocked" || wave.stage === "waiting_approve"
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

const TEN_CENTS = 0.1

/** Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. */
export function formatCost(dollars: number): string {
  return `$${dollars.toFixed(dollars < TEN_CENTS ? 3 : 2)}`
}

/** `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. */
export function formatDuration(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000))
  const seconds = totalSeconds % 60
  const totalMinutes = Math.floor(totalSeconds / 60)
  const minutes = totalMinutes % 60
  const hours = Math.floor(totalMinutes / 60)
  if (totalMinutes === 0) return `${seconds}s`
  if (hours === 0) return `${minutes}m${String(seconds).padStart(2, "0")}s`
  return `${hours}h${String(minutes).padStart(2, "0")}m`
}
