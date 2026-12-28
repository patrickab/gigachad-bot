// The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost,
// duration and token format and the words for a task's state of every factory view (contract gigachad-factory-formatters),
// shared here because `features/pi` may import nothing of `features/factory` but its panel.
// - Unknown numbers: the factory answers an unknown cost, time or token count as null or absent, never 0; every formatter
//   takes it and renders `UNKNOWN_MARK` through `formatKnown`, never 0 and never a crash
// - Tasks, their timeline, settings, `waves.list`, `plans.get`, `release.status`, their parts and enumerations, and the action
//   names are the factory release's (`agent-factory/answers` and `action-names`, the committed copies in `lib/factory-answers`,
//   contract factory-answer-types): the `Factory*` names here are aliases, never copies
// - A value only an older factory stored (tasks outlive releases) is added to the published type and named as such
// - Type imports only, so the bundle carries none of the release; a runtime list of an enumeration is a record keyed by its type
// - Hand-written: what the release does not publish (error codes, the settings and config answers, `waves.get` and
//   `waves.message`), stage labels and the formatters
// - The backend's own routes (task diff, task preview) alias the generated schema (`generated/openapi.ts`)

import type {
  AgentRow, BrainstormAnswer, FactoryTree as FactoryTreeAnswer, OrchestratorView, PlanAnswer, Roles, SettingsSource, State, Tier,
  GatePhase, Promotion, TaskListRow, ReleaseStatus, ResolvedSettings, ReviewStatus, RoundTrigger, ScoutView, Settings, StoredSettings, TaskActionName,
  TaskView, TimelineData, TimelineKind, Usage, WaveListRow, WaveReview, WaveStage, WaveState, WaveView, WavesListAnswer, WavesListParts,
} from "agent-factory/answers"
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

export type { FactoryActionName } from "@/lib/factory-answers/action-names"

/** The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. */
export type FactoryTaskAction = TaskActionName

/** The factory's own repository: `release.status` and `release.promote` compare and promote its master. */
export const FACTORY_REPO = "/home/noob/git/gigachad-bot"

/** A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). */
export type FactoryPromotion = Promotion
/** `release.status`: the release the factory runs against its master, what runs, the last promotion. */
export type FactoryReleaseStatus = ReleaseStatus

/** `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. */
export interface FactoryRepoAdd {
  repo: string
  repos: string[]
}

/** `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. */
export interface FactoryModelList {
  models: string[]
}

/** The settings a task runs with; each launch's model is recorded on its agent, not here. */
export type FactorySettings = Settings

export type FactoryTier = Tier

/** The factory's tiers, smallest first; keyed by `Tier` so a tier the factory adds or drops fails the type check. */
const TIER_ORDER: Record<FactoryTier, true> = { cheap: true, mini: true, small: true, big: true, huge: true }
export const FACTORY_TIERS = Object.keys(TIER_ORDER) as FactoryTier[]

/** The model (`provider/model`) of each tier. */
export type FactoryTierModels = Record<FactoryTier, string>

/** The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. */
export type FactoryRoles = Roles

/** A repo's settings over the defaults, with `preview`, which only gigachad reads. */
export type FactoryResolvedSettings = ResolvedSettings
/** What a repo's settings file holds: only the keys set. */
export type FactoryStoredSettings = StoredSettings

/** `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. */
export interface FactoryRepoSettings {
  stored: FactoryStoredSettings
  resolved: FactoryResolvedSettings
  defaults: FactoryResolvedSettings
  source: SettingsSource | null
}

/** `config.form`: every key of the repo's `factory.yaml` with its value, or a draft of one; `config.save` takes the changes. */
export type { ConfigForm, FormChange, ShownField } from "agent-factory/answers"

/** `config.get`: whether the repo has a `factory.yaml`. */
export interface FactoryConfig {
  exists: boolean
}

export type FactoryTaskState = State

/** A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`. */
export type FactoryShownState = FactoryTaskState | "starting" | "interrupted" | "unknown"

export const TASK_STATE_LABELS: Record<FactoryShownState, string> = {
  starting: "Launching session",
  running: "Working",
  waiting_answer: "Waiting for supervisor",
  reviewing: "In wave review",
  blocked: "Blocked",
  interrupted: "Interrupted",
  merging: "Merging",
  done: "Done",
  cancelled: "Cancelled",
  unknown: "Unknown state",
}

const isShownState = (state: string): state is FactoryShownState => Object.hasOwn(TASK_STATE_LABELS, state)

/** A task state's words in lower case for compact views; text that names no task state stays as it is. */
export function compactStateLabel(state: string): string {
  return isShownState(state) ? TASK_STATE_LABELS[state].toLowerCase() : state
}

/** Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. */
export type FactoryUsage = Usage

/**
 * A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are rows too.
 * What it lacks (branch, session, last message) is in `FactoryTaskDetail`.
 */
export type FactoryTask = TaskListRow
/** `tasks.get`: the whole task, also a row of it. */
export type FactoryTaskDetail = TaskView

/** `tasks.list`. */
export interface FactoryTaskList {
  tasks: FactoryTask[]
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

/** `tasks.remove`: the removed id and, under `force`, what work it dropped. */
export interface FactoryTaskRemoval {
  removed: string
  dropped: string | null
}

export type FactoryPreview = Schemas["Preview"]

/** What opened a round; `hooks` only in rounds an older factory stored. */
export type FactoryRoundTrigger = RoundTrigger | "hooks"
/** What a gate step ran for; `hooks` only from an older factory. */
export type FactoryGatePhase = GatePhase | "hooks"
/** How a review ended; `timeout` only from an older factory. */
export type FactoryReviewStatus = ReviewStatus | "timeout"

/** `data` of each timeline entry kind, with the values only an older factory stored. */
export type FactoryTimelineData = Omit<TimelineData, "round" | "gate" | "review"> & {
  round: Omit<TimelineData["round"], "trigger"> & { trigger: FactoryRoundTrigger }
  gate: Omit<TimelineData["gate"], "phase"> & { phase: FactoryGatePhase }
  review: Omit<TimelineData["review"], "status"> & { status: FactoryReviewStatus }
}

export type FactoryTimelineKind = TimelineKind

/** One entry of a task's timeline, discriminated on `kind`. */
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
/** One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). */
export type FactoryWaveTask = WaveView["tasks"][number]
/** One review of a wave's whole diff; its model is `agent.model`. */
export type FactoryWaveReview = WaveReview
/** A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. */
export type FactoryWave = WaveView

/**
 * The factory tree, grouped by the factory.
 *
 * - `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
 * - `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
 * - `history`: closed rows, newest end first
 */
export type FactoryTree = FactoryTreeAnswer

/** One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. */
export type FactoryAgentRow = AgentRow
export type FactoryScout = ScoutView
/** A wave's orchestrator; `wave` (its wave's id) is its key. */
export type FactoryOrchestrator = OrchestratorView
/** An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored before it. */
export type FactoryVersioned<Answer extends { version: number }> = Omit<Answer, "version"> & { version?: number }
/** `waves.list`; `brainstorm` is null outside a factory session. */
export type FactoryWaveList = FactoryVersioned<Omit<WavesListAnswer, "brainstorm" | "workspaces">> & { brainstorm: FactoryVersioned<BrainstormAnswer> | null }
/** A wave as one line of a listing, part `waveRows` of `waves.list`. */
export type FactoryWaveRow = WaveListRow
/** A row of the board's waves, with the fields the row of an older factory lacks. */
export type FactoryBoardWave = FactoryWaveRow & Required<Pick<FactoryWaveRow, "origin" | "createdAt" | "usage" | "endedAt">>
/** `waves.list` read with `parts`: only the parts asked for are there. */
export type FactoryWaveListParts = Partial<FactoryWaveList & Pick<WavesListParts, "waveRows" | "activeAgents" | "cost">>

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

/** What a view shows for a number the factory does not know: never 0. */
export const UNKNOWN_MARK = "?"

/** A cost, time or token count as the factory answers it: null or absent while unknown. */
export type MaybeKnown = number | null | undefined

/** `format(value)`, or `UNKNOWN_MARK` for an unknown value. */
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string {
  return value === null || value === undefined ? UNKNOWN_MARK : format(value)
}

const ONE_CENT = 0.01

/** `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. */
export function formatCost(dollars: MaybeKnown): string {
  return formatKnown(dollars, (known) => `$${known.toFixed(known < ONE_CENT ? 4 : 2)}`)
}

/** `950`, `48.2k`, `3.1M`. */
export function formatTokens(count: MaybeKnown): string {
  return formatKnown(count, (known) => {
    if (known >= 1_000_000) return `${(known / 1_000_000).toFixed(1)}M`
    return known >= 1_000 ? `${(known / 1_000).toFixed(1)}k` : String(Math.round(known))
  })
}

/** `42s`, `12m 34s`, `1h 5m`. */
export function formatDuration(ms: MaybeKnown): string {
  return formatKnown(ms, (known) => {
    const seconds = Math.round(known / 1000)
    if (seconds < 60) return `${seconds}s`
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`
    return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
  })
}
