// Types of the factory's answers to `POST /api/factory/call`, and the labels and number formats every factory view shares.
// Types of the factory release are imported as types only, so the bundle carries none of it.

import type {
  AgentRow, FactoryTree as FactoryTreeAnswer, OrchestratorView, PlanAnswer, Roles, SettingsSource, State, Tier,
  Promotion, RoundTrigger, TaskListRow, ReleaseStatus, ResolvedSettings, ScoutView, Settings, StoredSettings, TaskActionName,
  TaskView, TimelineData, TimelineEntry, TimelineKind, Usage, WaveListRow, WaveReview, WaveStage, WaveState, WaveView, WavesListAnswer, WavesListParts,
} from "agent-factory/answers"
import type { components } from "@/lib/client/generated/openapi"
import { formatCount } from "@/lib/utils"

type Schemas = components["schemas"]

export type { FactoryActionName } from "@/lib/factory-answers/action-names"

export type FactoryTaskAction = TaskActionName

/** The factory's own repository, whose master `release.promote` promotes. */
export const FACTORY_REPO = "/home/noob/git/gigachad-bot"

export type FactoryPromotion = Promotion
export type FactoryReleaseStatus = ReleaseStatus

/** `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. */
export interface FactoryRepoAdd {
  repo: string
  repos: string[]
}

/** `models.get` and `models.set`: the `provider/model` ids, the only ones a task may use. */
export interface FactoryModelList {
  models: string[]
}

/** The settings a task runs with; the model of a launch is on its agent. */
export type FactorySettings = Settings

export type FactoryTier = Tier

// Smallest first; a record, so that a tier the factory adds or drops fails the type check
const TIER_ORDER: Record<FactoryTier, true> = { cheap: true, mini: true, small: true, big: true, huge: true }
export const FACTORY_TIERS = Object.keys(TIER_ORDER) as FactoryTier[]

/** The model (`provider/model`) of each tier. */
export type FactoryTierModels = Record<FactoryTier, string>

/** The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. */
export type FactoryRoles = Roles

/** A repo's settings over the defaults. */
export type FactoryResolvedSettings = ResolvedSettings
/** Only the keys a repo's settings file sets. */
export type FactoryStoredSettings = StoredSettings

/** `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. */
export interface FactoryRepoSettings {
  stored: FactoryStoredSettings
  resolved: FactoryResolvedSettings
  defaults: FactoryResolvedSettings
  source: SettingsSource | null
}

/** `config.form` and, for the changes, `config.save`. */
export type { ConfigForm, FormChange, ShownField } from "agent-factory/answers"

/** `config.get`: whether the repo has a `factory.yaml`. */
export interface FactoryConfig {
  exists: boolean
}

export type FactoryTaskState = State

/** A task's state as shown: `starting` while the factory has none yet. */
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

/** `input` is uncached input tokens; `cost` is dollars rounded to cents. */
export type FactoryUsage = Usage

/** A row of `tasks.list`. */
export type FactoryTask = TaskListRow
export type FactoryTaskDetail = TaskView

export interface FactoryTaskList {
  tasks: FactoryTask[]
}

/** Settings over the repo's for one new task. */
export type FactoryTaskOverrides = Partial<Pick<FactorySettings, "maxRounds">> & { models?: Partial<FactoryTierModels> }

export interface FactoryTaskStart {
  repo: string
  title: string
  request: string
  overrides?: FactoryTaskOverrides
  /** Omitted: the backend tags the task with the requesting login. */
  tag?: string
}

/** The `tasks.<command>` actions that take the task id alone. */
export type FactoryTaskCommand = "retry" | "cancel"

/** `tasks.remove`; `dropped` names the work that `force` discarded. */
export interface FactoryTaskRemoval {
  removed: string
  dropped: string | null
}

export type FactoryPreview = Schemas["Preview"]

/** What opened a round. */
export type FactoryRoundTrigger = RoundTrigger
export type FactoryTimelineData = TimelineData
export type FactoryTimelineKind = TimelineKind
export type FactoryTimelineEntry = TimelineEntry

/** `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. */
export interface FactoryTimeline {
  entries: FactoryTimelineEntry[]
  next: number
}

/** A rejected wave is `blocked` with reason `rejected`. */
export type FactoryWaveStage = WaveStage
/** A declared task of a wave; `taskId` is set once it started, its state is `pending` before. */
export type FactoryWaveTask = WaveView["tasks"][number]
/** A review of a wave's whole diff. */
export type FactoryWaveReview = WaveReview
/** Tasks on one branch, reviewed and merged as a whole. */
export type FactoryWave = WaveView

/**
 * The factory tree, grouped by the factory.
 *
 * - `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
 * - `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
 * - `history`: closed rows, newest end first
 */
export type FactoryTree = FactoryTreeAnswer

/** A row of the agents table; `agent` is null before a launch is recorded. */
export type FactoryAgentRow = AgentRow
export type FactoryScout = ScoutView
/** A wave's orchestrator; `wave`, its wave's id, is its key. */
export type FactoryOrchestrator = OrchestratorView
/** `waves.list`; `brainstorm` is null outside a factory session. */
export type FactoryWaveList = Omit<WavesListAnswer, "workspaces">
/** A row of part `waveRows` of `waves.list`; the factory always sends the fields its published type leaves optional. */
export type FactoryWaveRow = Required<WaveListRow>
/** `waves.list` read with `parts`: only the parts asked for are there. */
export type FactoryWaveListParts = Pick<FactoryWaveList, "version"> & Partial<Omit<FactoryWaveList, "version"> & Pick<WavesListParts, "activeAgents" | "cost"> & { waveRows: FactoryWaveRow[] }>

export type FactoryWaveTaskReview = FactoryWaveReview & { key: string; taskId: string }

/** `waves.get` answers `{ wave: FactoryWaveDetail }`. */
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks"> {
  tasks: (FactoryWaveTask & { request: string; files?: string[] })[]
  /** Oldest first, beside `reviews` (the wave's own passes). */
  taskReviews: FactoryWaveTaskReview[]
  contracts: string[]
}

export type FactoryPlan = PlanAnswer
/** `cost` is in dollars, `waves` are tags, oldest first. */
export type FactoryPlanSpecification = PlanAnswer["specifications"][number]
/** `cost` is in dollars. */
export type FactoryPlanWave = WaveState

/** `waves.message`; `question` is the orchestrator's question the message answered, null when none was open. */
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

/** A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it. */
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string {
  if (wave.interrupted) return "interrupted"
  return wave.stage === "blocked" && wave.reason ? `blocked · ${wave.reason}` : WAVE_STAGE_LABELS[wave.stage]
}

/** Shown for a number the factory does not know, which it answers as null or absent: never 0. */
export const UNKNOWN_MARK = "?"

export type MaybeKnown = number | null | undefined

export function formatKnown(value: MaybeKnown, format: (known: number) => string): string {
  return value === null || value === undefined ? UNKNOWN_MARK : format(value)
}

const ONE_CENT = 0.01

/** `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. */
export function formatCost(dollars: MaybeKnown): string {
  return formatKnown(dollars, (known) => `$${known.toFixed(known < ONE_CENT ? 4 : 2)}`)
}

/** `950`, `48.2k`, `3.14M`. */
export function formatTokens(count: MaybeKnown): string {
  return formatKnown(count, (known) => formatCount(Math.round(known)))
}

const MS_PER_MINUTE = 60_000

/** How long ago `at` was, in the largest unit that fits: `5min`, `3h`, `2d` or `4w`; "" for an unreadable time. */
export function formatAge(at: string, nowMs: number): string {
  const minutes = Math.max(0, Math.floor((nowMs - Date.parse(at)) / MS_PER_MINUTE))
  if (Number.isNaN(minutes)) return ""
  if (minutes < 60) return `${minutes}min`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h`
  const days = Math.floor(hours / 24)
  return days < 7 ? `${days}d` : `${Math.floor(days / 7)}w`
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
