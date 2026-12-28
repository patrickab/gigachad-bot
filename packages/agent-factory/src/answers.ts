/**
 * `agent-factory/answers`: the answer types of `waves.list`, `brainstorm.get`, `brainstorm.details`, `plans.get`, `insights`, `workspaces.get`,
 * `workspaces.list`, `map.agentView`, `tasks.list`, `tasks.get`, `tasks.timeline`, `scouts.get`, `release.status`, `release.promote`,
 * `figures.export` and the resolved settings, and every type and enumeration they reach, for clients such as gigachad-bot (contract `factory-answer-types`).
 * Their one home: the factory's modules import them from here.
 * - A closed set: it imports nothing, so a client type-checks it without Bun, node or Pi types (`answers.test.ts`)
 * - Sample answers: `agent-factory/answer-samples`
 * - Versions (contract `answer-version`): each answer carries `version` from `ANSWER_VERSIONS`; one without it counts as 1,
 *   and a removed or retyped key path raises it (`answer-shapes.json` holds the committed shapes)
 */
/** The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it. */
export const ANSWER_VERSIONS = { "waves.list": 1, "brainstorm.get": 1, "brainstorm.details": 2, "plans.get": 1, insights: 1, "workspaces.get": 1, "figures.export": 1 } as const;
/** A brainstorm record's item as memory-store stores it: its record's fields beside these. */
export type BrainstormItem = { id: string; seq: number; at: string; by: string } & Record<string, unknown>;

// Tasks

/**
 * `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
 * task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
 * verdict comes as `/factory reviewed`.
 */
export type State = "running" | "waiting_answer" | "blocked" | "merging" | "done" | "cancelled" | "reviewing";
export type Severity = "blocker" | "major" | "minor";
export interface Settings {
  /** The branch the task's worktree starts from, is rebased onto and merges into. */
  branch: string;
  maxRounds: number;
  /** Output tokens of a task's agent since its last file change or report before it is told to report; absent or 0: off. */
  outputReportTokens?: number;
  /** Output tokens of a task's agent in one round before it is stopped with one handoff turn; absent or 0: off. */
  outputStopTokens?: number;
  /** "fast" on every task launched without a wave (reduced prompt, no gates in its rounds); absent on a wave's task. */
  lane?: "fast";
}
/** One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. */
export interface AgentLaunch {
  tier: Tier;
  /** Provider/model id. */
  model: string;
  /** null: no `--thinking` passed, Pi's default. */
  thinking: ThinkingLevel | null;
}
export interface Finding {
  file: string;
  line: number | null;
  severity: Severity;
  text: string;
  /** The finding claims `file` is missing from the change or unchanged: checked by the factory against the change's paths. */
  unchanged?: true;
}
export const UI_CHECK_RESULTS = ["passed", "failed", "not_checked"] as const;
export type UiCheckResult = (typeof UI_CHECK_RESULTS)[number];
/** One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own. */
export interface UiCheck {
  /** What was exercised: a UI check the task's Tests name (its `proves`), or one the reviewer chose. */
  check: string;
  result: UiCheckResult;
  /** Absolute path of the screenshot of a failing check: present exactly when `result` is `failed`. */
  screenshot?: string;
  /** What was seen, or why it was not checked. */
  detail?: string;
}
/** A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round. */
export interface MinorFinding {
  round: number;
  file: string;
  line: number | null;
  text: string;
  /** The key of the wave's task whose review found it; absent for a task's own view and the wave's own reviews. */
  task?: string;
}
export interface MergeData {
  ok: boolean;
  commit: string | null;
  error: string | null;
  depsSynced: boolean;
  /** A landing: how many files it changed, and whether `factory.yaml` was one of them; absent otherwise. */
  files?: number;
  config?: boolean;
}
/** A task's launches, written once by `launchTask`: they do not change between rounds. */
export interface TaskAgents {
  coder: AgentLaunch;
}
/** A round of a task and the agents it ran with (`TaskView.rounds`). */
export interface TaskViewRound {
  round: number;
  trigger: RoundTrigger;
  coder: AgentLaunch;
}
/** What a gate step said it ran: `selected` of `total` test files, or every test for `all`, the reason. */
export type TestSelection = { selected: number; total: number } | { all: string };
export interface GateStep {
  argv: string[];
  /** Null when a signal ended the command, so a killed gate never reads as exit 0. */
  exitCode: number | null;
  killed: boolean;
  /** The time of both runs of a rerun step. */
  durationMs: number;
  outputTail: string;
  /** A step that passed on its rerun (or whose trailer names flaky tests): its failing test names, else its command. Absent otherwise. */
  flaky?: string[];
  /** The test files a task gate step said it ran (`testSelection`); absent when it printed no selection line. */
  selection?: TestSelection;
}
export type GatePhase = "gates" | "merge_gates" | "after_merge";
export type ReviewStatus = "ok" | "malformed" | "aborted" | "failed" | "no_diff";

// The data of a task's `factory-*` session entries

/** What the `factory-task` entry records of a task. */
export interface TaskData {
  request: string;
  title: string;
  settings: Settings;
  agents: TaskAgents;
  /** The task's role, default coder. */
  role?: TaskRole;
  /** The task's own branch, checked out in its worktree. */
  branch: string;
  /** `settings.branch`: what the task branch is rebased onto and merges into. */
  mainBranch: string;
  /** The commit the task's change is taken against. */
  baseSha: string;
  /** `git status --porcelain` entries of the repository's main checkout at start; absent in a task started before it was recorded. */
  mainCheckoutStatus?: string[];
}
export interface RoundData {
  round: number;
  trigger: RoundTrigger;
}
/** A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it. */
export type GateData = GateStep & { round: number; phase: GatePhase };
export interface ReviewData {
  round: number;
  status: ReviewStatus;
  /** Why a failed run failed, when it told. */
  error?: string;
  approved: boolean;
  findings: Finding[];
  /** The review's UI checks; absent when it ran no UI review. */
  uiChecks?: UiCheck[];
  model: string | null;
  usage: Usage;
  wallMs: number;
}
export interface StateData {
  state: State;
  round: number;
  reason: string;
}
/** Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows. */
export const RATE_LIMIT_WAIT_REASON = "waiting for the rate limit";
/** What the coder asked its partner, the wave's orchestrator or its supervisor, with `factory_message`. */
export interface QuestionData {
  /** The free text, or the structured ask rendered (`renderDecisionAsk`). */
  text: string;
  /** The structured ask; absent for a free-text one. */
  ask?: DecisionAsk;
  /** Id of its pool message; absent: asked before the pools. */
  message?: string;
}
/** `coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged. */
export interface TimelineData {
  task: TaskData;
  round: RoundData;
  gate: GateData;
  review: ReviewData;
  merge: MergeData;
  state: StateData;
  coder: { text: string };
  user: { text: string };
  question: QuestionData;
}
export type TimelineKind = keyof TimelineData;
/** One entry of `tasks.timeline`, discriminated on `kind`. */
export type TimelineEntry = { [Kind in TimelineKind]: { at: string; kind: Kind; data: TimelineData[Kind] } }[TimelineKind];

/** A coder's note (`factory_note`); `task`: the wave task a handover goes to. */
export interface NoteData {
  kind: "handover" | "contract_change" | "risk" | "left";
  text: string;
  task?: string;
  /** `left` only: the id of the listed point the task does not fix. */
  point?: string;
}
/** A conventional commit subject: the form the title of a task or wave must have. */
export const COMMIT_TITLE_RE = /^(feat|fix|refactor|perf|docs|test|chore|build|ci|style|revert)(\([^)]+\))?!?: .+/;
/** Which system prompt a task's agent starts with; absent: coder. */
export const TASK_ROLES = ["coder", "documenter"] as const;
export type TaskRole = (typeof TASK_ROLES)[number];
/** The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it. */
export const TIERS = ["cheap", "mini", "small", "big", "huge"] as const;
export type Tier = (typeof TIERS)[number];
export const MODEL_ROLES = ["coder", "reviewer", "orchestrator", "scout", "architect", "explainer"] as const;
export type ModelRole = (typeof MODEL_ROLES)[number];
export type TierModels = Record<Tier, string>;
export type Roles = { coder: Tier[] } & Record<Exclude<ModelRole, "coder">, Tier>;
/** Settings as stored or given: every key optional. */
export type StoredSettings = Partial<Omit<Settings, "models" | "branch" | "lane" | "thinking">> & { models?: Partial<TierModels>; roles?: Partial<Roles>; preview?: boolean; fixMinors?: boolean };
export type ModelSettings = { models: TierModels; roles: Roles };
/** A repository's stored settings over the factory's defaults. */
export type ResolvedSettings = Required<Omit<StoredSettings, keyof ModelSettings>> & ModelSettings;
/** Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. */
export type SettingsSource = { path: "factory.yaml"; branch: string; commit: string };
/** Tokens and cost (dollars) of model calls; `input` is uncached input tokens. */
export type Usage = { input: number; output: number; cacheRead: number; cacheWrite: number; cost: number };
/** Why a wave's orchestrator was woken for one turn. */
export const WAKE_REASONS = [
  // orchestrating turn
  "started", // the wave's first orchestrating turn
  "goal_changed", // the goal differs from the one its last finished orchestrating turn was given
  "orchestrated_again", // any other orchestrating turn: retried, or its question was answered
  // ruling turn
  "task_blocked",
  "wave_rejected",
  "suites_failed",
  // relay turn
  "pool_message", // a message came for it
  "coder_message", // a coder's message waits and no coder is at work
  "supervisor_message", // a message in the wave's log
  "question_answered",
  "contract_changed",
  "test_stuck",
  "handoffs_before_task", // every task a pending one waits for has handed off
  "no_coder_at_work",
  "task_started_uninformed",
  "handoff_overdue",
  "standstill", // the wave stands still (`WaveView.standstill`)
  // changelog entry
  "changelog",
] as const;
export type WakeReason = (typeof WAKE_REASONS)[number];
/** A limit a step ran into: what timed out, after how long. */
export type Timeout = { what: string; ms: number };
export const FEEDBACK_KINDS = ["runtime", "context", "request", "contract", "tools", "environment", "communication"] as const;
/** A reported finding as a wave shows it; `task` null: not a task's. */
export interface WaveFinding {
  id: string;
  category: string;
  impact: "critical" | "high" | "medium";
  title: string;
  task: string | null;
}
export type ScoutState = "queued" | "running" | "done" | "failed" | "cancelled";
export const FINAL_SCOUT_STATES: readonly ScoutState[] = ["done", "failed", "cancelled"];
/** Who started an agent. `id`: the task's, the wave's, the session's, the plan's store, the workspace's or, for a planner, its repository's primary checkout (null for a caller without one: the CLI). */
export type AgentCaller = { kind: "task" | "wave" | "plan" | "session" | "workspace" | "planner"; id: string | null };
/** A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone. */
export interface ScoutView {
  id: string;
  role: Extract<ModelRole, "scout" | "explainer">;
  caller: AgentCaller;
  /** The primary checkout of the folder it explores. */
  repo: string;
  concern: string;
  questions: string[];
  /** The directories whose overview it may write. */
  writes: string[];
  /** How long its report may be. */
  length: "brief" | "normal" | "full";
  /** The name of the map's store it reads and writes. */
  mapStore: string;
  /** The caller's plan store, null for a caller without a plan. */
  plan: string | null;
  /** The commit it reads the map at and checks its writes against; git may prune it after the scout's run. */
  commit: string;
  agent: AgentLaunch;
  createdAt: string;
  state: ScoutState;
  error: string | null;
  running: boolean;
  interrupted: boolean;
  usage: Usage | null;
  runningSince: string | null;
  endedAt: string | null;
  /** Null before the scout is done. */
  report: string | null;
  reportPath: string | null;
  /** The map entries it wrote so far, directories and files, in order, each once. */
  written: string[];
  /** Its `contexts.get` handle. */
  contextHandle: string;
}
/** The answer of `scouts.get`. */
export type ScoutAnswer = { scout: ScoutView };
/** What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot. */
export type SlotWait = "cores" | "pi-slot";
/** One way to decide an ask; exactly one option of an ask is `recommended: true`. */
export type DecisionOption = { label: string; implications: string; recommended?: boolean };
/** The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers. */
export type DecisionAsk = { question: string; problem: string; implications: string; options: DecisionOption[]; default?: string };

// The task view

export const TASK_ACTIONS = ["tasks.retry", "tasks.cancel", "tasks.remove", "tasks.message"] as const;
export type TaskActionName = (typeof TASK_ACTIONS)[number];
/** A task as every client sees it. `running`: a live runner holds the task, or its launch is under way. */
export interface TaskView {
  id: string;
  /** What its agent does: code or documentation. */
  role: TaskRole;
  /** Ids of the brainstorm ideas or decisions the task comes from; absent when none were named. */
  from?: string[];
  repo: string;
  branch: string;
  title: string;
  createdAt: string;
  tag: string;
  plan: string | null;
  /** The wave the task belongs to (`waves.start`, `waves.add`), null outside one. */
  wave: string | null;
  /** `contexts.get` handles of its coder and of its wave's reviewer; reviewer null outside a wave. */
  contextHandles: { coder: string; reviewer: string | null };
  /** The Pi session that started the task (a wave's task: the wave's); null when none did (CLI). */
  origin: string | null;
  sessionId: string;
  sessionPath: string | null;
  state: State | null;
  round: number | null;
  reason: string | null;
  /** The timestamp of the last `factory-state` entry. */
  at: string | null;
  /** The coder's open question (`factory_message`) while the state is `waiting_answer`, else null. */
  question: string | null;
  running: boolean;
  /** No runner lives and the state does not rest: `running` or `merging` (it crashed, the host rebooted), or none yet (its runner died before its first state). */
  interrupted: boolean;
  /** What its runner waits for: cores for a gate, a pi-slot for its coder; absent otherwise. */
  waitingForSlot?: SlotWait;
  /**
   * While a live runner holds it `running`: the last activity (`lastActivity`) of the agent at work, null while none is. The coder works
   * while its turn is open (its session's last entry is no finished assistant message); after the turn the factory's
   * steps run (gates, hooks, merge), which are no silence. A wait for cores or a slot is no silence either.
   */
  silentSince: string | null;
  /** The limits its steps ran into, oldest first; absent before the first. */
  timeouts?: Timeout[];
  /** The settings of the session's `factory-task` entry, null before it. */
  settings: Settings | null;
  /** The task's recorded launches (`factory-task` entry), null before it. */
  agents: TaskAgents | null;
  /** One per `factory-round` entry, oldest first; [] before the first. */
  rounds: TaskViewRound[];
  /** Its whole usage (`taskUsage`): its coder's calls, its scouts' and its review records; cost in dollars, unrounded. Null: unknown. */
  usage: Usage | null;
  /** The coder's last message (its text), null before one. The answer to the commit message ask does not count. */
  lastMessage: string | null;
  /** The tokens its coder's session holds now (`SessionSummary.context`), null before a model request. */
  context: number | null;
  /**
   * Why the task is blocked, from the round it stopped in: the failed gate (`<argv> (exit N)` and its output tail) or
   * the failed merge's error; null unless the state is `blocked` and one of them says why.
   */
  failure: string | null;
  /** The task's last review (`factory-review`), null before one. */
  review: { round: number; status: string; approved: boolean; findings: Finding[] } | null;
  /** The minor findings of every review (`factory-review`), oldest first: stored, they never start a round. */
  minors: MinorFinding[];
  /** The coder's contract change requests and risks (`factory_note`), oldest first: open points. */
  notes: NoteData[];
  /** The commit the last successful merge landed, null before one. */
  merged: string | null;
  /** The last merge's `MergeData.files` and `MergeData.config`. */
  mergedFiles?: number;
  mergedConfig?: boolean;
  /** What the last landing's push did. */
  push?: string;
  /** The `flaky` names of the task's gate records (steps that failed and then passed on their rerun), in order. */
  flaky: string[];
  /** What the task's latest gate step that printed a selection line said it ran. */
  testSelection?: TestSelection;
  /** The task actions the core would accept now (`remove` maybe only with `force`). */
  actions: TaskActionName[];
}
/** A row of `tasks.list`: the view without the texts and histories that grow with its rounds; `tasks.get` answers those. */
export type ListedTask = Omit<TaskView, "lastMessage" | "review" | "minors" | "notes" | "rounds">;
/** A task as a row of `tasks.list` with `rows`: the fields a list shows, each equal to the same field of `ListedTask`. */
export type TaskListRow = Pick<
  TaskView,
  "id" | "repo" | "title" | "role" | "createdAt" | "wave" | "origin" | "state" | "round" | "reason" | "at" | "question" | "running" | "interrupted" | "usage" | "merged" | "actions"
> & { agents: { coder: Pick<TaskAgents["coder"], "tier" | "model"> } | null };

// The factory's release

/** A promotion of the release to its repository's master head (`release.promote`). */
export interface Promotion {
  repo: string;
  /** The release current when it started, null without one: the previous release once it is `ok`. */
  from: string | null;
  /** The master head it promotes: the current release once it is `ok`. */
  to: string;
  /** `failed`: it ended and `current` is not `to`, or its runner stopped before it ended. */
  state: "running" | "ok" | "failed";
  startedAt: string;
  endedAt: string | null;
  /** The output of release.ts's promotion. */
  log: string;
  error: string | null;
}
/** `release.status`. */
export interface ReleaseStatus {
  /** The commit of the release the factory runs, null before the first promotion. */
  current: string | null;
  /** When `current` was switched last (a promotion or a rollback), null without a release. */
  promotedAt: string | null;
  master: string;
  /** `current` is not master's head. */
  behind: boolean;
  /** The commits of master not in `current`, and the subjects of the newest ten of them. */
  ahead: number;
  commits: string[];
  /** Tasks and waves whose runner lives. */
  running: { tasks: number; waves: number };
  promoting: boolean;
  canPromote: boolean;
  lastPromotion: Promotion | null;
}

// Waves

export type WaveStage = "queued" | "orchestrating" | "building" | "reviewing" | "merging" | "merged" | "blocked" | "cancelled";
export type WaveReason = "conflict" | "gates" | "dirty" | "infra" | "review_failed" | "rejected";
/**
 * The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them,
 * `branch` = the wave's central branch. A declaration recorded with `squash` keeps the key; nothing reads it.
 */
export type WaveOverrides = Pick<StoredSettings, "models" | "roles" | "maxRounds">;
/** The thinking levels of a wave's orchestrator, lowest first. */
export const THINKING_LEVELS = ["low", "medium", "high"] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];
/** A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is provided at. */
export interface WaveDependency { repo: string; commit: string }
/**
 * Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:
 * the ids of the waves it waits for (absent: none); such a wave is declared `queued`, its branch cut at the target's
 * tip: its `start` event moves it to the target's tip, its new `base` (off the target: a stack commit of an earlier release).
 * A wave without `after` starts at once on `base`, even while its `proof` runs: its tasks wait for the proof to pass.
 */
export interface WaveDeclaration {
  id: string;
  repo: string;
  tag: string;
  plan: string | null;
  title: string;
  /** An extra instruction for the wave's reviewer beside its goal (absent: none). */
  request?: string;
  /** The requirements and constraints, no steps: the wave starts `orchestrating`; its orchestrator alone decides the tasks and their order (a requirement needing another wave first goes to the supervisor with `factory_message`). */
  goal?: string;
  /** Its orchestrator's thinking level, for every turn; absent: `DEFAULT_THINKING`. */
  thinking?: ThinkingLevel;
  /** The ids of the plan's specifications the wave serves; absent: none. */
  specifications?: string[];
  branch: string;
  target: string;
  base: string;
  after?: string[];
  /** It starts `queued` without naming its upstreams: they follow from the links of the specifications it serves. Stored only: not part of a `WaveView`. */
  isQueued?: true;
  /** The gate proof of `base` its tasks wait for (`proveCentral` in `central-worktree/proof.ts`); a `proof` event replaces it in the fold, whose flaky names reach the reviewer. */
  proof?: string;
  /** The contracts (memory-store, the store is `plan`) its tasks work by (absent: none). */
  contracts?: string[];
  /** The other repositories' commits its directories link under `.deps/`, fixed at declaration (absent: none). */
  dependencies?: WaveDependency[];
  origin: string | null;
  createdAt: string;
  /** Stored only: not part of a `WaveView`. */
  overrides: WaveOverrides;
}
export const REVIEW_SCOPES = [
  "whole", // the diff was the whole change against its base
  "since_approval", // the diff was only what changed since a tree an earlier review approved
  "since_rejection", // the diff was only what changed since a tree an earlier review rejected
  "unchanged", // the change equals an approved one: approved again, no reviewer ran
] as const;
/** How much of a change a review's diff held, not what its reviewer chose to read. */
export type ReviewScope = (typeof REVIEW_SCOPES)[number];
export type WaveReview = {
  round: number;
  /** Absent: recorded before scopes were, unknown. */
  scope?: ReviewScope;
  /** The commit the wave's final review judged; absent for a task's review and in older records. */
  commit?: string;
  at: string;
  sessionId: string | null;
  agent: AgentLaunch;
  verdict: "approved" | "rejected" | "failed";
  status: string;
  findings: Finding[];
  /** The UI checks of the review; absent when it ran no UI review. */
  uiChecks?: UiCheck[];
  /** What the wave's final review reports to the user; absent when it gave none and for a task's review. */
  report?: string;
  usage: Usage;
  wallMs: number;
};
/**
 * `flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent when none.
 */
export type WaveGate = { at: string; phase: "review" | "merge"; passed: boolean; wallMs: number; log: string | null; flaky?: string[] };
/**
 * The commit range that reached the target: `to`, the wave's merge commit on the target, with `ref`, the ref that
 * keeps the wave's last commit, and `commits`, how many. A wave of an earlier release landed squashed (`to` is that one
 * commit) or, before that, without `ref` and `commits`.
 */
export type WaveMerge = { at: string; from: string; to: string; ref?: string; commits?: number; subjects?: string[] } & Pick<MergeData, "files" | "config">;
/** One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed. */
export type WaveUpdate = { at: string; key: string | null; fields: string[] };
/** A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its session holds now. */
export type ScoutRow = { id: string; concern: string; state: ScoutState | "interrupted"; usage: Usage | null; context: number | null };
/** Why a building wave stands still; the first that applies, in this order. */
export const STANDSTILL_CAUSES = [
  "task_interrupted", // a started task whose runner died
  "task_stopped", // a task `blocked` because it was stopped
  "task_blocked", // any other `blocked` task
  "tasks_unreachable", // every started task is final and the pending ones can never start
] as const;
export type StandstillCause = (typeof STANDSTILL_CAUSES)[number];
/** A building wave of which nothing runs, nothing can start and nobody was asked (`standstillOf`). */
export type Standstill = {
  cause: StandstillCause;
  /** Keys of the tasks that hold the wave: every interrupted, stopped or blocked one; for `tasks_unreachable` those that can never start. */
  tasks: string[];
  /** ISO: when the last of its started tasks came to rest. Names the standstill: the same one keeps it, a new one has another. */
  since: string;
  /** One sentence for a person: which tasks hold the wave and why. */
  reason: string;
  /** The actions that help. */
  next: string;
  /** Open waves that have this one as an upstream, of any plan. */
  waiting: { id: string; tag: string }[];
};
/** A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. */
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts"> {
  /** The ids of its current upstream waves, also of other plans (`queued` until each is built: its tasks merged into its central branch), `[]` when none. An upstream without a wave stands in `detail` alone. */
  after: string[];
  /** A started wave not final: the ids of the upstream waves that still hold back its merge, also of other plans; else []. */
  stackedOn: string[];
  stage: WaveStage;
  /** Every stage active now (`activeStages`), several at once possible; `stage` is the stored one. */
  stages: string[];
  reason: WaveReason | null;
  /** Its open conflict; else what its links make it wait for, worded on each look; else why it is at its stage, when its last `stage` event says; null otherwise. */
  detail: string | null;
  running: boolean;
  interrupted: boolean;
  /** Set while it builds and stands still; null else and while a turn of its orchestrator runs; absent in the answer of a release before it. */
  standstill?: Standstill | null;
  /**
   * It stands still and waits for the supervisor: its orchestrator, when it has one, was told of the standstill. A stuck
   * wave without a runner is interrupted only by the cause `task_interrupted`: `waves.retry` helps. A queued wave is never stuck: behind a cancelled wave it waits.
   */
  stuck: boolean;
  /** The keys of its pending tasks that can never start (`unreachableKeys`), whatever its stage; the wave need not be `stuck`; absent in the answer of a release before it. */
  unreachable?: string[];
  /** It waits for the supervisor: interrupted, stuck, or in one of `waveAttention`, whatever `running` says. */
  attention: boolean;
  /** What its runner waits for: cores for a gate, a pi-slot for its reviewer; absent otherwise. */
  waitingForSlot?: SlotWait;
  /** `id`: the task's id, a pending one's too (declared with it). `time`: its wall time so far in ms (`spentUntil`), 0 before it started. `stackedOn`: `stackOf` of a started task neither done nor cancelled, else []. */
  tasks: { key: string; title: string; after: string[]; stackedOn: string[]; model?: Tier; role: TaskRole; taskId: string | null; sessionId: string | null; state: State | "pending"; interrupted: boolean; usage: Usage | null; context: number | null; time: number; id: string; merged: string | null }[];
  /** Its scouts (the reviewer's and the orchestrator's for it) while one runs or the wave is `orchestrating`, else `[]`: then only in `usage`. */
  scouts: ScoutRow[];
  counts: { total: number; done: number };
  reviews: WaveReview[];
  /**
   * The minor findings of its tasks' reviews (`task`: the task's key), then of its own reviews, oldest first: stored,
   * they never reject.
   */
  minors: MinorFinding[];
  /** Its tasks' contract change requests and risks (`factory_note`, `task`: the author's key), oldest first per task: open points. */
  notes: (NoteData & { task: string })[];
  gates: WaveGate[];
  merge: WaveMerge | null;
  points: PointsSummary | null;
  /** What `tasks.update` and `waves.update` changed, oldest first. */
  updates: WaveUpdate[];
  usage: Usage | null;
  /** Where its wall time went (`waveTime` of `metrics.ts`), computed when read. */
  time: WaveTime;
  timeouts: ({ at: string } & Timeout)[];
  /**
   * While a live runner holds it and its reviewer is at work: the reviewer's last write, null otherwise. At work: it
   * wrote since its step began (the stage `reviewing`, or the first of its tasks resting `reviewing` while it builds);
   * the merge gates before it write nothing there.
   */
  silentSince: string | null;
  actions: string[];
  /** The findings reported for this wave, oldest first; only `waves.get` reads them. */
  findings?: WaveFinding[];
}
/** Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now). */
export type WaveTime = { coding: number; gates: number; review: number; merge: number; waiting: number; total: number };
/** The counts of a merged wave's points (`points` event, `WaveFold.points`). */
export interface PointsSummary {
  /** The plan's minor points the wave's minors task did not leave: closed; 0 for a wave without one. */
  fixed: number;
  /** The plan's minor points the wave's minors task left (open, with `why`). */
  left: number;
  /** Every open point of the wave, the left ones included. */
  open: number;
  /** The open points of the plan's list after the wave's were appended. */
  planOpen: number;
}

// Plans

export interface PlanState {
  plan: string;
  planName: string;
  repo: string;
  branch: string;
  worktree: string;
  target: string;
  /** The repository whose brainstorm holds the plan record. */
  brainstormRepo: string;
  origin: string | null;
  stage: "open" | "landed" | "landing_failed";
  /**
   * The last landing; kept until a later one replaces it. `wavesReadAt`: when it read the plan's waves, it covers those
   * declared until then; absent in a landing recorded by an older release, which covers those declared until `at`.
   * `foundOnTarget`: the target held the commit already and no landing of the plan ran its gates on it.
   */
  landed: { target: string; commit: string; at: string; wavesReadAt?: string; foundOnTarget?: boolean } | null;
  /** The last failed landing; cleared by a landing. */
  landingFailure: { reason: string; at: string } | null;
  minorsWaves: string[];
}
export type SpecificationContracts = { specification: string; provides: string[]; consumes: string[] };
/**
 * A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
 * `usage`: `runsUsage` of its agents, cost in dollars; null: none known.
 */
export interface PlanView {
  plan: string;
  /** null before the architect's first turn. */
  architect: ArchitectView | null;
  usage: Usage | null;
  /** Its architect and its scouts, by `started`. */
  agents: AgentRow[];
}
/**
 * The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
 * `time` (ms) null: an interrupted turn has none to end at.
 */
export interface ArchitectView {
  /** The `agent` of its log's last `launch` event; null before one. */
  agent: AgentLaunch | null;
  usage: Usage | null;
  context: number | null;
  /** Its turns' first-turn usages summed. */
  firstTurn: Usage | null;
  time: number | null;
  /** Oldest first. */
  turns: ArchitectTurnView[];
}
/** `specifications`: a done turn's contracts per specification, else empty. */
export type ArchitectTurnView = { id: string; at: string; origin: string | null; state: "running" | "done" | "failed" | "interrupted"; error: string | null; specifications: SpecificationContracts[] };
/** One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`. */
export interface PlanSpecification {
  id: string;
  /** A conventional commit title. */
  title: string;
  /** The primary checkout of its repository. */
  repo: string;
  today: string[];
  requirements: string[];
  constraints: string[];
  /** Brainstorm ids of the records it comes from: origin only. What its wave waits for are the links of its goal. */
  from: string[];
}
/** What a plan's answers carry of its state besides the waves. */
export type PlanStageFields = Pick<PlanState, "stage" | "landed" | "landingFailure" | "minorsWaves">;
/** `waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs (dollars), null when none is known. */
export type SpecificationState = { cost: number | null; waves: string[] };
export type WaveTaskState = { key: string; title: string; state: State | "pending"; commit: string | null; files: string[] };
export type WaveState = { id: string; tag: string; title: string; stage: WaveStage; specifications: string[]; cost: number | null; tasks: WaveTaskState[] };
/** The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone. */
export type PlanAnswer = { version: number; plan: string; standing: Pick<WorkNode, "state" | "why" | "after">; specifications: (PlanSpecification & SpecificationState)[]; waves: WaveState[]; unknown: Unknown[] } & PlanStageFields;

// Brainstorm

export const BRAINSTORM_RECORDS = ["idea", "question", "decision", "plan", "specification", "point", "feedback"] as const;
export type BrainstormRecordName = (typeof BRAINSTORM_RECORDS)[number];
export type BrainstormLog = { seq: number; items: BrainstormItem[] };
export type BrainstormLook = { repo: string; store: string; logs: Record<BrainstormRecordName, BrainstormLog> };
export type GraphNodeKind = BrainstormRecordName | "wave" | "task" | "agent";
export type GraphStatus = "parked" | "open" | "answered" | "decided" | "planned" | "building" | "landed" | "cancelled";
/** `input` the uncached input: the four never overlap. */
export type GraphTokens = { input: number; output: number; cacheWrite: number; cacheRead: number };
/** ISO times; `end` null while it runs or does not rest, never earlier than `start`. */
export type GraphSpan = { start: string; end: string | null };
/** A merged task's commit: git's short hash and its subject line. */
export type GraphCommit = { hash: string; title: string };
/** An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle. */
export type GraphAgent = { role: AgentRow["type"]; tier: string | null; model: string | null; thinking: string | null; cacheShare: number | null; handle: string; sessionIds: string[] };
/**
 * `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record.
 * `cost` (dollars, unrounded) and `tokens`: an agent's own; a plan's, wave's and task's those of the agents below it; null: unknown.
 * `needsOwnerCount` (roots only): nodes needing the owner in the root's subtree, the root included.
 * `span` (wave, task and agent nodes only): null while the wave or task has not started; an agent's is never null.
 * `commit` (task nodes only): present once the task's change merged.
 * `from` of an agent: the node it worked for; a plan's own agents list every wave of the plan's specifications (its
 * plan record while there is none). Agents of one first `from` are listed by `span.start`. An orchestrator's and a
 * reviewer's `title` is "".
 */
export type GraphNode = { kind: GraphNodeKind; id: string; title: string; state: string | null; status: GraphStatus; cost: number | null; tokens: GraphTokens | null; from: string[]; missing: string[]; needsOwner: boolean; needsOwnerCount?: number; agent?: GraphAgent; span?: GraphSpan | null; commit?: GraphCommit };
export type BrainstormGraph = { nodes: GraphNode[]; roots: string[] };
export type WorkKind = "plan" | "wave" | "task";
/**
 * draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
 * waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there. Also a started
 * wave whose tasks are done and which only its links keep from its review and merge.
 * ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
 * done: a landed plan, a merged wave, a merged task. cancelled: final without result.
 * stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
 * behind a dependency that is cancelled, deleted or stuck).
 */
export type WorkState = "draft" | "parked" | "waiting" | "ready" | "running" | "done" | "cancelled" | "stuck";
/**
 * `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
 * `reason`: the text stored with the link between the goals; null without one and for tasks.
 */
export type WorkLink = { id: string; reason: string | null; fulfilled: boolean };
/** What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it. */
export type WorkAction = "approve" | "withdraw" | "edit_links" | "park" | "unpark";
export type WorkNode = {
  kind: WorkKind;
  id: string;
  title: string;
  state: WorkState;
  /** One sentence for the owner on what a `stuck` node needs or a `waiting` node waits for; null when the state says it all. */
  why: string | null;
  /** Only on a `waiting` wave or task that waits for no `after` link: a gate proof, cores or a work folder. Absent otherwise. */
  waitingFor?: "proof" | SlotWait;
  /** Parts finished of parts known; null while none is known. */
  progress: { done: number; total: number } | null;
  /** The id of the node that holds it: null for a plan, a plan for a wave, a wave for a task. */
  parent: string | null;
  /**
   * What it waits for, in stored order. A plan names plans, a task tasks of its wave, a wave its upstream waves: also of
   * other plans, and ones that are no node of this graph. An upstream without a wave stands in `why` alone.
   */
  after: WorkLink[];
  /** Empty for waves and tasks. */
  actions: WorkAction[];
};
export type WorkGraph = { nodes: WorkNode[] };

// Views

export type AgentType = ModelRole | TaskRole | "committer" | "planner";

/** What opened a task's round. */
export const ROUND_TRIGGERS = ["start", "gates", "review", "protected", "message", "retry", "conflict", "tests", "map"] as const;
export type RoundTrigger = (typeof ROUND_TRIGGERS)[number];

/** Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`: estimated; `text`: the rest of `total`, never below 0. */
export type OutputTokens = { total: number; reasoning: number; toolArguments: number; text: number };
/** Input tokens by kind, as reported; `uncached` is `Usage.input`. */
export type InputTokens = { total: number; cacheRead: number; cacheWrite: number; uncached: number };
/** One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated. */
export type ToolUse = { calls: number; outTokens: number; inTokens: number };
/** What an agent's session files give, summed over its sessions. */
export interface SessionFigures {
  output: OutputTokens;
  input: InputTokens;
  /** By tool name; a tool it never called is absent (its cells stay empty). */
  tools: Record<string, ToolUse>;
  /** Tool calls that failed or were refused; a bash command that ran and exited non-zero is a result, not a failure, and a probe is no failure. */
  failedCalls: number;
  /**
   * Failed results that only probed: a bash command that exited 1 printing nothing (a grep without a match), an `ls`/`cat`
   * of a missing path, a read of a missing file. Absent in tables kept before probes were counted.
   */
  probes?: number;
  /** Its model calls that are assistant messages (a `usage` entry of kind cache_warm is no turn). */
  turns: number;
  /** The most input tokens (input + cacheRead + cacheWrite) one of its requests sent: the largest context it reached. */
  peakContext: number;
  /**
   * ms it waited on another party, never on the model, summed: a `spawn_subagent` call until its result, a question with
   * `factory_message` until the next user message, and a coder's or documenter's task time in `waiting_answer`.
   */
  waitingMs: number;
}
export interface CoderFigures {
  /** Output tokens of its calls before the first call that changes a file; its whole output when it changed none. null: no session. */
  outputBeforeFirstChange: number | null;
  /** Lines added plus removed by its merged change; null: not merged. */
  linesChanged: number | null;
  /** `linesChanged` per 1,000 output tokens; null when either is unknown or its output is 0. */
  linesPerThousandOutput: number | null;
  /** Every round after its first, with the trigger that opened it, oldest first. */
  rounds: { round: number; trigger: RoundTrigger }[];
  /** null: no session; absent in tables kept before it was recorded. */
  time?: CoderTime | null;
}
/** Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it. */
export interface CoderTime {
  /** ms in model calls and in tool calls, parallel calls counted once; null: no model call is known. */
  modelMs: number | null;
  toolsMs: number | null;
  /** ms from each entry into `reviewing` to that round's verdict; an approval held back until other tasks merged is not counted on. */
  reviewMs: number;
  /**
   * Every round, oldest first. `endedAt`: the next round's start, for the last its final state, null while open.
   * `cost`: dollars of its model calls, null when that of one, or of all, is unknown.
   */
  rounds: { round: number; trigger: RoundTrigger; startedAt: string; endedAt: string | null; cost: number | null }[];
}
export interface OrchestratorFigures {
  /** Its calls (output and input tokens of every kind) and the wave's time from its start to its first task's start; null while no task started. */
  beforeFirstTask: { output: number; input: number; ms: number } | null;
  /** The wave's tasks its `waves.add` calls added, and the most of them on one `after` chain (1: none waits for another; 0: none cut). */
  tasksCut: number;
  longestChain: number;
  /** Its relay turns (`orchestratorTurnAt` = "relaying"): those that made a `factory` or `contract_write` call, and those that made none. */
  relays: { changed: number; acknowledged: number };
}
export interface ReviewerFigures {
  /** Findings of every task and wave review, by severity. */
  findings: Record<Severity, number>;
  /** Task and wave reviews by verdict. */
  reviews: { approved: number; rejected: number; failed: number };
  /** Mean tokens (input of every kind plus output) of its reviews' `usage`; null without a review. */
  tokensPerReview: number | null;
  /** Blocker and major findings of rejected task reviews: how many, and how many of them name a file the task's next reviewed round changed (null when a reviewed tree is gone from git). */
  changeFindings: { total: number; ledToChange: number | null };
}
export interface ScoutFigures {
  /** Its tokens (input of every kind plus output) for its one report; null when it ended without a report or its usage is unknown. */
  tokensPerReport: number | null;
}
/** One agent of a wave. */
export interface WaveTableRow {
  role: AgentType;
  /** A task's title, a scout's concern, "orchestrator", "reviewer". */
  name: string;
  /** `AgentRun.id`, the `<type>:<id>` handle by which it is opened (`contexts.get`) or messaged. */
  id: string;
  /** Of its latest recorded launch; null without one. */
  tier: Tier | null;
  model: string | null;
  /** null: its session files are missing. */
  figures: SessionFigures | null;
  /** `AgentRun.time`. */
  wallMs: number | null;
  /** Dollars, unrounded; `AgentRun.usage.cost`, null: unknown. */
  cost: number | null;
  /** On a coder's and a documenter's row only; likewise each other role's on its own rows. */
  coder?: CoderFigures;
  orchestrator?: OrchestratorFigures;
  reviewer?: ReviewerFigures;
  scout?: ScoutFigures;
}
/** Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`. */
export interface RoleSum {
  count: number;
  figures: SessionFigures | null;
  wallMs: number | null;
  cost: number | null;
}
/** How the wave's time flowed between its tasks and agents. */
export interface WaveFlow {
  /** Task agents running, and tasks free to start, over the wave's building window: their time averages and peaks. null while no task started. */
  coders: { averageRunning: number; peakRunning: number; averageFree: number; peakFree: number } | null;
  /** The `after` chain with the most wall time, each task counted from when it became free to when it was done (or the window's end). `codingMs`: time in `running`; `notCodingMs`: the rest by state, `unstarted` for free but not yet started. null without a started task. */
  longestChain: { keys: string[]; ms: number; codingMs: number; notCodingMs: Partial<Record<State | "gates" | "unstarted", number>> } | null;
  /** ms of the wave's wall time in which no agent ran: no orchestrator turn, review, running task agent or running scout. */
  idleMs: number;
}
export interface WaveTable {
  wave: string;
  tag: string;
  plan: string;
  /** ISO: when it was computed; a final wave's is its kept one. */
  at: string;
  /** By `AgentRun.started`, oldest first. */
  rows: WaveTableRow[];
  byRole: Partial<Record<AgentType, RoleSum>>;
  flow: WaveFlow;
  /** The one note saying which figures are estimates (characters divided by the factory's chars-per-token). */
  estimated: string;
}
/** One agent, wherever it ran (contract `metrics`). */
export interface AgentRun {
  /** `<type>:<id>`, its `contexts.get` handle. */
  id: string;
  type: AgentType;
  /** The Pi session that caused it; null for a plan's own agents (architect, plan scouts). */
  origin: string | null;
  /** The plan store it ran for; null outside a plan. */
  plan: string | null;
  /** The wave's id; null outside a wave. */
  wave: string | null;
  /** The id of the task it belongs to (its coder or documenter, its scouts); null otherwise. */
  task: string | null;
  /** ISO, its first call. */
  started: string;
  /** ms at work; null: unknown. */
  time: number | null;
  /** Its own model calls; null: unknown (no session file). A session without a call is zero. */
  usage: Usage | null;
  /** The first-turn usages of its sessions summed; null without one. */
  firstTurn: Usage | null;
  active: boolean;
}
// Insights (contract insights-answer): dollars and ms, unrounded; null means unknown, never 0 for unknown.

/** Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). */
export type FiveNumbers = { min: number; q1: number; median: number; q3: number; max: number; n: number };
/** A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0 without a coder or documenter row. */
export type InsightTask = { wave: string; key: string; title: string; durationMs: number | null; cost: number | null; rounds: number };
/** An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost. */
export type InsightOutlier = { metric: "wallMs" | "output"; agent: string; wave: string; tag: string; value: number; roleMedian: number; threshold: number };
/** One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total. */
export interface RoleInsight {
  agents: number;
  input: InputTokens;
  output: OutputTokens;
  cost: number | null;
  tokensByKind: { uncached: number; cacheRead: number; cacheWrite: number; output: number; reasoning: number };
  wallMs: { sum: number | null; median: number | null };
  turns: number;
  failedCalls: number;
  /** Its rows' `SessionFigures.probes` summed. */
  probes: number;
  box: { cost: FiveNumbers | null; wallMs: FiveNumbers | null; output: FiveNumbers | null };
  outliers: InsightOutlier[];
}
/** Every kind of part in an agent's first context. */
export const CONTEXT_PART_KINDS = ["systemPrompt", "brief", "map", "contracts", "other"] as const;
export type ContextPartKind = (typeof CONTEXT_PART_KINDS)[number];
/** `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. */
export const GATE_KINDS = ["task", "merge", "merge_batch", "plan", "landing", "proof"] as const;
export type GateKind = (typeof GATE_KINDS)[number];
export const PROVIDER_EVENT_KINDS = ["provider_error", "rate_limit", "overload", "retry", "stop_reason", "slow_response"] as const;
export type ProviderEventKind = (typeof PROVIDER_EVENT_KINDS)[number];
/** File counts of a repository's map by state. */
export type MapCoverage = { unexplored: number; stale: number; check: number; current: number };

/** ms and its share (0..1) of the whole it is part of; share null when that whole is 0. */
export type TimeShare = { ms: number; share: number | null };

/** Launch contexts of a role: chars summed over `launches`, `share` of their sum. */
export type LaunchComposition = { launches: number; chars: Record<ContextPartKind, number>; share: Record<ContextPartKind, number | null> };
/** Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope. */
export type RoleContext = {
  tokens: { uncached: number; cacheRead: number; output: number };
  medianPerAgent: { uncached: number; cacheRead: number; output: number } | null;
  cacheShare: number | null;
  launch: LaunchComposition | null;
};

/** A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. */
export const RUNTIME_PARTS = ["landing", "gateRun", "orchestrating", "agents", "gateQueue", "reviewWait", "answerWait", "slotWait", "unaccounted"] as const;
export type RuntimePart = (typeof RUNTIME_PARTS)[number];
/** Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment. */
export type GateTime = { runs: number; failed: number; queueMs: number; runMs: number };
export type RuntimeBreakdown = {
  wallMs: number;
  parts: Record<RuntimePart, TimeShare>;
  gates: Partial<Record<GateKind, GateTime>>;
  /** Gate step durations summed by step name, most ms first. */
  steps: { name: string; runs: number; ms: number }[];
};
/** `breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered. */
export type RuntimeInsight = {
  waves: { wave: string; tag: string; breakdown: RuntimeBreakdown | null }[];
  total: RuntimeBreakdown | null;
};

/** Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. */
export type ToolInputShare = { tool: string; inTokens: number; share: number };

/** Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start. */
export type OrchestrationOverhead = {
  cost: number | null; costShare: number | null; output: number; outputShare: number | null;
  firstTask: { median: number | null; waves: { wave: string; tag: string; ms: number | null }[] };
};

/** Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow. */
export type WaveParallelism = { wave: string; tag: string; agentMs: number | null; wallMs: number; effective: number | null; codersAverage: number | null; codersPeak: number | null };
export type ParallelismInsight = { waves: WaveParallelism[]; box: FiveNumbers | null };

/** Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. */
export type ToolFailures = { tool: string; failures: number; byRole: Partial<Record<AgentType, number>> };
/** Probes of a tool, from the tool-failure logs. */
export type ToolProbes = { tool: string; probes: number; byRole: Partial<Record<AgentType, number>> };

/** waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. */
export type RoleWaiting = { waitingMs: number; wallMs: number; share: number | null; top: { agent: string; name: string; wave: string; tag: string; waitingMs: number; share: number }[] };
/**
 * Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the
 * most reading folders in use when one of them got its folder, and the latest cap; null for a role that waits for a
 * pi-slot (coders).
 */
export type FolderWaits = Partial<Record<AgentType, { waits: number; totalMs: number; medianMs: number; longestMs: number; peakInUse: number | null; cap: number | null }>>;

export type ErrorRow = { at: string; agent: string; role: AgentType; wave: string | null; model: string | null; provider: string | null; kind: ProviderEventKind; message: string; latencyMs: number | null };
/** Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null). */
export type ErrorLog = {
  rows: ErrorRow[];
  byKind: Partial<Record<ProviderEventKind, number>>;
  incidents: number;
  byProvider: Record<string, number>;
};

/** A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs. */
export type SpecificationOutcome = {
  plan: string; id: string;
  inputs: { at: string; requirements: number; textChars: number; estimate: string | null; repo: { sourceFiles: number; sourceChars: number; map: MapCoverage } } | null;
  waves: number; tasks: number; rounds: number;
  cost: number | null;
  durationMs: number | null;
};
/** One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. */
export type InsightLane = { agent: string; role: AgentType; name: string; startMs: number; endMs: number | null };
/** One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. */
export type TrendPoint = { plan: string; landedAt: string; tasks: number; costPerTask: number | null; durationPerTask: number | null; cacheShare: number | null; roundsPerTask: number | null };
// What commands, agents and the machine cost (contract machine-usage)

/** Every figure is null when it could not be measured. */
export type MachineUsage = {
  cpuUserMs: number | null;
  cpuSystemMs: number | null;
  /** Time at least one of its processes waited for a core. */
  cpuStalledMs: number | null;
  memoryPeakBytes: number | null;
  pidsPeak: number | null;
};
/** Whom a command or agent works for; every field null when unknown. */
export type UsageSubject = { wave: string | null; plan: string | null; task: string | null; agent: string | null };
/** What a heavy command is. */
export type CommandUse = "check" | "suite" | "probe" | "browser" | "measurement";
/** The wait for cores before a command. */
export type CoreBooking = { cores: number; askedAt: string; gotAt: string };
/** One measured command. */
export type CommandFact = UsageSubject & {
  machine: string;
  use: CommandUse | null;
  /** A stable name to group runs by: a gate step's command line, led by `FACTORY_OWN_TESTS=1 ` when it ran only the change's own tests; else the command's first words. */
  command: string;
  /** null: it booked no cores. */
  booking: CoreBooking | null;
  startedAt: string;
  endedAt: string;
  exit: number | null;
  /** False: the core limit could not be enforced (no cgroup of its own). */
  limited: boolean;
  usage: MachineUsage;
  /** The named tests it ran (contract test-runs); absent: it reported none. */
  tests?: { name: string; outcome: "passed" | "failed" }[];
};
/** The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory runs. */
export type MachineSample = {
  at: string;
  machine: string;
  cpuStalledShare: number | null;
  memoryStalledShare: number | null;
  memoryAvailableBytes: number | null;
  heavy: { cpuStalledShare: number | null; commands: number } | null;
  agents: { cpuStalledShare: number | null; running: number } | null;
  /** CPU ms (user and system) the sampler's own process used since its previous sample. */
  recorderCpuMs?: number | null;
};

/** Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. */
export type Spread = { median: number | null; p95: number | null };
/** The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none is; a peak is the highest known. */
export type CommandInsight = {
  use: CommandUse | null;
  command: string;
  runs: number;
  /** Runs without any known usage figure. */
  unmeasured: number;
  /** `runs` per hour of the window. */
  runsPerHour: number | null;
  cpuUserMs: number | null;
  cpuSystemMs: number | null;
  cpuStalledMs: number | null;
  /** Per run: (cpuUserMs + cpuSystemMs) / (endedAt - startedAt). */
  coresUsed: Spread;
  memoryPeakBytes: number | null;
  pidsPeak: number | null;
  /** Per run with a booking: gotAt - askedAt, ms. */
  coreWaitMs: Spread;
};
/** `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known. */
export type UsageSum = { count: number; unmeasured: number; usage: MachineUsage };
/** What worked for one subject: its agents' launches and its measured commands. */
export type SubjectUsage = { agents: UsageSum; commands: UsageSum };
/** One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1. */
export type PressurePoint = {
  at: string;
  cpuStalledShare: number | null;
  heavyCpuStalledShare: number | null;
  agentsCpuStalledShare: number | null;
  memoryStalledShare: number | null;
  /** The lowest of the span. */
  memoryAvailableBytes: number | null;
  /** The highest of the span. */
  agentsRunning: number | null;
  /** The highest of the span. */
  heavyCommands: number | null;
};
export type MachineInsight = {
  /** null: facts written before machines were named. */
  machine: string | null;
  /** Most CPU time first. */
  commands: CommandInsight[];
  /** Agent launches by role. */
  roles: Partial<Record<AgentType, UsageSum>>;
  /** `key`: the task's key where a wave of the scope knows the task, else null; `task`: as the facts name it. */
  tasks: ({ wave: string | null; task: string; key: string | null } & SubjectUsage)[];
  waves: ({ wave: string; tag: string | null } & SubjectUsage)[];
  /** Means over the window's samples. */
  stalled: { cpu: number | null; heavyCpu: number | null; agentsCpu: number | null; memory: number | null };
  pressure: PressurePoint[];
  samples: number;
  /** The sampler's own CPU ms in the window, summed; null: no sample carries it. */
  recorderCpuMs: number | null;
};

/** One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it. */
export type TaskRound = {
  round: number;
  cause: RoundTrigger;
  startedAt: string | null;
  /** The next round's start, for the last the task's end; null while open. */
  endedAt: string | null;
  /** CPU ms of the task's agent within the round: the difference of its readings around the round; null for an agent without readings. */
  agentCpuMs: number | null;
  /** CPU ms of the task's measured commands started in the round; null when one is unmeasured, or none is recorded though the round ran gates or the task never had one. */
  commandCpuMs: number | null;
  /** Of the model calls made in the round. */
  cost: number | null;
  /** The next round was opened by `gates`, `tests`, `review` or `protected`, or the task ended without a merge. */
  discarded: boolean;
};
/** Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. */
export type TaskTime = {
  wave: string;
  key: string;
  /** Waiting for a slot (`slot_wait` spans), for a gate to start (gate facts) and for cores (the commands' bookings). */
  queuedMs: number | null;
  /** In model calls (`CoderTime`). */
  modelMs: number | null;
  /** In tool calls (`CoderTime`), without the agent's own test runs and their wait for cores (`command` facts). */
  toolsMs: number | null;
  /** Gate runs (gate facts) and measured check, suite and probe commands outside them (`command` facts). */
  testsMs: number | null;
  /** Waiting for a reviewer and under review (`CoderTime`). */
  reviewMs: number | null;
  /** Empty: no row of its agent is kept. */
  rounds: TaskRound[];
  /** Over its discarded rounds; a sum is null when any part of it is unknown. */
  discarded: { rounds: number; agentCpuMs: number | null; commandCpuMs: number | null; cost: number | null };
};
/** A wave a finding or the costliest list names; `figure`: its own figure in words. */
export type SummaryWave = { wave: string; tag: string; figure: string };
/** One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves. */
export type InsightFinding = { key: string; tone: "worse" | "better" | "note"; title: string; detail: string; waves: SummaryWave[] };
/** The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds, those a check, a review, a conflict, a retry or the like sent back; a round a message opened does not count. */
export type InsightDay = { day: string; tasks: number; costPerTask: number | null; taskMs: number | null; sentBackShare: number | null };
/** What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. */
export type InsightSummary = {
  from: string;
  baselineFrom: string;
  /** Merged tasks of each span. */
  recentTasks: number;
  baselineTasks: number;
  /** Fewer merged tasks or waves than the rules need, in the recent span; `findings` is then empty. */
  isTooSmall: boolean;
  /** The same for the span before: nothing is then called better or worse. */
  isBaselineTooSmall: boolean;
  findings: InsightFinding[];
  /** Oldest first, the days without a merged task left out. */
  days: InsightDay[];
  /** Recent waves whose cost per merged task is an outlier (above Q3 + 1.5 x IQR), most dollars first. */
  costliest: SummaryWave[];
};
/** What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison). */
export type WaveMeasures = {
  wave: string;
  tag: string;
  plan: string;
  /** The factory release of its first launch, and every release its agents were launched by, in order of first use. Null and [] without launch facts. */
  release: string | null;
  releases: string[];
  /** The distinct models its coders and documenters ran on, sorted. */
  coderModels: string[];
  /** Its first orchestrator launch; without an orchestrator its first launch of any agent. */
  startedAt: string | null;
  mergedAt: string | null;
  /** From `startedAt` to `mergedAt`; null unless merged. */
  startToMergeMs: number | null;
  /** Waiting for earlier waves before its start. */
  queuedMs: number;
  /** Waiting for earlier waves with its work done, before its merge. */
  mergeHoldMs: number;
  /** `startToMergeMs` without `mergeHoldMs`: what the wave itself took. */
  workMs: number | null;
  /** Costs over the agents or turns whose cost is known; null when none is. */
  cost: number | null;
  orchestratorCost: number | null;
  reviewCost: number | null;
  /** `acted`: how many are known to have changed or told something. Null: the wave predates the record of wake-ups. */
  wakeUps: { reason: WakeReason; count: number; acted: number; cost: number | null }[] | null;
  /** Its reviews by scope; "unknown": recorded before scopes were. */
  reviews: { scope: ReviewScope | "unknown"; count: number; cost: number | null; ms: number }[];
};
/** The figures of the waves whose coders ran on `coderModels`; null: all waves of the side. */
export type ComparedGroup = {
  coderModels: string[] | null;
  waves: number;
  startToMergeMs: FiveNumbers | null;
  workMs: FiveNumbers | null;
  queuedMs: FiveNumbers | null;
  mergeHoldMs: FiveNumbers | null;
  cost: FiveNumbers | null;
  orchestratorCost: FiveNumbers | null;
  reviewCost: FiveNumbers | null;
  /** Summed over the `waves` that recorded wake-ups; null when none did. */
  wakeUps: { waves: number; byReason: NonNullable<WaveMeasures["wakeUps"]> } | null;
  reviews: WaveMeasures["reviews"];
};
/** The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per set of coder models. */
export type WaveComparison = {
  /** `at`: the asked time, or when the asked release first launched an agent. `release`: its full commit, null for a time. */
  split: { at: string; release: string | null };
  before: ComparedGroup[];
  after: ComparedGroup[];
  /** Ids of the merged waves on both sides of the split or, for a release, with no known release: counted nowhere. */
  leftOut: string[];
};
/** The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed. */
export type StandstillFigure = {
  plan: string;
  /** Monday of the UTC week it began in, YYYY-MM-DD. */
  week: string;
  cause: StandstillCause | WaveReason | "unrecorded";
  count: number;
  ms: number;
};
/** How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was asked and it waited for no other wave. */
export type StandstillInsight = {
  coveredWaves: number;
  /** Waves that predate the run facts: their standstills are unknown. */
  uncoveredWaves: number;
  /** Longest first. */
  figures: StandstillFigure[];
};
/** The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all. */
export interface Insights {
  version: number;
  scope: { kind: "all" } | { kind: "wave"; wave: string; tag: string; plan: string };
  /** ISO, when computed. */
  at: string;
  waves: number;
  /** The note on which figures are estimates. */
  estimated: string;
  /** `cacheShare`: cache reads over all input tokens of every row, 0..1; null without input tokens. */
  totals: { cost: number | null; wallMs: number | null; tasks: number; cacheShare: number | null };
  tasks: InsightTask[];
  roles: Partial<Record<AgentType, RoleInsight>>;
  taskBox: { durationMs: FiveNumbers | null; cost: FiveNumbers | null };
  lanes: InsightLane[] | null;
  trend: TrendPoint[] | null;
  /** The scope's wave ids recorded from their declaration (`covered`) and those that predate the run facts. */
  facts: { covered: string[]; uncovered: string[] };
  context: Partial<Record<AgentType, RoleContext>>;
  runtime: RuntimeInsight;
  toolInput: Partial<Record<AgentType, ToolInputShare[]>>;
  overhead: OrchestrationOverhead;
  parallelism: ParallelismInsight;
  /** Most failures first; null: no tool-failure log covers the scope. */
  failures: ToolFailures[] | null;
  /** Most probes first; null: no tool-failure log covers the scope. */
  probes: ToolProbes[] | null;
  waiting: Partial<Record<AgentType, RoleWaiting>>;
  folderWaits: FolderWaits;
  /** null: no wave of the scope is covered. */
  errors: ErrorLog | null;
  /** null in a wave scope. */
  specifications: SpecificationOutcome[] | null;
  /** The facts of the window `from` (included) to `to` (excluded), ISO; the other sections follow the scope alone. */
  machine: { from: string; to: string; machines: MachineInsight[] };
  /** One per task of `tasks`, same order. */
  taskTimes: TaskTime[];
  /** null in a wave scope; absent in the answer of a release before it. */
  summary?: InsightSummary | null;
  /** One per wave of the scope; absent in the answer of a release before it. */
  measures?: WaveMeasures[];
  /** null without `split`; absent in the answer of a release before it. */
  comparison?: WaveComparison | null;
  standstills: StandstillInsight;
}
/** Data a derivation could not know; `why`: one line. */
export interface Unknown {
  kind: "wave" | "agent";
  id: string;
  why: string;
}
/** One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. */
export interface AgentRow extends AgentRun {
  /** Its latest recorded launch; null while none is recorded (a wave reviewer before its first review). */
  agent: AgentLaunch | null;
  /** Its wave's tag for display; null outside a wave. */
  tag: string | null;
  /** The tokens its session holds now; null before a request. */
  context: number | null;
  /** `cacheHitRate(usage)`: cache reads over all input tokens, 0..1; null without input tokens. */
  cacheHit: number | null;
  /** The Pi session ids of all its sessions (`findSession`), oldest first: an orchestrator, reviewer and coder have one, an architect one per turn, a scout one; empty when none is known. */
  sessionIds: string[];
  /** Its state in its type's own words. */
  status: string;
  name: string;
  /** What it does now, or what it is for. One line. */
  description: string;
}
/**
 * A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
 * writing. `context`: the tokens its session holds now.
 */
export interface OrchestratorView {
  /** The wave it orchestrates: id, tag, plan store. */
  wave: string;
  tag: string;
  plan: string;
  /** Its last recorded launch. */
  agent: AgentLaunch | null;
  /** Its own calls, cost in dollars. */
  usage: Usage | null;
  context: number | null;
  /** Its turns' wall time in ms. */
  time: number;
  /** What its running turn does: orchestrating the wave, a ruling, relaying changes to its coders, writing the wave's changelog entry, or answering the coder of the task `task` (its key); null while no turn runs. */
  doing: "orchestrating" | "ruling" | "relaying" | "changelog" | { task: string } | null;
  contracts: { name: string; op: unknown }[];
  tasks: { key: string; title: string }[];
  questions: { task: string; question: string; answer: string }[];
}
/** The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans. */
export type BrainstormAnswer = BrainstormLook & { version: number; graph: BrainstormGraph; work: WorkGraph };
/** An ended plan as its closed row shows it. */
export type BrainstormSettledPlan = {
  /** Hash of the plan's part: changes whenever the part does. */
  key: string;
  /** Earliest start and latest end over its waves, tasks and agents, `end` null while one of them has none; null when none carries time. */
  span: GraphSpan | null;
  tasksDone: number;
  tasksTotal: number;
  openPoints: number;
  /** Sums over the plan's agents, each handle once; null when there is none or one is unknown. */
  tokens: GraphTokens | null;
  cost: number | null;
};
/**
 * The answer of `brainstorm.get` with `foldEnded`: without what hangs under ended plans (`BrainstormPlanPart`), which `brainstorm.details` answers.
 * - `settledPlans`: every ended plan by its record's id
 * - `work` keeps a wave or task of an ended plan that a node outside the plan's part names in `after`, with its wave: the part holds it too
 */
export type BrainstormSlimAnswer = BrainstormAnswer & { settledPlans: Record<string, BrainstormSettledPlan> };
/** What hangs under one ended plan: its waves, tasks, agents, points and feedback, each list in the order of the whole answer. */
export type BrainstormPlanPart = { graphNodes: GraphNode[]; workNodes: WorkNode[]; points: BrainstormItem[]; feedback: BrainstormItem[] };
/** The answer of `brainstorm.details`; an id asked for that is unknown, or no ended plan, is left out. */
export type BrainstormDetails = {
  version: number;
  /** By plan id. */
  plans: Record<string, { key: string; part: BrainstormPlanPart }>;
};
/**
 * The answer of `waves.list`.
 * - `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
 * - `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
 * - `workspaces`: the open workspaces of the listing's repository, every open one without a repository
 */
export type WavesListAnswer = { version: number; waves: WaveView[]; orchestrators: OrchestratorView[]; plans: PlanView[]; tree: FactoryTree; agents: AgentTable; brainstormRef: Pick<BrainstormLook, "repo" | "store"> | null; brainstorm: BrainstormAnswer | null; workspaces: WorkspaceView[] };
/** A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. The optional ones are absent in the answer of a release before them. */
export type WaveListRow = Pick<WaveView, "id" | "tag" | "repo" | "title" | "stage" | "reason" | "running" | "interrupted" | "attention" | "counts"> &
  Partial<Pick<WaveView, "origin" | "createdAt" | "usage">> & {
    /** When it merged, else its last review's time; null before both. */
    endedAt?: string | null;
    tasks: Pick<WaveView["tasks"][number], "id" | "state">[];
  };
/**
 * Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
 * - `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: `tree.header.cost`
 */
export type WavesListParts = Omit<WavesListAnswer, "version"> & { waveRows: WaveListRow[]; activeAgents: AgentRow[]; cost: number | null };
export type WavesListPart = keyof WavesListParts;
/** The parts of the full answer, which a call without `parts` gets. */
export const WAVES_LIST_FULL_PARTS = ["waves", "orchestrators", "plans", "tree", "agents", "brainstormRef", "brainstorm", "workspaces"] as const satisfies readonly WavesListPart[];
/** The parts a call gets only by name. */
export const WAVES_LIST_SHORT_PARTS = ["waveRows", "activeAgents", "cost"] as const satisfies readonly WavesListPart[];
/** The answer of `waves.list` with `parts`: `version` and the parts named, any other absent. */
export type WavesListPartsAnswer = { version: number } & Partial<WavesListParts>;
export type TreeRowKind = "architect" | "plan" | "wave" | "finished" | "orchestrator" | "reviewer" | "task" | "scout" | "why" | "brainstorm" | "brainstorm-item" | "workspace";
/** The type column: an agent's role, or the stage of a row that is no single agent. */
export type TreeRowType = AgentType | "plan" | "wave";
export type TreeMark = "working" | "done" | "cancelled" | "attention" | "question" | "waiting";
/** `<done>/<total> tasks` or `<done>/<total> specifications`. */
export type TreeCount = { done: number; total: number; of: "tasks" | "specifications" };
export const PLAN_MAP_KEYS = ["pagesDelivered", "pagesCurrent", "pagesCited", "confirms", "replacements", "refusedWrites"] as const;
/** A plan's map numbers, summed over its stores' map reports. */
export type PlanMap = Record<(typeof PLAN_MAP_KEYS)[number], number>;
export interface TreeRow {
  /** Unique in the tree and the same at every read, starting with its group: a surface keys its open state on it. */
  id: string;
  kind: TreeRowKind;
  mark: TreeMark | null;
  /** ms. */
  time: number | null;
  /** Output tokens of all the agent's own calls, every round; null on a row that is no single agent. */
  context: number | null;
  tier: Tier | null;
  /** On a row that is no single agent: shown where context and tier are. null on an agent's row. */
  count: TreeCount | null;
  type: TreeRowType | null;
  name: string;
  /** The conventional `type(scope)` prefix of the row's title, with `!`; "" without one. */
  prefix: string;
  /** On a titled row (wave, task): the title's text after `prefix`. */
  description: string;
  /** What moves a wave of `now` now, or why it waits; "" on every other row. */
  step: string;
  /** Shown after the description, in order; the first to give way to the width. */
  facts: string[];
  /** Dollars, unrounded. */
  cost: number | null;
  /** One or two words; empty: none. */
  status: string;
  /** Open by default; without meaning for a row with no rows. */
  open: boolean;
  /** What a click opens: the task's id for `task`, the plan's store for `architect`, the wave's id for the others. */
  detail: { kind: "task" | "orchestrator" | "reviewer" | "architect"; id: string } | null;
  /** On a plan row whose stores have a map report; null elsewhere. */
  map: PlanMap | null;
  rows: TreeRow[];
}
export interface TreeHeader {
  /** Agents at work now. */
  active: number;
  /** Dollars, unrounded: the session's total (`sessionRuns`); null: none known. */
  cost: number | null;
  /** Over the done tasks of the newest `RECENT_PLANS` ended plans. */
  perTask: PerTask;
}
export interface FactoryTree {
  header: TreeHeader;
  now: TreeRow[];
  plans: TreeRow[];
  history: TreeRow[];
  /** What the tree's numbers could not know; empty when all is known. */
  unknown: Unknown[];
}
export interface AgentTable {
  /** The agents of `window` (`agentTable`), by `started`, oldest first. */
  rows: AgentRow[];
  window: Window;
  /** `byType` over `rows`: one per type, in the order of the type's first row. */
  foot: TypeTotal[];
  /** `byType` over the session's runs (`sessionRuns`): their costs sum to `TreeHeader.cost`. */
  totals: TypeTotal[];
}
export type TypeTotal = { type: AgentType; count: number; cost: number | null; time: number | null };
/** Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`), `plans` the newest `n`. */
export type Window = { kind: "all" } | { kind: "listed"; ms: number } | { kind: "plans"; n: number };
/**
 * Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
 * `allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.
 */
export interface PerTask {
  window: Window;
  plans: number;
  tasks: number;
  cost: number | null;
  allInCost: number | null;
  time: number | null;
  throughput: number | null;
}

export interface WorkspaceConflict {
  files: string[];
  target: string;
  /** The proven target commit it was found with, the same until it is resolved or grows; absent for markers alone. */
  since?: string;
  /** The files the factory told a running agent itself, resolved ones included; absent when none. */
  toldFiles?: string[];
}

// Figures export (contract `factory-figures-answer`): one row per finished wave, task, agent, review and gate run, for
// programs. Dollars and ms, unrounded; null or an absent optional field is unknown, never 0. No free text, and a map
// keyed by data or an enum goes out as a list.

export type FiguresExport = {
  version: (typeof ANSWER_VERSIONS)["figures.export"];
  /** Full commit of the release that computed this answer; null: run from a checkout. */
  release: string | null;
  at: string;
  waves: FiguresWaveRow[];
  tasks: FiguresTaskRow[];
  agents: FiguresAgentRow[];
  reviews: FiguresReviewRow[];
  gates: FiguresGateRow[];
};
export type SeverityCount = { severity: Severity; count: number };
type FiguresChain = NonNullable<WaveFlow["longestChain"]>;
export type FiguresFlow = Omit<WaveFlow, "longestChain"> & {
  longestChain: (Omit<FiguresChain, "notCodingMs"> & { notCodingMs: { state: keyof FiguresChain["notCodingMs"]; ms: number }[] }) | null;
};
export type FiguresWaveRow = Omit<WaveMeasures, "release" | "reviews"> & {
  /** The release that ran the wave (`WaveMeasures.release`), not the one that computed the row. */
  launchRelease: string | null;
  stage: "merged" | "cancelled";
  /** It has run facts. */
  isCovered: boolean;
  beganAt: string;
  endedAt: string;
  wallMs: number | null;
  /** null: not covered. */
  runtimeParts: { part: RuntimePart; ms: number }[] | null;
  agentMs: number | null;
  flow: FiguresFlow;
};
/** A task that left `pending`; merged is state "done". */
export type FiguresTaskRow = Pick<TaskTime, "wave" | "key" | "queuedMs" | "modelMs" | "toolsMs" | "testsMs" | "reviewMs" | "rounds" | "discarded"> & {
  /** The task's id. */
  task: string;
  role: TaskRole;
  state: State;
  durationMs: number | null;
  cost: number | null;
  roundCount: number;
};
export type FiguresAgentRow = Omit<WaveTableRow, "id" | "name" | "figures" | "reviewer"> & {
  wave: string;
  /** The `<type>:<id>` handle. */
  agent: string;
  /** The id of the task it worked for. */
  task: string | null;
  startedAt: string;
  figures: (Omit<SessionFigures, "tools"> & { tools: ({ tool: string } & ToolUse)[] }) | null;
  reviewer?: Omit<ReviewerFigures, "findings"> & { findings: SeverityCount[] };
  /** null: not covered. */
  launches: number | null;
  launchChars: { part: ContextPartKind; chars: number }[] | null;
};
export type FiguresReviewRow = {
  id: string;
  wave: string;
  /** null: the wave's own review. */
  task: string | null;
  at: string;
  round: number;
  /** null: recorded before scopes were. */
  scope: ReviewScope | null;
  verdict: "approved" | "rejected" | "failed";
  status: string;
  session: string | null;
  tier: Tier;
  model: string;
  thinking: string | null;
  findings: SeverityCount[];
  usage: Usage;
  wallMs: number;
};
export type FiguresGateRow = {
  id: string;
  kind: GateKind;
  machine: string | null;
  wave: string | null;
  plan: string | null;
  /** The task's id where it is a wave's task. */
  task: string | null;
  queuedAt: string;
  startedAt: string;
  endedAt: string;
  queueMs: number;
  runMs: number;
  /** `aborted`: killed or a broken environment, which `insights` does not count as failed. */
  outcome: "passed" | "failed" | "aborted";
  steps: { name: string; durationMs: number; exit: number }[];
  tests: { run: number; failed: number } | null;
  merges: number | null;
};

// Workspaces (contract `workspaces`): a long-lived worktree an outside agent works in, landed through the factory.

export type WorkspaceState = "open" | "conflict" | "landing" | "reviewing" | "landed" | "released";
/** The actions whose acceptance depends on the workspace's state. */
export const WORKSPACE_ACTIONS = ["workspaces.sync", "workspaces.land", "workspaces.review", "workspaces.commitMessage", "workspaces.changelog", "workspaces.rename", "workspaces.release"] as const;
export type WorkspaceActionName = (typeof WORKSPACE_ACTIONS)[number];
/** The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. */
export type WorkspaceView = {
  /** Opaque, stable, unique per machine. */
  id: string;
  /** The repository's name as `repos.list` knows it. */
  repo: string;
  title: string;
  /** The opaque caller handle given at open (e.g. a thread id); the factory never interprets it. */
  owner: string | null;
  branch: string;
  /** The branch it forked from and lands on: the repository's default branch. */
  target: string;
  /** The absolute worktree path the outside agent works in; null once released. */
  path: string | null;
  state: WorkspaceState;
  /** The commit of `target` last merged in. */
  base: string;
  /** The commit its branch started on, kept when a released workspace is gone on with; absent in one opened by an older release. */
  startCommit?: string;
  /** Commits on `target` not yet merged in. */
  behind: number;
  /** Set while the worktree holds conflict markers from a sync, or the branch's commits conflict with `target`. */
  conflict: WorkspaceConflict | null;
  /**
   * `failed`: any other refusal (a git operation in progress, uncommitted protected paths, the primary checkout's files
   * collide); `detail` says what and the way out. After a landing `detail` is set only when `branch` stays with work that did not land.
   */
  lastLand: { ok: true; commit: string; detail?: string } | { ok: false; reason: "conflict" | "gates" | "empty" | "moved" | "failed"; detail: string } | null;
  /** `brief`: the user's intent as the outside agent wrote it for this review; absent when it gave none. */
  review: { state: "running"; brief?: string } | { state: "done"; verdict: "approve" | "changes"; findings: string[]; brief?: string } | null;
  /** The message the user agreed to, committed as it is by the landing; absent while none is stored. */
  commitMessage?: string;
  /**
   * The full gates on the landed commit; null before the landing and when the repository has no `merge_gates`, absent
   * in an answer of an older release. It moves on after `state` is `landed`.
   */
  fullRun: {
    /** The proof's id. */
    proof: string;
    /** `failed`: a gate failed. `error`: the run itself broke (environment, worktree, interrupted runner): no fix task. A flaky pass is `passed`. */
    state: "running" | "passed" | "failed" | "error";
    /** The command of the failed gate, or what broke; null while running or passed. */
    failing: string | null;
    /** The task that repairs the target; null unless `failed`, and when its start failed. */
    fixTask: { id: string; title: string } | null;
  } | null;
  createdAt: string;
  /** Always `createdAt`; nobody reads it. Kept for the same reason as `releasesAt`: both go with the next break of `waves.list`. */
  lastActiveAt: string;
  /** Always null: a workspace never ends by its age. Kept because removing a path raises the answer's version, which an older client refuses. */
  releasesAt: string | null;
  /** The actions its state accepts now; `workspaces.land` and `workspaces.release` still answer `busy` while an agent's turn runs. */
  actions: WorkspaceActionName[];
  /** Dollars of the agents the workspace caused (commit-message writer, reviewer). */
  cost: number;
};
/** The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. */
export type WorkspacesListAnswer = { version: number; workspaces: WorkspaceView[] };
/** The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled. */
export type WorkspaceSync = { merged: number; base: string; conflict: WorkspaceView["conflict"]; reinstalled: string[] };

/** What the explainer of one repository's findings does (`explainers.wake`, `explainers.cleanUp`, `explainers.get`). */
export interface ExplainerState {
  /** The primary checkout. */
  repo: string;
  /** The kind of the run at work. */
  running: "explain" | "clean-up" | null;
  /** The findings of that run; `exploration`: the path of their log. */
  findings: { exploration: string; id: string }[];
  /** Reported findings still to be explained, those of the run at work not counted. */
  waiting: number;
  /** Until when few new findings are held back to be explained together. */
  coolingDownUntil: string | null;
  /** The requested, unfinished clean-up; `left`: the findings it has not checked yet. */
  cleanUp: { since: string; left: number } | null;
}

// Map views (`map.agentView`): what an agent sees of a repository's map; tokens are characters / 4, rounded up.

/** `orchestrator` is the orchestrator, `coder` every role launched on a task's paths. */
export const MAP_VIEW_ROLES = ["orchestrator", "coder"] as const;
export type MapViewRole = (typeof MAP_VIEW_ROLES)[number];
/** `always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory. */
export type MapPartKind = "always" | "on-demand";
/** One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part. */
export type MapViewPart = { name: string; path: string; kind: MapPartKind; chars: number; tokens: number; text: string };
/** `note` only when the map cannot be read: then `parts` is empty. */
export interface MapAgentView {
  repo: string;
  role: MapViewRole;
  parts: MapViewPart[];
  alwaysTokens: number;
  onDemandTokens: number;
  totalTokens: number;
  note?: string;
}

/** `yaml`: a section without a sensible field, edited as YAML text. `commands`: argv lists, `words`: one argv or a list of strings. */
export type FormControl = "switch" | "number" | "commands" | "words" | "choice" | "choices" | "text" | "yaml";
export type FormGroup = "Sessions" | "Landing" | "Checks" | "Agents" | "Preview" | "More";

/** How a value of `factory.yaml` is shown in the setup form; every row of the factory's tables of keys and settings has to say it. */
export interface FormField {
  title: string;
  /** One sentence for a user who does not know the key. */
  help: string;
  group: FormGroup;
  control: FormControl;
  choices?: readonly string[];
  /** Shown at once; the others wait in their collapsed group. */
  isMain?: true;
}

/** The fields of one key by their path below it, `""` being the key itself. */
export type FormFields = Record<string, FormField>;

/** One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing). */
export type ShownField = FormField & { path: string[]; default: unknown };

/** One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file. */
export interface FormChange {
  path: string[];
  value?: unknown;
  yaml?: string;
}

export interface ConfigForm {
  repo: string;
  /** The repository has a `factory.yaml` already; else `text` is a draft with what was found in the checkout. */
  exists: boolean;
  /** The branch a save commits to; null: none, see `blocked`. */
  branch: string | null;
  text: string;
  /** The file as a value; null when `text` is no valid YAML mapping. */
  values: Record<string, unknown> | null;
  fields: ShownField[];
  /** The text of each section edited as YAML that is set, by its path joined by dots, comments included. */
  sections: Record<string, string>;
  /** The working copy's file differs from the committed one: a save commits that too. */
  hasUncommitted: boolean;
  /** How many commits of `branch` its upstream lacks, which a push would take along; null without an upstream. */
  unpushed: number | null;
  /** Why nothing can be saved. */
  blocked: string | null;
}
