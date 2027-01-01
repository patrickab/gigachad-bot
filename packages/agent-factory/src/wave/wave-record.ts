/**
 * A wave's record: its declaration types, its events and the fold from them to its state, with the stage table and the
 * pure readers of events. Pure: no I/O, no process; `wave-store.ts` keeps the log and folds it through `applyWaveEvent`.
 * - Invariant 8, a wave never waits silently: a `stage` event may carry `detail`, one sentence on why
 * - `WaveFold.mergeHold` opens at a `building` stage event with `built`, or with the `detail` by which a release before
 *   `built` told the hold; the next event that changes the stage or adds a task closes it
 * - The `detail` of a wait for the gate proof (`gateProofWaitDetail`) is the only trace of that wait in a log: the
 *   standstill figure reads it from past waves, so its wording stays
 * - A `gate` event stores the `GateStep`s of its run as `gates.ts` gives them; the fold maps them to `WaveGate`
 * - A change of `applyWaveEvent` or `WaveFold` raises `WAVE_FOLD.version` in `wave-store.ts`
 */
import type { EarlierFinding, Finding, FindingAnswer, FindingRuling, LandingCommit, Reads } from "agent-definitions/contracts";
import { entryText, type Landing } from "memory-store/changelog";
import { type AgentLaunch, type DecisionAsk, type PointsSummary, type Standstill, type StandstillCause, type State, type TaskRole, type ThinkingLevel, type Tier, type Timeout, type WaveDeclaration, type WaveGate, type WaveMerge, type WaveReason, type WaveReview, type WaveStage, type WaveUpdate } from "../answers.ts";
import { PLAN_WAVE_RULES, RULES, type CentralBranch, type SyncConflict } from "../central-worktree/central.ts";
import { readFindings, readSeverityCounts, type RecordedFinding } from "../task/findings.ts";
import { gateStepPassed } from "../task/gates.ts";
import type { GateStep } from "../answers.ts";
import { OUTPUT_LIMIT_REASON } from "../task/output-limits.ts";
import type { ContractChange } from "./contracts.ts";
import type { FactoryCard } from "../base/card.ts";
import type { Kept } from "../agents/metrics.ts";
import { closeSpan, isFinal, type Spent } from "../task/state.ts";
import { type StructuredBody, type TaskBody } from "../task/task-shape.ts";
import { outputTail } from "../base/util.ts";
import { stuckTestKey, type StuckTest } from "../pool/test-streaks.ts";

/**
 * A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
 * `[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
 * of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
 * given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
 * absent: only the wave's final review sees its change.
 */
export type WaveTaskEntry = { key: string; title: string; after: string[]; model?: Tier; role?: TaskRole; files?: string[]; reads?: Reads; review?: boolean; id: string } & TaskBody;

/**
 * One row per stage: `rests`: no runner drives it (`queued` too: a wave it waits for pokes it once built,
 * `pokeLinkedWaves`); `final`: nothing leaves it; `attention`: it waits for the supervisor (`interrupted` and stuck too:
 * `WaveView.attention`); `closed`: it takes no more tasks (`merging` too: its central branch is in the merge queue);
 * `keepsReview`: entering it does not begin the review; `tasksMerged`: all its tasks are merged into its central branch
 * (whether a wave after it may start is `WaveFold.isBuilt`).
 */
type StageRules = { rests: boolean; final?: true; attention?: true; closed?: true; keepsReview?: true; tasksMerged?: true };
const WAVE_STAGES = {
  queued: { rests: true, keepsReview: true },
  orchestrating: { rests: false, keepsReview: true },
  building: { rests: false, keepsReview: true },
  reviewing: { rests: false, tasksMerged: true },
  merging: { rests: false, closed: true, tasksMerged: true },
  merged: { rests: true, final: true, closed: true, tasksMerged: true },
  blocked: { rests: true, attention: true, keepsReview: true },
  cancelled: { rests: true, final: true, closed: true, keepsReview: true },
} satisfies Record<WaveStage, StageRules>;
/** The stages with `final`. */
type FinalStage = { [Stage in WaveStage]: (typeof WAVE_STAGES)[Stage] extends { final: true } ? Stage : never }[WaveStage];
const stageRules = (stage: WaveStage): StageRules => WAVE_STAGES[stage];
export const waveRests = (stage: WaveStage): boolean => stageRules(stage).rests;

/** Blocked by a failed gate proof of its base or a failed suite: a green target tip may cure it (`retryOnGreenTarget`). */
export const isBlockedByGates = (fold: Pick<WaveFold, "stage" | "reason">): boolean => fold.stage === "blocked" && fold.reason === "gates";

/** What the active stages are judged on: the stored stage, its tasks' states, whether its scouts and its orchestrator work for it. */
export type StageFacts = { stage: WaveStage; tasks: (State | "pending")[]; scouting: boolean; orchestrating: boolean };

/**
 * Every stage that can be active at once, in the order a view shows them (`WaveView.stages`): a new one is one entry
 * here. `building` holds beside `orchestrating` while tasks the orchestrator wrote run or wait to start.
 */
const ACTIVE_STAGES: [name: string, isActive: (facts: StageFacts) => boolean][] = [
  ["queued", (facts) => facts.stage === "queued"],
  ["scouting", (facts) => facts.scouting],
  ["orchestrating", (facts) => facts.orchestrating],
  ["building", (facts) => facts.stage === "building" || (facts.stage === "orchestrating" && facts.tasks.some((state) => state === "pending" || !isFinal(state)))],
  ["reviewing", (facts) => facts.stage === "reviewing"],
  ["merging", (facts) => facts.stage === "merging"],
];

export function activeStages(facts: StageFacts): string[] {
  return ACTIVE_STAGES.filter(([, isActive]) => isActive(facts)).map(([name]) => name);
}
export const waveFinal = (stage: WaveStage): stage is FinalStage => stageRules(stage).final === true;
export const waveAttention = (stage: WaveStage): boolean => stageRules(stage).attention === true;
export const waveClosed = (stage: WaveStage): boolean => stageRules(stage).closed === true;
/** A wave past building: its tasks are all merged into its central branch and no message or handoff wakes its orchestrator. */
export const waveTasksMerged = (stage: WaveStage): boolean => stageRules(stage).tasksMerged === true;

/** A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "". */
export function tagPrefix(tag: string): string {
  return tag.slice(0, tag.lastIndexOf("/") + 1);
}

/** Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing merged was given up). */
export function milestoneEnded(stages: readonly WaveStage[]): boolean {
  return stages.every(waveFinal) && stages.includes("merged");
}

// DECISION GATE: Default wave thinking: factory constant, used when the wave declares none
/** The level of a wave whose declaration names none. */
export const DEFAULT_THINKING: ThinkingLevel = "medium";

/**
 * A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.
 * `answers`: how whoever fixes answered the earlier findings it was given; `earlier`: what the reviewer said of them.
 * Both absent when it was given none and in an event of an older release.
 * `ruled`: the wave's orchestrator had its turn on the review's disputed findings (`finding_ruling`), `at` its end.
 */
export type JudgedReview = Omit<WaveReview, "findings"> & { findings: Finding[]; answers?: FindingAnswer[]; earlier?: EarlierFinding[]; ruled?: { at: string; rulings: FindingRuling[] } };
/** A `Review` as its event holds it: its findings in the form of the release that wrote it. */
type RecordedJudgement<Review extends JudgedReview> = Omit<Review, "findings" | "ruled"> & { findings: readonly RecordedFinding[] };
/**
 * One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round
 * judged, `tree` the task worktree's tree it judged on `base` (the next review's diff starts there while the base stays),
 * `contracts` the hash of the contracts' text in its prompt (null: none), `change` the patch id of `tree` against
 * `base`: a later round with the same change takes an approval over unreviewed. `error`: why a failed run failed.
 */
export type WaveTaskReview = JudgedReview & { key: string; taskId: string; tree: string; base: string; change: string; contracts: string | null; error?: string };
/**
 * One final review of the wave. `contracts`: the hash of the contracts it was given under, without the wave's own
 * `decisions` (null: none; absent: recorded by an earlier release, unknown). `tree`: the git tree it judged; absent
 * without a reviewer run and in an event of an older release.
 */
export type WaveFinalReview = JudgedReview & { contracts?: string | null; tree?: string };
/** A passed `round` of a task without a review of its own: `tree` on `base` goes on to its merge as it is, and tasks stack on it. */
export type WaveTaskPass = { at: string; key: string; taskId: string; round: number; tree: string; base: string };
/**
 * Bringing the target or a source (`from`) in conflicted: the task `key` resolves it, whose worktree holds the wave's
 * central branch `head` with the commit `onto` merged in and the markers left (`wave-fixes.ts`). `files`: the conflicting
 * paths. `from` is missing in logs of finished waves of earlier releases: the target.
 */
export type WaveConflict = { at: string; phase: "review" | "merge" | "sync"; key: string; head: string; onto: string; files: string[]; from?: SyncConflict["from"] };

/** The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups in turn. */
export type OwnerNoteSection = "can_do" | "differs" | "limits" | "open";
/** An entry of a wave's closing that the owner sees, uses or must decide. */
export type OwnerNote = { section: OwnerNoteSection; text: string };

/** One line after the declaration. */
export type WaveEvent =
  /**
   * `by: "reviewer"`: the factory's fix task from the wave's fit findings (`reviewerFixEvents`), counted against
   * `REVIEWER_FIX_CAP`. `by: "plan"`: a minors task fixing the plan's minor points `points` (their ids), `closing` the
   * wave's closing one (contract minors-carry), `needs` the merged commit a carried one is about. Absent: the supervisor's or orchestrator's tasks.
   */
  | { at: string; kind: "tasks"; tasks: WaveTaskEntry[]; dropped?: string[]; by?: "reviewer" | "plan"; points?: string[]; closing?: true; needs?: string }
  | { at: string; kind: "task"; key: string; taskId: string; sessionId: string }
  /**
   * `built`: all the wave's tasks were merged into its central branch once, so waves after it may start. `standstill`:
   * with the stage `building`, the wave came to stand still by this cause; `detail` says its reason and what helps.
   */
  | { at: string; kind: "stage"; stage: WaveStage; reason: WaveReason | null; detail?: string; built?: true; standstill?: StandstillCause }
  /** A queued wave starts: its central branch is on `base`, the target's tip, it builds. */
  | { at: string; kind: "start"; base: string }
  /** `waves.retry` moved the central branch to the target's tip `base` and proved it again: `proof` absent when that tip is known green. */
  | { at: string; kind: "proof"; base: string; proof?: string }
  /**
   * The orchestrator ended a turn with `orchestration_done`. `goal`: the goal that turn was given. The string lists hold
   * every entry's text, owner and internal; `owner_notes` only the owner's (absent in an event written before it: none).
   * `plan_complete`: the wave needs no further task as far as the orchestrator knows; absent in an event of an older release: false.
   */
  | { at: string; kind: "orchestrated"; summary: string; goal: string; deviations?: string[]; owner_changes?: string[]; breaking?: string[]; follow_ups?: string[]; limits?: string[]; owner_notes?: OwnerNote[]; plan_complete?: boolean }
  /**
   * What the wave's orchestrator wrote once the review passed; the last one counts. `text`: its changelog entry, "" when it
   * gave none or the repository keeps no changelog. `summary`: its Markdown for the user, absent when it gave none.
   * `commit`: the message the wave lands with (`landingCommitOf`), absent when it gave no valid one and in an event of an older release.
   */
  | { at: string; kind: "changelog"; text: string; summary?: string; commit?: LandingCommit }
  /** The `GateStep`s of a suite (`review`, on `commit`) or a merge's gates. */
  | { at: string; kind: "gate"; phase: WaveGate["phase"]; steps: GateStep[]; commit?: string }
  | ({ kind: "review" } & RecordedJudgement<WaveFinalReview>)
  | ({ kind: "task_review" } & RecordedJudgement<WaveTaskReview>)
  /**
   * The orchestrator's turn on the disputed findings of the review of `round` ended: of the task `key`, null: of the wave.
   * `rulings` empty: it gave none, so the rejection stands.
   */
  | { at: string; kind: "finding_ruling"; key: string | null; round: number; rulings: FindingRuling[] }
  | ({ kind: "task_pass" } & WaveTaskPass)
  | ({ kind: "merge" } & WaveMerge)
  /** The counts of the wave's points, written with its merge once they are on the plan's list. */
  | ({ at: string; kind: "points" } & PointsSummary)
  /**
   * `contracts.apply` changed the contract `name` (its facts `paths`); `changes`: the changed parts. `done`: the wave's done tasks, reported to the supervisor (none for a change that only adds).
   * `by`: the Pi session that applied it (absent: none did).
   * `orchestrator`: the id of the wave whose orchestrator wrote the change (never told to that orchestrator).
   */
  | { at: string; kind: "contract"; name: string; paths: string[]; changes: ContractChange[]; done: string[]; by?: string; orchestrator?: string }
  /**
   * `tasks.update` (with `key`, a pending task) or `waves.update` (without): the fields given replace the task's spec or
   * the wave's title and request; `goal` (without `key`): the new goal of an orchestrated wave, whole. `after` without `key`:
   * the ids of the waves it waits for from now on (it is queued again). `specifications` without `key`: the specification ids the wave serves from now on.
   * Only in logs from before the message pools: `message` (with `key`), a `tasks.message` to the pending task, its sender
   * line in, queued until it starts; `delivered` (with `key`), its first that many queued messages were handed over.
   */
  | ({ at: string; kind: "update"; key?: string; title?: string; request?: string; goal?: string; specifications?: string[]; after?: string[]; files?: string[]; reads?: Reads; model?: Tier; review?: boolean; message?: string; delivered?: number } & Partial<StructuredBody>)
  /** The supervisor's word to the wave's orchestrator, answering its question or unasked: only in logs from before the message pools. No turn or notice is given it. */
  | { at: string; kind: "message"; text: string }
  /** The orchestrator's question of the pool message `question` was answered or returned; null: its open question without an id (`wave-questions.ts`). */
  | { at: string; kind: "answered"; question: string | null }
  /**
   * A turn of the orchestrator on the wave was given `count` `message` events (now 0, which other releases still sum up),
   * `contracts` contract events
   * and the handoffs of the coders who finished `handoffs` (their task keys), `syncs` messages of the central branch's syncs and the reports `stuckTests`
   * (`stuckTestKey`) of tests a coder repeats (absent: none). `messages`: the ids of the pool messages it was given;
   * `answers`: how many `answered` events without an id the log held as it began. `standstill`: the `since` of the
   * wave's standstill it was told of.
   */
  | { at: string; kind: "told"; count: number; contracts?: number; handoffs?: string[]; syncs?: number; stuckTests?: string[]; messages?: string[]; answers?: number; standstill?: string }
  /** A turn of the orchestrator launched on `agent`, working on `turn` (absent: launched before turns were recorded); a rate-limit rerun is the same launch. */
  | { at: string; kind: "orchestrator_launch"; agent: AgentLaunch; turn?: OrchestratorTurn }
  /** The runner launches the pending task `key` with its spec as folded now; its `task` event follows (or a `stage` event). */
  | { at: string; kind: "launch"; key: string }
  | ({ kind: "conflict" } & WaveConflict)
  /**
   * The wave's reviewer told the supervisor `text` (`notify_supervisor`), while reviewing the task `taskId` (null: none);
   * with `to`: the coder of `taskId` handed `text` over to the done or cancelled task `to` (only in logs from before the message pools); `by` the
   * orchestrator: its own question, or the question of `taskId`'s coder it left open when not null (`questionsLeftOpen`); `ask` its structured
   * fields (`text` then holds them rendered), set only by the orchestrator; `by` retry: the factory retried the wave
   * blocked by gates on a green target tip; `by` stranded: the factory cancelled the task `taskId`, stacked on a cancelled one;
   * `by` release: keys of `factory.yaml` that a process of an older release ignores (`noteIgnoredKeys`).
   * `by` upstream: an upstream of the wave was cancelled or deleted, the wave waits (`noteLostUpstreams`).
   * `message` and `default`: the pool message and the default of the orchestrator's own question (`wave-questions.ts`).
   */
  | { at: string; kind: "note"; text: string; taskId: string | null; to?: string; by?: "orchestrator" | "plan" | "plan_failed" | "release" | "retry" | "stranded" | "upstream"; card?: FactoryCard; ask?: DecisionAsk; message?: string; default?: string | null }
  /** The orchestrator's ruling turn on the block of task `key` (null: on the wave's rejection) ended. */
  | { at: string; kind: "ruling"; key: string | null }
  /** A step of its runner ran into a limit (`timedOut`). */
  | ({ at: string; kind: "timeout" } & Timeout)
  /** The wave's runs and task facts, recorded once it reached a final stage (`recordWaveKept`). */
  | ({ at: string; kind: "kept" } & Kept);

const GATE_PROOF_WAIT_START = "its tasks start once the gate proof ";
const GATE_PROOF_WAIT_END = " passed";

/** The `detail` of a `building` stage event whose tasks wait for the gate proof `proof` of `target`. */
export const gateProofWaitDetail = (proof: string, target: string): string => `${GATE_PROOF_WAIT_START}${proof} of ${target}${GATE_PROOF_WAIT_END}`;

export const isGateProofWaitDetail = (detail: string): boolean => detail.startsWith(GATE_PROOF_WAIT_START) && detail.endsWith(GATE_PROOF_WAIT_END);

/** The orchestrator's ruling turns at most on one task's blocks, and on one wave's rejections and failed suites together; then the supervisor rules. */
const ORCHESTRATOR_RULINGS = 2;

/** Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`. */
export function awaitsRuling(events: readonly WaveEvent[], key: string | null, since: string): boolean {
  const rulings = events.filter((event) => event.kind === "ruling" && event.key === key);
  return rulings.length < ORCHESTRATOR_RULINGS && !rulings.some((ruling) => ruling.at >= since);
}

/**
 * Whether the wave's orchestrator is still to be told of `standstill`; false for a wave without an orchestrator. A ruling
 * on one of its tasks since then told it already.
 */
export function awaitsStandstillTurn(events: readonly WaveEvent[], isOrchestrated: boolean, standstill: Pick<Standstill, "since" | "tasks">): boolean {
  const { since, tasks } = standstill;
  const isTold = events.some((event) => {
    if (event.kind === "told") return event.standstill === since;
    return event.kind === "ruling" && event.key !== null && tasks.includes(event.key) && event.at >= since;
  });
  return isOrchestrated && !isTold;
}

// DECISION GATE: Whether the orchestrator rules on the wave: factory, from the stage, an orchestrator, and the wave's events
/**
 * Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites
 * failing (blocked `gates` right after a failed `gate` event). A failed gate proof blocks `building` with no `gate`
 * event before its stage event and stays the supervisor's, as does `infra`.
 */
export function awaitsWaveRuling(stage: WaveStage, isOrchestrated: boolean, events: readonly WaveEvent[]): boolean {
  const stageIndex = events.findLastIndex((event) => event.kind === "stage");
  const stageEvent = events[stageIndex];
  if (!isOrchestrated || stageEvent?.kind !== "stage" || !awaitsRuling(events, null, stageEvent.at)) return false;
  if (stage === "blocked" && stageEvent.reason === "rejected") return true;
  const before = events[stageIndex - 1];
  const isFailedSuite = before?.kind === "gate" && !before.steps.every(gateStepPassed);
  return stage === "blocked" && stageEvent.reason === "gates" && isFailedSuite;
}

/** A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: <gates or review>`) or stopped at the output limit (`output limit`), its runner gone. */
export function isRoundsBlock(task: { state: State | null; reason: string | null; running: boolean; interrupted: boolean }): boolean {
  return task.state === "blocked" && (task.reason?.startsWith("max_rounds") === true || task.reason === OUTPUT_LIMIT_REASON) && !task.running && !task.interrupted;
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
/** An event to append; `at` defaults to now. */
export type NewWaveEvent = DistributiveOmit<WaveEvent, "at"> & { at?: string };

/** A wave as its kept fold tells it, its events not read. */
export interface FoldedWave {
  declaration: WaveDeclaration;
  fold: WaveFold;
}

/**
 * What is kept of an ended wave for the readers of a plan's waves, so that none of them parses its whole fold.
 * `hasGoal`: whether its fold has a `goal`. A change of it or of `openOrEndedWaveOf` raises `ENDED_WAVE_VERSION` in `wave-store.ts`.
 */
export interface EndedWave {
  declaration: Pick<WaveDeclaration, "id" | "createdAt">;
  fold: Pick<WaveFold, "id" | "repo" | "tag" | "plan" | "title" | "createdAt" | "branch" | "after" | "specifications" | "contracts" | "dependencies" | "started" | "isBuilt"> & {
    stage: FinalStage;
    hasGoal: boolean;
    spent: Pick<WaveFold["spent"], "since">;
    merge: Pick<WaveMerge, "to" | "ref"> | null;
    conflicts: Pick<WaveConflict, "key" | "onto" | "from">[];
    tasks: Pick<FoldedTask, "id" | "key" | "started">[];
  };
}

/** A wave as `listWavesByStore` answers it: an open one with its whole fold. */
export type OpenOrEndedWave = FoldedWave | EndedWave;

export const isOpenWave = (wave: OpenOrEndedWave): wave is FoldedWave => !waveFinal(wave.fold.stage);

/** An ended wave reduced to what is kept of it, an open one as it is. */
export function openOrEndedWaveOf(wave: FoldedWave): OpenOrEndedWave {
  const { id, repo, tag, plan, title, createdAt, branch, after, specifications, contracts, dependencies, started, isBuilt, stage, goal, spent, merge, conflicts, tasks } = wave.fold;
  if (!waveFinal(stage)) return wave;
  return {
    declaration: { id, createdAt },
    fold: {
      id, repo, tag, plan, title, createdAt, branch, after, specifications, contracts, dependencies, started, isBuilt, stage,
      hasGoal: goal !== undefined,
      spent: { since: spent.since },
      merge: merge && { to: merge.to, ref: merge.ref },
      conflicts: conflicts.map(({ key, onto, from }) => ({ key, onto, from })),
      tasks: tasks.map(({ id, key, started }) => ({ id, key, started })),
    },
  };
}

export interface WaveFile extends FoldedWave {
  events: WaveEvent[];
}

/**
 * A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never
 * started, and a later `tasks` event dropped it (it could never start, or `tasks.cancel` cancelled it pending); it counts as cancelled.
 */
export type FoldedTask = {
  key: string;
  title: string;
  after: string[];
  /** The tier this task's coder runs on; absent: the last of the wave's `roles.coder`. */
  model?: Tier;
  role?: TaskRole;
  /** Paths it declared it changes; a directory ends in `/`. */
  files?: string[];
  /** What its coder should know beside its files. */
  reads?: Reads;
  /** The wave's reviewer judges it before it merges. */
  review?: boolean;
  started: boolean;
  sessionId: string | null;
  /** The id declared with its spec: the started task's id too. */
  id: string;
  dropped?: boolean;
  /** The runner launches it (a `launch` event), its `task` event has not come yet. */
  launching?: boolean;
  /** `message` updates not `delivered`, oldest first; absent: none. Nothing acts on them any more. */
  messages?: string[];
} & TaskBody;

/** Everything of a `WaveView` that needs no task state, and the last stage event's `detail`. */
export interface WaveFold extends WaveDeclaration {
  /** The waves its record names, `[]` when none. What a wave waits for is `waveUpstreams`' to say (`wave-links.ts`). */
  after: string[];
  /** Declared without `after` and `isQueued`, or its `start` event came. */
  started: boolean;
  stage: WaveStage;
  /**
   * All its tasks were merged into its central branch once, so waves after it build on that branch; a fix that sends it
   * back to building keeps it. Set by a `built` event or the stage `merged` alone.
   */
  isBuilt: boolean;
  /**
   * How long its tasks were done while an upstream held its merge back: `ms` sums the closed holds, `since` is the start
   * of the open one, else null.
   */
  mergeHold: { ms: number; since: string | null };
  /** Only when `stage` is `blocked`. */
  reason: WaveReason | null;
  /** Why the wave is at its stage, when the last `stage` event says (invariant 8); null otherwise. */
  detail: string | null;
  tasks: FoldedTask[];
  reviews: WaveFinalReview[];
  gates: WaveGate[];
  merge: WaveMerge | null;
  points: PointsSummary | null;
  /** The `update` events, oldest first. */
  updates: WaveUpdate[];
  /** The `conflict` events, oldest first. */
  conflicts: WaveConflict[];
  /** The `task_review` events, oldest first. */
  taskReviews: WaveTaskReview[];
  /** The `task_pass` events, oldest first. */
  taskPasses: WaveTaskPass[];
  /** How many fix tasks the factory added from the wave's fit findings (`reviewerFixEvents`). */
  fixes: number;
  /** The minors tasks the plan added (`tasks` events `by: "plan"`), oldest first. */
  minorsTasks: WaveMinorsTask[];
  /** The orchestrator's `orchestration_done` summary, null before a finished turn on the current goal. */
  orchestration: string | null;
  /**
   * Whether the wave's review began since it last built (invariant 2): from then on nothing may reach its central branch until
   * `waves.add` makes it build again or a goal update makes it orchestrate again. A wave blocked or cancelled while it built (a launch failed) has not begun one,
   * so the merges of its tasks still running land.
   */
  reviewBegan: boolean;
  /**
   * The commit the wave's `merge_gates` last passed on after its review (the last passed `review` gate), null when
   * none: its merge runs them again only on another commit (the target moved since).
   */
  gatedCommit: string | null;
  /** The wall time by stage (`Spent`), from its declaration on. */
  spent: Spent<WaveStage>;
  /** The `timeout` events, oldest first. */
  timeouts: ({ at: string } & Timeout)[];
  /** Its last `kept` event; absent before it ended. */
  kept?: Kept;
}

/** The wave's central branch as the shared code of `central-worktree/` takes it. */
export const waveCentral = ({ id, repo, branch, target, plan }: WaveDeclaration): CentralBranch => ({ kind: "wave", id, repo, branch, target, worktree: null, rules: plan === null ? RULES.wave : PLAN_WAVE_RULES, sources: [] });

/** A minors task of the wave: its key, the ids of the plan's points it was given, whether it is the wave's closing one. */
export type WaveMinorsTask = { key: string; points: string[]; closing: boolean; needs?: string };

/** How many tasks the wave was given: the factory's fix, conflict and minors tasks do not count. */
export function givenTaskCount(fold: Pick<WaveFold, "tasks" | "fixes" | "conflicts" | "minorsTasks">): number {
  return fold.tasks.length - fold.fixes - fold.conflicts.length - fold.minorsTasks.length;
}

/** Whether the wave has its closing minors task: from then on its review runs its gates only and it merges. */
export const hasClosingMinorsTask = (fold: Pick<WaveFold, "minorsTasks">): boolean => fold.minorsTasks.some((task) => task.closing);

/** An ended wave's fold with its kept record. */
export type EndedFold = WaveFold & { kept: Kept };

/** The wave's wall time by stage until `now`: the open span counts for its stage, for `blocked` when its runner died, for none once final. */
export function waveSpentUntil(fold: WaveFold, interrupted: boolean, now: string): Spent<WaveStage>["ms"] {
  return waveFinal(fold.stage) ? fold.spent.ms : closeSpan(fold.spent, interrupted ? "blocked" : fold.stage, now).ms;
}

/** A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after` or `isQueued`. */
export function initialFold(declaration: WaveDeclaration): WaveFold {
  // Left out of the fold: it only says how the wave starts.
  const { isQueued = false, ...declared } = declaration;
  const after = declared.after ?? [];
  const queued = isQueued || after.length > 0;
  const stage: WaveStage = queued ? "queued" : firstStage(declaration);
  return { ...declared, after: [...after], started: !queued, stage, isBuilt: false, mergeHold: { ms: 0, since: null }, reason: null, detail: null, tasks: [], reviews: [], gates: [], merge: null, points: null, updates: [], conflicts: [], taskReviews: [], taskPasses: [], fixes: 0, minorsTasks: [], orchestration: null, reviewBegan: false, gatedCommit: null, spent: { since: declaration.createdAt, ms: {} }, timeouts: [] };
}

/** The stage a wave starts in: `orchestrating` when declared with a goal. */
function firstStage(declaration: WaveDeclaration): WaveStage {
  return declaration.goal === undefined ? "building" : "orchestrating";
}

/** The kept record with its reviewer's counts under today's severities; one from before tables were kept has none. */
function withReadSeverities(kept: Omit<Kept, "table"> & Partial<Pick<Kept, "table">>): Kept {
  const { table } = kept;
  // SAFETY: every reader of `Kept` already meets the record of such an early wave without its table.
  if (table === undefined) return kept as Kept;
  const rows = table.rows.map((row) => {
    if (row.reviewer === undefined) return row;
    return { ...row, reviewer: { ...row.reviewer, findings: readSeverityCounts(row.reviewer.findings) } };
  });
  return { ...kept, table: { ...table, rows } };
}

/** A `gate` event as the wave shows it: passed when every step passed, the output tail of the last step run. */
function waveGate(event: Extract<WaveEvent, { kind: "gate" }>): WaveGate {
  const { at, phase, steps } = event;
  const last = steps.at(-1);
  const flaky = steps.flatMap((step) => step.flaky ?? []);
  return {
    at,
    phase,
    passed: steps.every(gateStepPassed),
    wallMs: steps.reduce((sum, step) => sum + step.durationMs, 0),
    log: last === undefined ? null : outputTail(last.outputTail),
    ...(flaky.length === 0 ? {} : { flaky }),
  };
}

/** How the `detail` of a merge hold begins in events of a release before `built`. */
const OLDER_MERGE_HOLD_DETAIL = "its tasks are done; it reviews once ";

/** Ends the wave's open merge hold at `at`, if there is one, and counts it. */
function closeMergeHold(fold: WaveFold, at: string): void {
  const { ms, since } = fold.mergeHold;
  if (since !== null) fold.mergeHold = { ms: ms + Date.parse(at) - Date.parse(since), since: null };
}

/** Applies one event to `fold` in place. */
export function applyWaveEvent(fold: WaveFold, declaration: WaveDeclaration, event: WaveEvent): void {
  switch (event.kind) {
    case "tasks": {
      for (const key of event.dropped ?? []) {
        const task = fold.tasks.find((candidate) => candidate.key === key);
        if (task !== undefined && !task.started) task.dropped = true;
      }
      const added: string[] = [];
      for (const spec of event.tasks) {
        // Validation keeps keys unique; a repeated key in a hand-edited log keeps its first declaration.
        if (fold.tasks.some((task) => task.key === spec.key)) continue;
        const { key, title, after, model, role, files, reads, review, id, ...body } = spec;
        fold.tasks.push({ key, title, ...body, after: [...after], ...(model === undefined ? {} : { model }), ...(role === undefined ? {} : { role }), ...(files === undefined ? {} : { files }), ...(reads?.length ? { reads } : {}), ...(review === undefined ? {} : { review }), started: false, sessionId: null, id });
        added.push(key);
      }
      if (added.length > 0) closeMergeHold(fold, event.at);
      if (event.by === "reviewer") fold.fixes += event.tasks.length;
      if (event.by === "plan") for (const key of added) fold.minorsTasks.push({ key, points: [...(event.points ?? [])], closing: event.closing === true, ...(event.needs === undefined ? {} : { needs: event.needs }) });
      break;
    }
    case "task": {
      const task = fold.tasks.find((candidate) => candidate.key === event.key);
      if (task) {
        task.started = true;
        task.sessionId = event.sessionId;
        delete task.launching;
      }
      break;
    }
    case "launch": {
      const task = fold.tasks.find((candidate) => candidate.key === event.key);
      if (task !== undefined && !task.started) task.launching = true;
      break;
    }
    case "update":
      foldUpdate(fold, event);
      break;
    case "stage":
      fold.spent = closeSpan(fold.spent, fold.stage, event.at);
      fold.stage = event.stage;
      // Not at `reviewing`: a runner of an earlier release gets there without `built` and lands its wave squashed.
      fold.isBuilt ||= event.built === true || event.stage === "merged";
      if (event.stage !== "building") closeMergeHold(fold, event.at);
      else if (event.built === true || event.detail?.startsWith(OLDER_MERGE_HOLD_DETAIL)) fold.mergeHold.since ??= event.at;
      fold.reason = event.stage === "blocked" ? event.reason : null;
      fold.detail = event.detail ?? null;
      if (event.stage === "building" || event.stage === "orchestrating") fold.reviewBegan = false;
      else if (!stageRules(event.stage).keepsReview) fold.reviewBegan = true;
      // A launch the runner did not record ended with it (failed, stopped): the task is plainly pending again.
      for (const task of fold.tasks) delete task.launching;
      break;
    case "start":
      fold.spent = closeSpan(fold.spent, fold.stage, event.at);
      fold.started = true;
      fold.base = event.base;
      fold.stage = firstStage(declaration);
      fold.reason = null;
      fold.detail = null;
      break;
    case "proof":
      fold.base = event.base;
      if (event.proof === undefined) delete fold.proof;
      else fold.proof = event.proof;
      break;
    case "orchestrated":
      if (event.goal === undefined || event.goal === fold.goal) fold.orchestration = event.summary;
      break;
    case "gate": {
      const gate = waveGate(event);
      fold.gates.push(gate);
      if (gate.phase === "review" && gate.passed && event.commit !== undefined) fold.gatedCommit = event.commit;
      break;
    }
    case "review": {
      const { kind: _kind, ...review } = event;
      fold.reviews.push({ ...review, findings: readFindings(review.round, review.findings) });
      break;
    }
    case "merge": {
      const { kind: _kind, ...merge } = event;
      fold.merge = merge;
      break;
    }
    case "points": {
      const { kind: _kind, at: _at, ...points } = event;
      fold.points = points;
      break;
    }
    case "contract":
      // A contract the orchestrator wrote: the wave's tasks work by it from then on.
      if (!(fold.contracts ?? []).includes(event.name)) fold.contracts = [...(fold.contracts ?? []), event.name];
      break;
    case "note":
    case "ruling":
    case "message":
    case "answered":
    case "changelog":
    case "told":
    case "orchestrator_launch":
      break;
    case "conflict": {
      const { kind: _kind, ...conflict } = event;
      fold.conflicts.push({ ...conflict, files: [...conflict.files] });
      break;
    }
    case "timeout": {
      const { kind: _kind, ...timeout } = event;
      fold.timeouts.push(timeout);
      break;
    }
    case "task_review": {
      const { kind: _kind, ...review } = event;
      fold.taskReviews.push({ ...review, findings: readFindings(review.round, review.findings) });
      break;
    }
    case "finding_ruling": {
      const { at, key, round, rulings } = event;
      const reviews: JudgedReview[] = key === null ? fold.reviews : fold.taskReviews.filter((review) => review.key === key);
      const ruledReview = reviews.findLast((review) => review.round === round);
      if (ruledReview !== undefined) ruledReview.ruled = { at, rulings };
      break;
    }
    case "task_pass": {
      const { kind: _kind, ...pass } = event;
      fold.taskPasses.push(pass);
      break;
    }
    case "kept": {
      const { kind: _kind, at: _at, ...kept } = event;
      fold.kept = withReadSeverities(kept);
      break;
    }
    default:
      throw new Error(`kind ${JSON.stringify((event as { kind: unknown }).kind)} is no wave event`);
  }
}

/**
 * The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do
 * now, else its tasks' titles.
 */
export function waveLanding({ declaration, fold, events }: WaveFile): Landing {
  const written = events.findLast((event) => event.kind === "changelog");
  const closing = events.findLast((event) => event.kind === "orchestrated");
  const canDo = closing?.kind === "orchestrated" ? (closing.owner_notes ?? []).filter((note) => note.section === "can_do").map((note) => note.text) : [];
  const bullets = canDo.length > 0 ? canDo : fold.tasks.map((task) => task.title);
  const text = written?.kind === "changelog" && written.text !== "" ? written.text : entryText(bullets.map((bullet) => `- ${bullet}`).join("\n"));
  // A goal's title is its specification's, which no commit carries.
  const title = (fold.goal !== undefined && landingCommitOf(events)?.title) || fold.title;
  return { title, text, origin: declaration.plan === null ? "Factory wave" : `Brainstorm plan ${declaration.plan.split("/").at(-1)}` };
}

/** The last commit message the wave's orchestrator gave, also when a later question for one failed; null without any. */
export function landingCommitOf(events: readonly WaveEvent[]): LandingCommit | null {
  return events.flatMap((event) => (event.kind === "changelog" && event.commit !== undefined ? [event.commit] : [])).at(-1) ?? null;
}

/** The goal the orchestrator's last finished turn was given, null before any. */
export function orchestratedGoal(file: Pick<WaveFile, "declaration" | "events">): string | null {
  const lastOrchestrated = file.events.findLast((event) => event.kind === "orchestrated");
  if (lastOrchestrated === undefined) return null;
  return lastOrchestrated.goal;
}

/** Whether the orchestrator's last closing says the wave needs no further task as far as it knows; false before any. */
export function isPlanComplete(events: readonly WaveEvent[]): boolean {
  const closing = events.findLast((event) => event.kind === "orchestrated");
  return closing?.kind === "orchestrated" && closing.plan_complete === true;
}

/** What an orchestrator turn works on, recorded at its launch: orchestrating, a ruling, a relay, the wave's changelog entry; in logs of earlier releases also a coder's question (`task`: its key). */
export type OrchestratorTurn = "orchestrating" | "ruling" | "relaying" | "changelog" | { task: string; question: string };

/** The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a turn. */
export function orchestratorTurnAt(events: readonly WaveEvent[], at: string): OrchestratorTurn | null {
  const time = Date.parse(at);
  const launch = events.findLast((event) => event.kind === "orchestrator_launch" && Date.parse(event.at) <= time);
  return launch?.kind === "orchestrator_launch" ? (launch.turn ?? null) : null;
}

/**
 * The index of the last note that left the question `task` waits on since its state entry to the supervisor; -1 while
 * none did (an older note is about an earlier question).
 */
export function passedOnNoteIndex(task: { id: string; at: string | null }, events: readonly WaveEvent[]): number {
  const askedAt = task.at ?? "";
  return events.findLastIndex((event) => event.kind === "note" && event.by === "orchestrator" && event.taskId === task.id && event.at >= askedAt);
}

/** The contract changes no turn of the wave's orchestrator was told yet; never its own writes. */
export function untoldContractChanges(events: readonly WaveEvent[], waveId: string): Extract<WaveEvent, { kind: "contract" }>[] {
  const told = events.reduce((sum, event) => sum + (event.kind === "told" ? (event.contracts ?? 0) : 0), 0);
  const changes = events.filter(
    (event): event is Extract<WaveEvent, { kind: "contract" }> => event.kind === "contract" && event.orchestrator !== waveId,
  );
  return changes.slice(told);
}

/** The `syncs` with a message (the wave's, oldest first) no turn of its orchestrator was told yet; a silent sync (null) is never told. */
export function untoldSyncMessages(events: readonly WaveEvent[], syncs: readonly { at: string; message: string | null; hasConflict?: boolean }[]): { at: string; message: string; hasConflict: boolean }[] {
  const told = events.reduce((sum, event) => sum + (event.kind === "told" ? (event.syncs ?? 0) : 0), 0);
  return syncs.flatMap(({ at, message, hasConflict = true }) => (message === null ? [] : [{ at, message, hasConflict }])).slice(told);
}

/**
 * A wave task's handoff (contract coder-hand-over): null when its coder handed over nothing and it is not `done`, or it is cancelled or not started.
 * `hasOpenPoints`: it leaves something open, as one without a hand-over does.
 */
export type TaskHandoff = { key: string; title: string; handoff: string | null; hasOpenPoints: boolean; at: string };

/** The handoffs of `tasks` no turn of the wave's orchestrator was told yet; never an absent one. */
export function untoldHandoffs(events: readonly WaveEvent[], tasks: readonly TaskHandoff[]): (TaskHandoff & { handoff: string })[] {
  const told = new Set(events.flatMap((event) => (event.kind === "told" ? (event.handoffs ?? []) : [])));
  return tasks.filter((task): task is TaskHandoff & { handoff: string } => task.handoff !== null && !told.has(task.key));
}

/** The reports of `stuck` no turn of the wave's orchestrator was told yet. */
export function untoldStuckTests(events: readonly WaveEvent[], stuck: readonly StuckTest[]): StuckTest[] {
  const told = new Set(events.flatMap((event) => (event.kind === "told" ? (event.stuckTests ?? []) : [])));
  return stuck.filter((report) => !told.has(stuckTestKey(report)));
}

/**
 * Drops the wave's conflicts and their tasks: its order changes only while no task started, and a conflict with a wave
 * it no longer comes after must not be merged in.
 */
function dropConflicts(fold: WaveFold): void {
  const keys = new Set(fold.conflicts.map(({ key }) => key));
  const kept = fold.tasks.filter((task) => !keys.has(task.key));
  fold.tasks = kept.map((task) => ({ ...task, after: task.after.filter((key) => !keys.has(key)) }));
  fold.conflicts = [];
}

/** Applies an `update` event: to the task `key`, else to the wave. */
function foldUpdate(fold: WaveFold, event: Extract<WaveEvent, { kind: "update" }>): void {
  const fields: string[] = [];
  if (event.key === undefined) {
    if (event.title !== undefined) fields.push("title");
    if (event.request !== undefined) fields.push("request");
    if (event.goal !== undefined) {
      fields.push("goal");
      fold.goal = event.goal;
      fold.orchestration = null;
    }
    if (event.specifications !== undefined) {
      fields.push("specifications");
      fold.specifications = event.specifications;
    }
    if (event.after !== undefined) {
      fields.push("after");
      fold.spent = closeSpan(fold.spent, fold.stage, event.at);
      closeMergeHold(fold, event.at);
      fold.after = [...event.after];
      fold.started = false;
      fold.stage = "queued";
      fold.reason = null;
      fold.detail = null;
      dropConflicts(fold);
    }
    fold.title = event.title ?? fold.title;
    fold.request = event.request ?? fold.request;
  } else {
    const task = fold.tasks.find((candidate) => candidate.key === event.key);
    if (task === undefined) return;
    // A delivery changes nothing of the task's spec: no update to show.
    if (event.delivered !== undefined) {
      task.messages = (task.messages ?? []).slice(event.delivered);
      return;
    }
    if (event.message !== undefined) {
      task.messages = [...(task.messages ?? []), event.message];
      fields.push("message");
    }
    if (event.title !== undefined) {
      task.title = event.title;
      fields.push("title");
    }
    for (const field of ["request", "change", "contracts", "tests"] as const) {
      if (event[field] === undefined) continue;
      Object.assign(task, { [field]: event[field] });
      fields.push(field);
    }
    if (event.after !== undefined) {
      task.after = [...event.after];
      fields.push("after");
    }
    if (event.files !== undefined) {
      task.files = [...event.files];
      fields.push("files");
    }
    if (event.reads !== undefined) {
      // An empty list takes them away: a task holds no empty `reads`.
      if (event.reads.length > 0) task.reads = [...event.reads];
      else delete task.reads;
      fields.push("reads");
    }
    if (event.model !== undefined) {
      task.model = event.model;
      fields.push("model");
    }
    if (event.review !== undefined) {
      task.review = event.review;
      fields.push("review");
    }
  }
  fold.updates.push({ at: event.at, key: event.key ?? null, fields });
}
