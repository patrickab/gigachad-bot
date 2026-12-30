/**
 * Factory task state, without Pi, git or I/O.
 *
 * - Provides the entry shapes the extension writes (`factory-task`, `-round`, `-gate`, `-review`, `-merge-intent`,
 *   `-merge`, `-state`, `-commit-message`, `-question`, `-message`, `-hand-over`)
 * - Provides the reducer that rebuilds a task from those entries (`rebuild`), the same one that tracks it live (`applyEntry`)
 * - Provides whether a task rests blocked on a lost engine (`isEngineBlock`) and the cause of any blocked one (`blockCause`)
 * - Provides the round budget, the `/factory start` payload check and the feedback texts the coder reads
 * - Feedback texts are as short as what the coder must act on (thread coders pay per token): the recorded entries
 *   keep the full detail, and a shortened text names where to find it
 */
import { isRejecting, type CoderDone, type EarlierFinding, type Finding, type FindingRuling, type Reads } from "agent-definitions/contracts";
import { isCommitTitle, storedCommitMessage, type CommitMessage } from "./commitmsg.ts";
import type { HandOverId } from "../agents/hand-over.ts";
import type { DecisionAsk, GateData, MergeData, MinorFinding, NoteData, QuestionData, ReviewData, ReviewStatus, RoundData, RoundTrigger, State, StateData, TaskData, TestSelection, Timeout, WorkCause } from "../answers.ts";
import type { CommandResult } from "../base/run.ts";
import { contentText, shellWord } from "../base/util.ts";
import { answeredFinding, readFindings, rejectingText, type RecordedFinding } from "./findings.ts";

/** `factoryTurn`: resting, but the next step is the factory's (a watcher does not count it as rest). */
const STATES: Record<State, { rests: boolean; factoryTurn?: true; final?: true }> = {
  running: { rests: false },
  waiting_answer: { rests: true },
  blocked: { rests: true },
  merging: { rests: false },
  done: { rests: true, final: true },
  cancelled: { rests: true, final: true },
  reviewing: { rests: true, factoryTurn: true },
};
export const isResting = (state: State): boolean => STATES[state].rests;
export const isFactoryTurn = (state: State): boolean => STATES[state].factoryTurn === true;
export const isFinal = (state: State): boolean => STATES[state].final === true;
export type Trigger = RoundTrigger;

/** Starts the reason of a task blocked because it lost the engine. */
export const ENGINE_REASON_PREFIX = "engine: ";

export function isEngineBlock(task: { state: State | null; reason: string | null; running: boolean }): boolean {
  return task.state === "blocked" && !task.running && task.reason?.startsWith(ENGINE_REASON_PREFIX) === true;
}

/** How the stored reasons of blocked tasks begin; some have text after it. */
const BLOCK_CAUSES: readonly [prefix: string, cause: WorkCause][] = [
  ["conflict:", "conflict"],
  ["dirty", "dirty_checkout"],
  ["infra:", "infrastructure"],
  [ENGINE_REASON_PREFIX, "infrastructure"],
  ["pipeline_error:", "infrastructure"],
  ["agent_error", "infrastructure"],
  ["rebase_failed:", "infrastructure"],
  ["review_", "review_failed"],
  ["max_rounds:", "rounds_used_up"],
  ["output limit", "output_limit"],
  ["stopped", "stopped"],
  ["merge_failed", "merge_failed"],
  ["main_checkout_changed:", "main_checkout_changed"],
  ["interrupted", "runner_ended"],
];

/** The cause of a blocked task's stored `reason`; `other` for one no release here writes, or none. */
export function blockCause(reason: string | null): WorkCause {
  return BLOCK_CAUSES.find(([prefix]) => reason?.startsWith(prefix))?.[1] ?? "other";
}

export interface StartPayload extends Pick<TaskData, "request" | "title" | "settings" | "agents" | "role"> {
  /** Only in the payload, never recorded: a wave task's contracts part, before the map in the coder's first message. */
  prefix?: string;
  /** Only in the payload: the wave task's files, whose directories the coder's first message maps. */
  files?: string[];
  /** Only in the payload: what the coder's first message holds beside its files. */
  reads?: Reads;
  /** A conflict task's: the commit its merge brings into the target branch, as a further parent of its commit. */
  mergesIn?: string;
  /** Only in the payload: the memory-store plan the coder's map uses are recorded in; none for a standalone task. */
  plan?: string;
}

export interface Task extends StartPayload, TaskData {
  /** HEAD at start: the commit the task's branch started on. */
  baseSha: string;
}

/** The findings of a review's `round` that never start a fix round, as published. */
export function minorFindings(round: number, recorded: readonly RecordedFinding[]): MinorFinding[] {
  const kept = readFindings(round, recorded).filter((finding) => !isRejecting(finding.severity));
  return kept.map((finding) => {
    const { severity: _severity, unchanged: _unchanged, ...minor } = answeredFinding(finding);
    return { round, ...minor };
  });
}

/** A review as a task's session holds it: its findings in the form of the release that wrote it. */
export type RecordedReview = Omit<ReviewData, "findings"> & { findings: readonly RecordedFinding[] };

/**
 * Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume
 * whether the merge landed: `commit` is the commit the main branch moves to, `before` where it was.
 */
export interface MergeIntentData {
  commit: string;
  before: string;
  /** Only of a `CleanLanding`: the commit of each of its goals below `commit`, in their order. */
  goalCommits?: readonly string[];
}

/**
 * Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored.
 * A task's gate time moves from the state it ran in to `gates`.
 */
export type Spent<K extends string> = { since: string; ms: Partial<Record<K, number>> };

/** Closes the open span at `at` and counts it for `key`. */
export function closeSpan<K extends string>(spent: Spent<K>, key: K, at: string): Spent<K> {
  return { since: at, ms: { ...spent.ms, [key]: (spent.ms[key] ?? 0) + Date.parse(at) - Date.parse(spent.since) } };
}

/** A task's wall time by state until `now`: the open span counts for its state, for `blocked` when its runner died, for none once final. */
export function spentUntil(snapshot: Snapshot, interrupted: boolean, now: string): Spent<State | "gates">["ms"] {
  return isFinal(snapshot.state) ? snapshot.spent.ms : closeSpan(snapshot.spent, interrupted ? "blocked" : snapshot.state, now).ms;
}

/** The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise it with every change of Snapshot or of the summary. */
export const SNAPSHOT_VERSION = 21;

/** What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes. */
export interface Snapshot {
  task: Task;
  state: State;
  round: number;
  /**
   * First round of the current run charged against `maxRounds`. `start`, `message` and `retry` each open a run with a
   * fresh budget, so does a `conflict` round opened on a task at rest (in place of the `message` or `retry` round). A
   * conflict round is never charged: the conflict came from work merged first, not from the task's code. Nor is a
   * `map` round: a missing header says nothing about the code.
   */
  runFirstRound: number;
  /** The conflict rounds in a row up to the current round; at `CONFLICT_TASKS` the next conflict blocks the task. */
  conflictRounds: number;
  reason: string;
  /** The timestamp of the last `factory-state` entry, null before one. */
  at: string | null;
  /** Written by a merge that has not recorded its `factory-merge` entry yet. */
  mergeIntent: MergeIntentData | null;
  /** Why the current round failed: its failed gate (`<argv> (exit N)` and output tail) or failed merge; a new round clears it. */
  failure: string | null;
  /** The last review, null before one. */
  review: (Pick<ReviewData, "round" | "status" | "approved"> & { findings: Finding[] }) | null;
  /** The ids of the rejecting findings of the last review that gave a verdict, absent before one. */
  rejectedFindingIds?: string[];
  /** The medium findings of every review, oldest first. */
  minors: MinorFinding[];
  /** The `flaky` names of the gate records, in order, each once. */
  flaky: string[];
  /** The selection of the latest gate step that printed one (`GateStep.selection`). */
  testSelection?: TestSelection;
  /** The commit the last successful merge landed for the task (`MergeData.commit`). */
  mergedCommit: string | null;
  /** The last successful merge's `MergeData.files` and `MergeData.config`. */
  mergedFiles?: number;
  mergedConfig?: boolean;
  /** What the last landing's push did (`factory-push`). */
  push?: string;
  /** The message of the next merge's commit, from the coder's last hand-over with `changes`; null when the task title is used. A successful merge clears it. */
  commitMessage: CommitMessage | null;
  /** The coder's open question while the task is `waiting_answer`, else absent. */
  question?: string;
  /** The structured fields of that question, absent for a free-text one; cleared with `question`. */
  ask?: DecisionAsk;
  /** Pool id of the open question while `waiting_answer`; cleared with `question`. */
  questionMessage?: string;
  /** Pool ids of every `factory-message` entry. */
  handledMessages: string[];
  /** The wall time spent so far (`Spent`). */
  spent: Spent<State | "gates">;
  /** The coder's notes, oldest first: only in records from before the message pools. */
  notes?: NoteData[];
  /** The limits its steps ran into (`factory-timeout`), oldest first; absent before the first. */
  timeouts?: Timeout[];
  /** Set once a round of the task had trigger `map`: its missing headers are asked for once. */
  mapReturned?: true;
}

export const FEEDBACK_TYPE = "factory-feedback";
/** The `custom_message` with which earlier releases asked the coder for the commit message. */
export const COMMIT_ASK_TYPE = "factory-commit-ask";
/** The prompt of `/factory retry`. */
export const RETRY_PROMPT = "Continue the task. If a problem was reported above, fix it. Then stop.";
const MERGE_FAILED_PROMPT_START = "The merge of the task failed: ";
export const OUTPUT_TAIL_CHARS = 4000;

/** The data of each `custom` entry the extension writes, by its `customType`. */
export interface EntryData {
  "factory-task": Task;
  "factory-round": RoundData;
  "factory-gate": GateData;
  "factory-review": RecordedReview;
  "factory-merge-intent": MergeIntentData;
  "factory-merge": MergeData;
  "factory-state": StateData;
  /** The coder's answer to `COMMIT_ASK_TYPE`, in logs of earlier releases. */
  "factory-commit-message": CommitMessage;
  /** A hand-over of the coder, once per accepted id. */
  "factory-hand-over": { id: HandOverId; round: number; value: CoderDone };
  "factory-question": QuestionData;
  "factory-timeout": Timeout;
  "factory-note": NoteData;
  /** A message sent to a thread coder; a Pi coder's is a user `message` entry of its session. */
  "factory-message": { text: string; /** Id of the pool message it was. */ message?: string };
  /** A lone task's landing: what the push of its target did (`land-hook.ts` `PushOutcome.line`). */
  "factory-push": { line: string };
}

export type EntryType = keyof EntryData;

export interface CustomEntry<K extends EntryType> {
  type: "custom";
  customType: K;
  data: EntryData[K];
}

export type EntryDraft = { [K in EntryType]: CustomEntry<K> }[EntryType];

export interface FeedbackDraft {
  type: "custom_message";
  customType: typeof FEEDBACK_TYPE;
  content: string;
  display: true;
  details: { round: number; trigger: Trigger };
}

export type Draft = EntryDraft | FeedbackDraft;

const RUN_TRIGGERS: readonly RoundTrigger[] = ["start", "message", "retry"];

type Reducer<K extends EntryType> = (snapshot: Snapshot | undefined, data: EntryData[K], at: string) => Snapshot | undefined;

/** A failed gate as `<argv> (exit N)` and its output tail; null for a passed one. */
function failedGateText(gate: GateData): string | null {
  if (gate.exitCode === 0 && !gate.killed) return null;
  const tail = gate.outputTail.trimEnd();
  return `${gate.argv.join(" ")} (${gate.killed ? "killed" : `exit ${String(gate.exitCode)}`})${tail === "" ? "" : `\n${tail}`}`;
}

/** Whether the task's own title is its next commit's. A follow-up run on a merged task is a commit of its own: the title named the first one. */
const isTaskTitleOfCommit = ({ task, mergedCommit }: Snapshot): boolean => mergedCommit === null && isCommitTitle(task.title);

/** The title of the task's next commit as far as it is known; null: its coder has to give one. */
export function commitTitle(snapshot: Snapshot): string | null {
  const title = isTaskTitleOfCommit(snapshot) ? snapshot.task.title : snapshot.commitMessage?.title;
  return title !== undefined && isCommitTitle(title) ? title : null;
}

const REDUCERS: { [K in EntryType]: Reducer<K> } = {
  "factory-task": (_snapshot, task, at) => ({ task, state: "running", round: 0, runFirstRound: 1, conflictRounds: 0, reason: "", at: null, mergeIntent: null, failure: null, review: null, minors: [], flaky: [], mergedCommit: null, commitMessage: null, handledMessages: [], spent: { since: at, ms: {} } }),
  "factory-round": (snapshot, { round, trigger }) => {
    if (!snapshot) return undefined;
    const isConflict = trigger === "conflict";
    const isMap = trigger === "map";
    const isCharged = !isConflict && !isMap;
    const opensRun = RUN_TRIGGERS.includes(trigger) || (isConflict && snapshot.state !== "running" && snapshot.state !== "merging");
    const runFirstRound = opensRun ? round : snapshot.runFirstRound;
    const mapReturned = isMap ? { mapReturned: true as const } : {};
    return { ...snapshot, round, runFirstRound: isCharged ? runFirstRound : runFirstRound + 1, conflictRounds: isConflict ? snapshot.conflictRounds + 1 : 0, failure: null, ...mapReturned };
  },
  "factory-gate": (snapshot, gate) => {
    if (!snapshot) return undefined;
    const { since, ms } = snapshot.spent;
    const spent = { since, ms: { ...ms, [snapshot.state]: (ms[snapshot.state] ?? 0) - gate.durationMs, gates: (ms.gates ?? 0) + gate.durationMs } };
    const testSelection = gate.selection ?? snapshot.testSelection;
    return { ...snapshot, failure: failedGateText(gate) ?? snapshot.failure, flaky: [...new Set([...snapshot.flaky, ...(gate.flaky ?? [])])], spent, ...(testSelection ? { testSelection } : {}) };
  },
  "factory-review": (snapshot, { round, status, approved, findings }) => {
    if (!snapshot) return undefined;
    const read = readFindings(round, findings);
    const rejected = read.filter(({ severity }) => isRejecting(severity)).map(({ id }) => id);
    // A failed review judged nothing: the coder can still answer what the one before it found.
    const judged = status === "ok" ? { rejectedFindingIds: rejected } : {};
    return { ...snapshot, ...judged, review: { round, status, approved, findings: read }, minors: [...snapshot.minors, ...minorFindings(round, findings)] };
  },
  "factory-merge-intent": (snapshot, mergeIntent) => snapshot && { ...snapshot, mergeIntent },
  "factory-merge": (snapshot, { ok, error, commit, files, config }) =>
    snapshot && {
      ...snapshot,
      mergeIntent: null,
      failure: ok ? null : (snapshot.failure ?? error),
      mergedCommit: ok && commit ? commit : snapshot.mergedCommit,
      // A message is the merge's own: a follow-up run on the done task gives a new one.
      commitMessage: ok ? null : snapshot.commitMessage,
      ...(ok ? { mergedFiles: files, mergedConfig: config } : {}),
    },
  "factory-state": (snapshot, { state, round, reason }, at) => {
    if (!snapshot) return undefined;
    const openQuestion = state === "waiting_answer" ? {} : { question: undefined, ask: undefined, questionMessage: undefined };
    return { ...snapshot, state, round, reason, at, mergeIntent: null, ...openQuestion, spent: closeSpan(snapshot.spent, snapshot.state, at) };
  },
  "factory-commit-message": (snapshot, commitMessage) => snapshot && { ...snapshot, commitMessage },
  "factory-question": (snapshot, { text, ask, message }) => snapshot && { ...snapshot, question: text, ask, questionMessage: message },
  // Its other fields are for readers of the entries.
  "factory-hand-over": (snapshot, { value: { changes, title: givenTitle, changelog } }) => {
    if (!snapshot || changes === undefined) return snapshot;
    const { task, commitMessage } = snapshot;
    const title = isTaskTitleOfCommit(snapshot) ? task.title : (givenTitle ?? commitMessage?.title);
    // Without a title nothing changed so far: the task's own must not pass for one the coder gave (`commitTitle`).
    return { ...snapshot, commitMessage: title === undefined ? null : storedCommitMessage(title, changes, changelog) };
  },
  "factory-note": (snapshot, note) => snapshot && { ...snapshot, notes: [...(snapshot.notes ?? []), note] },
  // Its text is for `followUpMessages`, which reads the entries.
  "factory-message": (snapshot, { message }) =>
    snapshot && message !== undefined ? { ...snapshot, handledMessages: [...snapshot.handledMessages, message] } : snapshot,
  "factory-push": (snapshot, { line }) => snapshot && { ...snapshot, push: line },
  "factory-timeout": (snapshot, timeout) => snapshot && { ...snapshot, timeouts: [...(snapshot.timeouts ?? []), timeout] },
};

export function isEntryType(value: string): value is EntryType {
  return Object.hasOwn(REDUCERS, value);
}

export function applyEntry<K extends EntryType>(snapshot: Snapshot | undefined, customType: K, data: EntryData[K], at = new Date().toISOString()): Snapshot | undefined {
  const reduce: Reducer<K> = REDUCERS[customType];
  return reduce(snapshot, data, at);
}

/** The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries are skipped. */
export function rebuild(entries: Iterable<{ type?: unknown }>): Snapshot | undefined {
  let snapshot: Snapshot | undefined;
  for (const entry of entries) {
    if (entry.type !== "custom") continue;
    const { customType, data, timestamp } = entry as { customType?: unknown; data?: unknown; timestamp?: string };
    if (typeof customType === "string" && isEntryType(customType)) snapshot = applyEntry(snapshot, customType, data as EntryData[EntryType], timestamp ?? "");
  }
  return snapshot;
}

/** The prompt of `/factory retry` after a failed merge: no message the coder saw holds the merge's error. */
export function mergeFailedPrompt(error: string): string {
  return `${MERGE_FAILED_PROMPT_START}${error}\nFix the cause, then stop.`;
}

/** The text of a message's content (`contentText`). */
export function messageText(message: { content?: unknown }): string {
  return contentText(message.content);
}

/** A user message the plugin sent itself: a `/factory` command or the prompt of `/factory retry`. */
export function isFactoryPrompt(text: string): boolean {
  return text.trimStart().startsWith("/factory") || text === RETRY_PROMPT || text.startsWith(MERGE_FAILED_PROMPT_START);
}

/**
 * The user's messages to the task of a session branch after its request, in order: the user `message` entries after
 * the `factory-task` entry but the first (the request `/factory start` sends), `/factory` commands and the prompts of
 * `/factory retry`. Feedback is a `custom_message` entry and never one of them. A thread task's log holds no user
 * `message` entries: its messages are the `factory-message` entries.
 */
export function followUpMessages(entries: Iterable<{ type: string }>): string[] {
  let messages: string[] | undefined;
  let requestSeen = false;
  for (const entry of entries) {
    const { customType, data, message } = entry as { customType?: unknown; data?: unknown; message?: { role?: unknown; content?: unknown } };
    if (entry.type === "custom" && customType === "factory-task") {
      messages = [];
      requestSeen = false;
    }
    if (entry.type === "custom" && customType === "factory-message") messages?.push((data as EntryData["factory-message"]).text);
    if (!messages || entry.type !== "message" || message?.role !== "user") continue;
    const text = messageText(message);
    if (!requestSeen) {
      requestSeen = true;
      continue;
    }
    if (isFactoryPrompt(text)) continue;
    messages.push(text);
  }
  return messages ?? [];
}

export function roundsUsed(snapshot: Snapshot): number {
  return snapshot.round - snapshot.runFirstRound + 1;
}

export function customDraft<K extends EntryType>(customType: K, data: EntryData[K]): CustomEntry<K> {
  return { type: "custom", customType, data };
}

export function stateDraft(state: State, round: number, reason: string): CustomEntry<"factory-state"> {
  return customDraft("factory-state", { state, round, reason });
}

export function feedbackDraft(round: number, trigger: Trigger, content: string): FeedbackDraft {
  return { type: "custom_message", customType: FEEDBACK_TYPE, content, display: true, details: { round, trigger } };
}

/** How many conflict rounds in a row a task gets, and conflict tasks (`conflict-<n>`) a wave; the next conflict blocks it. */
export const CONFLICT_TASKS = 2;

/** Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix. */
export const INFRA_EXIT = 75;
/** The exit a gate fact holds for a step a signal ended. */
export const KILLED_EXIT = -1;

export function passed(result: CommandResult): boolean {
  return result.exitCode === 0 && !result.killed;
}

/** `approved` is never the reviewer's own claim: it follows from the severities. */
export function approvedFrom(status: ReviewStatus, findings: readonly Finding[]): boolean {
  return status === "ok" && !findings.some((finding) => isRejecting(finding.severity));
}

/** The verdict a review log records for a run: one that did not end `ok` judged nothing. */
export function reviewVerdictFrom(status: ReviewStatus, findings: readonly Finding[]): "approved" | "rejected" | "failed" {
  if (status !== "ok") return "failed";
  return approvedFrom(status, findings) ? "approved" : "rejected";
}

const FEEDBACK_TAIL_LINES = 20;
const FEEDBACK_TAIL_CHARS = 1500;

export const bulletList = (lines: readonly string[]): string => lines.map((line) => `- ${line}`).join("\n");

/** A failed gate: its command, exit and the last lines of its output; the rerun, which books cores, shows the rest. */
export function commandFeedback(round: number, argv: string[], result: Pick<CommandResult, "exitCode" | "output">): string {
  const command = argv.join(" ");
  const how = result.exitCode === null ? "was killed" : `failed (exit ${result.exitCode})`;
  const tail = result.output.trimEnd().split("\n").slice(-FEEDBACK_TAIL_LINES).join("\n").slice(-FEEDBACK_TAIL_CHARS);
  return `Round ${round}: \`${command}\` ${how}. Fix the cause, then stop. Full output: \`factory slot -- ${argv.map(shellWord).join(" ")}\`.\n\n${tail}`;
}

export function protectedFeedback(round: number, paths: string[]): string {
  return `Round ${round}: the change touches protected paths:\n${bulletList(paths)}\nRestore them, then stop.`;
}

export function missingTestsFeedback(round: number, files: string[]): string {
  return `Round ${round}: named test files missing from the change; write each in exactly that file (a wrong name: ask the supervisor):\n${bulletList(files)}`;
}

export function missingHeadersFeedback(round: number, files: string[]): string {
  return `Round ${round}: add a header comment (1-3 sentences: what the file is for and how it behaves) to each, then stop:\n${bulletList(files)}`;
}

/**
 * The task branch does not rebase cleanly onto `branch`: the conflicting files and how to resolve them. `leftOpen`: a
 * rebase is still in progress in the task worktree, the coder finishes it.
 */
export function conflictFeedback(round: number, branch: string, files: string[], leftOpen: boolean, stack: string | null = null): string {
  const rebase = stack ? `git rebase --onto refs/heads/${branch} ${stack}` : `git rebase refs/heads/${branch}`;
  const start = leftOpen ? "A rebase is in progress: resolve" : `Run \`${rebase}\`, resolve`;
  const steps = `${start}, \`git add\`, \`GIT_EDITOR=true git rebase --continue\` until done, then stop.`;
  return `Round ${round}: the task branch conflicts with ${branch}. ${steps}\n${bulletList(files) || "- (none listed)"}`;
}

export function conflictMarkersFeedback(round: number, files: string[]): string {
  return `Round ${round}: merge conflict markers left; resolve each keeping both sides' intent, remove the markers, then stop:\n${bulletList(files)}`;
}

/** What a coder is to do with the review findings it is given. */
export const ANSWER_FINDINGS_ORDER = "check each finding, then answer it in the findings of your hand-over as fixed, rejected or left_open, with a reason";

/**
 * The next round's feedback: the rejecting findings, each whole; the others never reach the coder as a round. A finding
 * the reviewer kept open (`earlier`) or its wave's orchestrator upheld (`rulings`) says why.
 */
export function reviewFeedback(round: number, findings: readonly Finding[], earlier: readonly EarlierFinding[] = [], rulings: readonly FindingRuling[] = []): string {
  return `Round ${round}: ${ANSWER_FINDINGS_ORDER}; then stop.\n${rejectingText(findings, earlier, rulings)}`;
}

/** Begins the command that starts a task in its session; the payload's JSON follows it. */
export const START_PREFIX = "/factory start ";

/** The payload of `/factory start <json>`, which `launchTask` wrote from resolved settings. Throws on a wrong one. */
export function parseStartPayload(text: string): StartPayload {
  const raw = JSON.parse(text) as Partial<StartPayload> | null;
  if (typeof raw?.request !== "string" || raw.request.trim() === "" || typeof raw.title !== "string" || raw.title.trim() === "" || !raw.settings || !raw.agents) throw new Error("the payload needs a request, a title, settings and agents");
  const { request, title, settings, agents, prefix, files, reads, mergesIn, plan, role } = raw;
  return { request, title, settings, agents, ...(prefix?.trim() ? { prefix } : {}), ...(files?.length ? { files } : {}), ...(reads?.length ? { reads } : {}), ...(mergesIn ? { mergesIn } : {}), ...(plan ? { plan } : {}), ...(role ? { role } : {}) };
}
