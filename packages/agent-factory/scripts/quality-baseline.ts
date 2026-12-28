/**
 * Prints the quality figures of the factory's work in a time window, each with the number of cases it rests on: releases,
 * first reviews that reject, rounds and cost per task, and hand-overs per role and path. Null, printed as unknown, is
 * what the stored data cannot tell.
 * Run: `bun scripts/quality-baseline.ts --from <ISO time> --to <ISO time>`; `from` belongs to the window, `to` does not.
 */
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { EngineError, type Engine, type SessionId, type TurnId, type TurnResult } from "harness-bridge";
import type { AgentSession } from "../src/agents/agent-contexts.ts";
import { sessionFile, sessionRecords, sessionThreads, type AgentRecord } from "../src/agents/agent-runs.ts";
import { cost, fiveNumbers, known, sumAll, sumKnown, unknownRuns } from "../src/agents/metrics.ts";
import { transcriptItems } from "../src/agents/thread-transcript.ts";
import { TASK_ROLES, type AgentType, type HandOverCounts } from "../src/answers.ts";
import { agentEngine, closeEngine } from "../src/base/engine.ts";
import { factoryHome } from "../src/base/home.ts";
import { readRunFacts, type HandOverFact, type RunFacts, type TimeWindow } from "../src/base/run-facts.ts";
import { ifMissing, readJsonl } from "../src/base/util.ts";
import { handOversOf } from "../src/stats/insights-hand-overs.ts";
import { insightWaveOf, type InsightWave } from "../src/stats/insights.ts";
import { roundsOf } from "../src/stats/insights-specs.ts";
import { waveFinal, type JudgedReview, type WaveFile } from "../src/wave/wave-record.ts";
import { listWaves } from "../src/wave/wave-store.ts";

/** How `agents/role-child.ts` opens the turn that sends a refused answer back, and how many such turns it allows. */
const REFUSAL_PROMPT = "Your final answer was refused: ";
const MAX_REFUSAL_TURNS = 2;
/** How earlier releases ended the prompt of a relay, the one turn that may end without a hand-over: their transcripts are still read. */
const RELAY_ENDING = "end the turn with a final structured answer. done says what you did";
const UNKNOWN_COUNTS: HandOverCounts = { expected: null, accepted: null, missing: null, malformed: null, refused: null, failed: null };

/** Null without a case. */
export type Figure = { mean: number; median: number; cases: number } | null;
export type FirstReviews = { rejected: number; cases: number };
/** `earlierProcesses`: launches of releases whose agents were Pi processes, no engine threads: on neither path. */
export type LeftOutLaunches = { earlierProcesses: number; sessionGone: number };
export type RoleHandOvers = {
  text: HandOverCounts | null;
  tool: HandOverCounts | null;
  /** Turns taken from a recorded fact; the others are derived from transcripts and reviews. */
  recorded: number;
  /** Derived turns whose outcome the stored data cannot tell; null when it tells nothing of the role's hand-overs. */
  undecidable: number | null;
};

export type QualityBaseline = {
  window: TimeWindow;
  /** In the order of their first launch; `release` null: not recorded. */
  releases: { release: string | null; launches: number }[];
  firstReviews: { tasks: FirstReviews; waves: FirstReviews };
  /** `earlierProcesses`: those of reviewers that were no engine threads yet. */
  malformedReviews: { total: number; earlierProcesses: number };
  roundsPerTask: Figure;
  /** Dollars: of the task's own agents. */
  costPerTask: Figure;
  /** Dollars: every agent of the waves whose agents' costs are all known, over their done tasks. */
  waveCostPerTask: { mean: number; cases: number } | null;
  /** Tasks of waves that had not ended, and of ended ones without a kept record. */
  leftOutTasks: { waveOpen: number; waveNotKept: number };
  handOvers: Partial<Record<AgentType, RoleHandOvers>>;
  /** When the first and the last counted hand-over turn ended. */
  handOverSpan: { first: string; last: string } | null;
  leftOutLaunches: Partial<Record<AgentType, LeftOutLaunches>>;
};

/** The figures of `window`; `engine` holds the agents' transcripts. */
export async function qualityBaseline(window: TimeWindow, engine: Engine): Promise<QualityBaseline> {
  const [facts, launches, waves] = await Promise.all([readRunFacts("all"), readAgentLaunches(), listWaves({ scope: "all" })]);
  const sessions = await readSessions(launches);
  const reviews = waves.flatMap(({ fold }) => [...fold.taskReviews, ...fold.reviews]);
  return {
    window,
    releases: releasesOf(launches, facts, window),
    ...reviewFigures(waves, reviews, sessions, window),
    ...(await taskFigures(waves, window)),
    ...(await handOverFigures({ engine, window, facts, sessions, reviews })),
  };
}

const isIn = ({ from, to }: TimeWindow, at: string): boolean => Date.parse(at) >= Date.parse(from) && Date.parse(at) < Date.parse(to);

// Launches and sessions

type StoredSession = { session: AgentSession; role: AgentType; launches: AgentRecord[]; threads: SessionId[] };

const sessionKey = ({ dir, id }: AgentSession): string => `${dir}\0${id}`;

async function readAgentLaunches(): Promise<AgentRecord[]> {
  const dir = join(factoryHome(), "agents");
  const logs = (await ifMissing(readdir(dir), [])).filter((name) => name.endsWith(".jsonl"));
  return (await Promise.all(logs.map((name) => readJsonl<AgentRecord>(join(dir, name))))).flat();
}

async function readSessions(launches: readonly AgentRecord[]): Promise<StoredSession[]> {
  const launchesBySession = Map.groupBy(launches, ({ session }) => sessionKey(session));
  return Promise.all(
    sessionRecords(launches).map(async ({ session, role }) => ({ session, role, launches: launchesBySession.get(sessionKey(session))!, threads: await sessionThreads(session) })),
  );
}

function releasesOf(launches: readonly AgentRecord[], facts: RunFacts, window: TimeWindow): QualityBaseline["releases"] {
  const recorded = facts.launches.filter(({ at, release }) => release !== null && isIn(window, at)).toSorted((first, second) => first.at.localeCompare(second.at));
  const releases = [...Map.groupBy(recorded, ({ release }) => release)].map(([release, ofRelease]) => ({ release, launches: ofRelease.length }));
  const unrecorded = launches.filter(({ at }) => isIn(window, at)).length - recorded.length;
  return unrecorded > 0 ? [...releases, { release: null, launches: unrecorded }] : releases;
}

// Reviews and tasks

function reviewFigures(waves: readonly WaveFile[], reviews: readonly JudgedReview[], sessions: readonly StoredSession[], window: TimeWindow): Pick<QualityBaseline, "firstReviews" | "malformedReviews"> {
  const reviewsOfTasks = waves.flatMap(({ fold }) => [...Map.groupBy(fold.taskReviews, ({ taskId }) => taskId).values()]);
  const reviewsOfWaves = waves.map(({ fold }) => fold.reviews);
  const threadSessionIds = new Set(sessions.filter(({ threads }) => threads.length > 0).map(({ session }) => session.id));
  const malformed = reviews.filter(({ status, at }) => status === "malformed" && isIn(window, at));
  const isOfEarlierProcess = ({ sessionId }: JudgedReview) => sessionId === null || !threadSessionIds.has(sessionId);
  return {
    firstReviews: { tasks: firstReviewsOf(reviewsOfTasks, window), waves: firstReviewsOf(reviewsOfWaves, window) },
    malformedReviews: { total: malformed.length, earlierProcesses: malformed.filter(isOfEarlierProcess).length },
  };
}

/** The first review of each task or wave that judged it, which a failed one did not. */
function firstReviewsOf(reviewsOfEach: readonly (readonly JudgedReview[])[], window: TimeWindow): FirstReviews {
  const firsts = reviewsOfEach.flatMap((reviews) => reviews.find(({ verdict }) => verdict !== "failed") ?? []);
  const inWindow = firsts.filter(({ at }) => isIn(window, at));
  return { rejected: inWindow.filter(({ verdict }) => verdict === "rejected").length, cases: inWindow.length };
}

type TaskFigures = Pick<QualityBaseline, "roundsPerTask" | "costPerTask" | "waveCostPerTask" | "leftOutTasks">;

/** Over the done tasks of the waves that ended in the window with a kept record. */
async function taskFigures(waves: readonly WaveFile[], window: TimeWindow): Promise<TaskFigures> {
  const endedFiles = waves.filter(({ fold }) => fold.kept !== undefined && isIn(window, fold.kept.ended));
  const endedWaves = await Promise.all(endedFiles.map((file) => insightWaveOf(file)));
  const doneTasks = endedWaves.flatMap((wave) => doneTasksOf(wave).map(({ id }) => ({ wave, id })));
  // 0 rounds: the task's agent has no row in the wave's table.
  const rounds = doneTasks.map(({ wave, id }) => roundsOf(wave, id)).filter((count) => count > 0);
  return {
    roundsPerTask: figureOf(rounds),
    costPerTask: figureOf(known(doneTasks.map(({ wave, id }) => ownCost(wave, id)))),
    waveCostPerTask: waveCostPerTask(endedWaves),
    leftOutTasks: leftOutTasksOf(waves, window),
  };
}

const doneTasksOf = (wave: InsightWave) => wave.tasks.filter(({ state }) => state === "done");

/** Null when the cost of one of the task's agents is unknown: a sum without it would read as cheaper. */
function ownCost(wave: InsightWave, taskId: string): number | null {
  const runs = wave.runs.filter(({ task }) => task === taskId);
  return unknownRuns(runs).length > 0 ? null : cost(runs);
}

function waveCostPerTask(waves: readonly InsightWave[]): QualityBaseline["waveCostPerTask"] {
  const costs = waves.map((wave) => ({ dollars: sumAll(wave.table.rows.map((row) => row.cost)), tasks: doneTasksOf(wave).length }));
  const knownCosts = costs.filter(({ dollars }) => dollars !== null);
  const cases = knownCosts.reduce((sum, { tasks }) => sum + tasks, 0);
  const total = sumKnown(knownCosts.map(({ dollars }) => dollars));
  return cases === 0 || total === null ? null : { mean: total / cases, cases };
}

function leftOutTasksOf(waves: readonly WaveFile[], window: TimeWindow): QualityBaseline["leftOutTasks"] {
  const startedTasks = (files: readonly WaveFile[]) => files.flatMap(({ fold }) => fold.tasks.filter(({ started }) => started)).length;
  const endOf = ({ fold }: WaveFile): string | null => fold.kept?.ended ?? (waveFinal(fold.stage) ? fold.spent.since : null);
  const isOpenAtEnd = (file: WaveFile) => {
    const end = endOf(file);
    const hasEndedByThen = end !== null && Date.parse(end) < Date.parse(window.to);
    return Date.parse(file.declaration.createdAt) < Date.parse(window.to) && !hasEndedByThen;
  };
  const isEndedUnkept = (file: WaveFile) => file.fold.kept === undefined && waveFinal(file.fold.stage) && isIn(window, file.fold.spent.since);
  return { waveOpen: startedTasks(waves.filter(isOpenAtEnd)), waveNotKept: startedTasks(waves.filter(isEndedUnkept)) };
}

function figureOf(values: readonly number[]): Figure {
  const numbers = fiveNumbers(values);
  if (numbers === null) return null;
  return { mean: values.reduce((sum, value) => sum + value, 0) / values.length, median: numbers.median, cases: numbers.n };
}

// Hand-overs

type HandOverSources = { engine: Engine; window: TimeWindow; facts: RunFacts; sessions: readonly StoredSession[]; reviews: readonly JudgedReview[] };
/** A hand-over as a transcript tells it; null is what it cannot tell. */
type DerivedHandOver = Omit<HandOverFact, "outcome" | "refused"> & { outcome: HandOverFact["outcome"] | null; refused: number | null };
/** A prompted turn with the further turns that sent its refused answer back; `endsBefore`: when the session's next one began. */
type OpenedTurn = { openedAt: string; endedAt: string; endsBefore: string | null; prompt: string; turns: TurnId[] };

async function handOverFigures(sources: HandOverSources): Promise<Pick<QualityBaseline, "handOvers" | "handOverSpan" | "leftOutLaunches">> {
  const { window, facts, sessions } = sources;
  const recorded = facts.handOvers.filter(({ at }) => isIn(window, at));
  const factsBySession = Map.groupBy(facts.handOvers, ({ session }) => session);
  const derived: DerivedHandOver[] = [];
  const untoldRoles = new Set<AgentType>();
  const leftOutLaunches: QualityBaseline["leftOutLaunches"] = {};
  for (const stored of sessions) {
    const launchesInWindow = stored.launches.filter(({ at }) => isIn(window, at)).length;
    const sessionFacts = factsBySession.get(stored.session.id) ?? [];
    // A coder's hand-over is free text nothing checks, so its transcript says nothing about it.
    const isFreeText = TASK_ROLES.some((role) => role === stored.role);
    if (isFreeText) {
      if (launchesInWindow > 0 && sessionFacts.length === 0) untoldRoles.add(stored.role);
    } else if (stored.threads.length > 0) {
      const ofSession = await derivedHandOvers(sources, stored, sessionFacts);
      if (ofSession !== null) derived.push(...ofSession);
      else if (launchesInWindow > 0) untoldRoles.add(stored.role);
    } else if (launchesInWindow > 0) {
      const counts = (leftOutLaunches[stored.role] ??= { earlierProcesses: 0, sessionGone: 0 });
      const isStored = (await sessionFile(stored.session)) !== null;
      counts[isStored ? "earlierProcesses" : "sessionGone"] += launchesInWindow;
    }
  }
  const ends = [...recorded, ...derived].map(({ at }) => at).sort();
  return {
    handOvers: countedHandOvers(facts, recorded, derived, untoldRoles),
    handOverSpan: ends.length === 0 ? null : { first: ends[0]!, last: ends.at(-1)! },
    leftOutLaunches,
  };
}

/** The session's hand-overs of the window without a recorded fact; null when the engine lost one of its threads. */
async function derivedHandOvers({ engine, window, reviews }: HandOverSources, { session, role, threads }: StoredSession, facts: readonly HandOverFact[]): Promise<DerivedHandOver[] | null> {
  const opened = await openedTurns(engine, threads);
  if (opened === null) return null;
  const isDuring = ({ openedAt, endsBefore }: OpenedTurn, at: string) => at >= openedAt && (endsBefore === null || at < endsBefore);
  const isUnrecorded = (turn: OpenedTurn) => !facts.some(({ at }) => isDuring(turn, at));
  const handOvers: DerivedHandOver[] = [];
  for (const turn of opened.filter((each) => isIn(window, each.endedAt) && isUnrecorded(each))) {
    const results = await Promise.all(turn.turns.map((id) => engine.awaitTurn(id)));
    if (!isHandOverByText(results)) continue;
    const review = reviews.find(({ sessionId, at }) => sessionId === session.id && isDuring(turn, at));
    const isRequired = !turn.prompt.includes(RELAY_ENDING);
    handOvers.push({
      at: turn.endedAt,
      agent: `${role}:${session.id}`,
      role,
      wave: null,
      plan: null,
      session: session.id,
      path: "text",
      expect: isRequired ? "required" : "optional",
      wasMissing: isRequired && results.some((result) => isFailedBy(result, "output_missing")),
      malformed: results.filter((result) => isFailedBy(result, "output_invalid")).length,
      ...endingOf(results, review),
    });
  }
  return handOvers;
}

const isFailedBy = (result: TurnResult, reason: "error" | "output_invalid" | "output_missing"): boolean => result.status === "failed" && result.reason === reason;

/** Whether the turns were asked for a structured answer and none was cancelled or failed for another reason. */
function isHandOverByText(results: readonly TurnResult[]): boolean {
  const isAborted = results.some((result) => result.status === "interrupted" || isFailedBy(result, "error"));
  const isStructured = results.some((result) => result.status === "failed" || (result.status === "completed" && result.output !== undefined));
  return isStructured && !isAborted;
}

/** How the turns' hand-over ended: a reviewer's as its stored review says, else as far as the turns themselves tell. */
function endingOf(results: readonly TurnResult[], review: JudgedReview | undefined): Pick<DerivedHandOver, "outcome" | "refused"> {
  const refusals = results.length - 1;
  const hasAnswer = results.at(-1)!.status === "completed";
  if (review?.status === "ok") return { outcome: "accepted", refused: refusals };
  if (hasAnswer) {
    if (review?.status === "malformed") return { outcome: "refused", refused: refusals + 1 };
    // Only the last allowed correction is not sent back when it is refused.
    const isDecided = refusals < MAX_REFUSAL_TURNS;
    return isDecided ? { outcome: "accepted", refused: refusals } : { outcome: null, refused: null };
  }
  // The answer was asked for again outside the conversation, which no transcript holds.
  const isKnownFailure = review?.status === "malformed" || review?.status === "failed";
  return { outcome: isKnownFailure ? "missing" : null, refused: refusals };
}

/** The ended turns of the session's threads, oldest first; null when the engine lost a thread. */
async function openedTurns(engine: Engine, threads: readonly SessionId[]): Promise<OpenedTurn[] | null> {
  try {
    const ofThreads = await Promise.all(threads.map((thread) => openedTurnsOfThread(engine, thread)));
    const turns = ofThreads.flat().toSorted((first, second) => first.openedAt.localeCompare(second.openedAt));
    const endedTurns = turns.map((turn, index) => ({ ...turn, endsBefore: turns[index + 1]?.openedAt ?? null }));
    return endedTurns.filter(({ isRunning }) => !isRunning);
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return null;
    throw error;
  }
}

async function openedTurnsOfThread(engine: Engine, thread: SessionId): Promise<(Omit<OpenedTurn, "endsBefore"> & { isRunning: boolean })[]> {
  const { status } = await engine.getSession(thread);
  const itemsByTurn = Map.groupBy(await transcriptItems(engine, thread), ({ turn }) => turn);
  const opened: Omit<OpenedTurn, "endsBefore">[] = [];
  for (const [turn, items] of itemsByTurn) {
    const message = items.find((item) => item.type === "user");
    if (message === undefined) continue;
    const prompt = message.content.map((part) => (part.type === "text" ? part.text : "")).join("");
    const endedAt = items.at(-1)!.at;
    const refused = prompt.startsWith(REFUSAL_PROMPT) ? opened.at(-1) : undefined;
    if (refused === undefined) {
      opened.push({ openedAt: message.at, endedAt, prompt, turns: [turn] });
    } else {
      refused.turns.push(turn);
      refused.endedAt = endedAt;
    }
  }
  return opened.map((turn, index) => ({ ...turn, isRunning: status === "running" && index === opened.length - 1 }));
}

/** Counted by the one derivation `insights` uses; a count one of whose turns is unknown is null. */
function countedHandOvers(facts: RunFacts, recorded: readonly HandOverFact[], derived: readonly DerivedHandOver[], untoldRoles: ReadonlySet<AgentType>): QualityBaseline["handOvers"] {
  const settled = derived.map((turn): HandOverFact => ({ ...turn, outcome: turn.outcome ?? "accepted", refused: turn.refused ?? 0 }));
  // The window is the scope here, whatever wave a turn belongs to.
  const turns = [...recorded, ...settled].map((turn) => ({ ...turn, wave: null }));
  const counted = handOversOf([], { ...facts, handOvers: turns }, "all");
  const roles = new Set([...turns.map(({ role }) => role), ...untoldRoles]);
  return Object.fromEntries(
    [...roles].map((role): [AgentType, RoleHandOvers] => {
      const { text = null, tool = null } = counted[role] ?? {};
      const undecided = derived.filter((turn) => turn.role === role && turn.outcome === null);
      return [
        role,
        {
          text: untoldRoles.has(role) ? UNKNOWN_COUNTS : withUnknowns(text, undecided),
          tool,
          recorded: recorded.filter((turn) => turn.role === role).length,
          undecidable: untoldRoles.has(role) ? null : undecided.length,
        },
      ];
    }),
  );
}

function withUnknowns(counts: HandOverCounts | null, undecided: readonly DerivedHandOver[]): HandOverCounts | null {
  if (counts === null || undecided.length === 0) return counts;
  const isFailureUnknown = undecided.some(({ expect }) => expect === "required");
  const isRefusalUnknown = undecided.some(({ refused }) => refused === null);
  return { ...counts, accepted: null, failed: isFailureUnknown ? null : counts.failed, refused: isRefusalUnknown ? null : counts.refused };
}

// Printing

const SHORT_COMMIT_CHARS = 8;
const PERCENT = 100;

const countText = (count: number | null): string => (count === null ? "unknown" : String(count));
const dollars = (amount: number): string => `$${amount.toFixed(2)}`;

export function baselineText(baseline: QualityBaseline): string {
  const { window, releases, firstReviews, malformedReviews, roundsPerTask, costPerTask, waveCostPerTask, leftOutTasks, handOvers, handOverSpan, leftOutLaunches } = baseline;
  const launches = releases.reduce((sum, release) => sum + release.launches, 0);
  const releaseTexts = releases.map(({ release, launches: count }) => `${release?.slice(0, SHORT_COMMIT_CHARS) ?? "unknown"} (${count})`);
  const leftOutTexts = Object.entries(leftOutLaunches).map(([role, { earlierProcesses, sessionGone }]) => `- ${role}: ${earlierProcesses} as Pi processes of earlier releases, ${sessionGone} whose session is gone`);
  return [
    `Window: ${window.from} to ${window.to}`,
    "",
    `Releases, in the order of their first launch (launches; ${launches} in all)`,
    releaseTexts.join(", ") || "none",
    "",
    "First reviews that reject",
    `- tasks: ${firstReviewsText(firstReviews.tasks)}`,
    `- waves: ${firstReviewsText(firstReviews.waves)}`,
    `- reviews that ended malformed: ${malformedReviews.total}, of them ${malformedReviews.earlierProcesses} by Pi processes of earlier releases, which no hand-over count below holds`,
    "",
    "Done tasks of the waves that ended in the window",
    `- rounds per task: ${figureText(roundsPerTask, (value) => value.toFixed(2))}`,
    `- cost per task, its own agents: ${figureText(costPerTask, dollars)}`,
    `- cost per task, all agents of its wave: ${waveCostPerTask === null ? "unknown" : `mean ${dollars(waveCostPerTask.mean)} (${waveCostPerTask.cases} tasks)`}`,
    `- started tasks left out: ${leftOutTasks.waveOpen} of waves not ended by the window's end, ${leftOutTasks.waveNotKept} of ended waves without a kept record`,
    "",
    `Hand-overs, counted from ${handOverSpan === null ? "no turn" : `${handOverSpan.first} to ${handOverSpan.last}`}`,
    "| role | path | expected (cases) | accepted | missing | malformed | refused | failed |",
    "|---|---|---|---|---|---|---|---|",
    ...Object.entries(handOvers).flatMap(([role, { text, tool }]) => [...countsRow(role, "text", text), ...countsRow(role, "tool", tool)]),
    "",
    "Where the turns come from",
    ...Object.entries(handOvers).map(([role, { recorded, undecidable }]) => `- ${role}: ${recorded} from recorded facts; ${undecidable === null ? "transcripts tell nothing of the others" : `${undecidable} of the derived ones undecidable`}`),
    "",
    "Launches on neither path, left out",
    ...(leftOutTexts.length === 0 ? ["none"] : leftOutTexts),
  ].join("\n");
}

function firstReviewsText({ rejected, cases }: FirstReviews): string {
  return cases === 0 ? "unknown (0 cases)" : `${((rejected / cases) * PERCENT).toFixed(1)}% (${rejected} of ${cases})`;
}

function figureText(figure: Figure, format: (value: number) => string): string {
  return figure === null ? "unknown (0 tasks)" : `mean ${format(figure.mean)}, median ${format(figure.median)} (${figure.cases} tasks)`;
}

function countsRow(role: string, path: HandOverFact["path"], counts: HandOverCounts | null): string[] {
  if (counts === null) return [];
  const { expected, accepted, missing, malformed, refused, failed } = counts;
  return [`| ${role} | ${path} | ${[expected, accepted, missing, malformed, refused, failed].map(countText).join(" | ")} |`];
}

function windowOf(args: string[]): TimeWindow {
  const { values } = parseArgs({ args, options: { from: { type: "string" }, to: { type: "string" } } });
  const isoTime = (name: "from" | "to") => {
    const time = new Date(values[name] ?? "");
    if (Number.isNaN(time.getTime())) throw new Error(`--${name} must be an ISO time, got ${JSON.stringify(values[name] ?? null)}`);
    return time.toISOString();
  };
  const window = { from: isoTime("from"), to: isoTime("to") };
  if (window.from >= window.to) throw new Error(`--from (${window.from}) must be before --to (${window.to})`);
  return window;
}

if (import.meta.main) {
  const window = windowOf(process.argv.slice(2));
  try {
    console.log(baselineText(await qualityBaseline(window, await agentEngine(console.error))));
  } finally {
    await closeEngine();
  }
}
