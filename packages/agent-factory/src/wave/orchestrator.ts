/**
 * A wave's orchestrator: turns the wave's goal into its contracts and tasks. One session per orchestrated wave, stored in the
 * wave's own directory (`orchestratorHome`), with the map of its goal (`goalMap`): the index of directories ends its system
 * prompt, the full views of the directories the goal names go into the brief; resumed for every turn on that wave. The
 * wave's runner calls its turns one after another; the sessions of a plan's waves run side by side, each turn in a reading folder
 * of its own at the tip of the wave's central branch as the turn starts (detached), released at the turn's end.
 * - Launched like the reviewer (`withRoleSlot`, `runRoleChild`): its tools are the role's (`agents/agent-roles.ts`), its values name
 *   the wave (`AGENT_VALUE.orchestratorPlan`); a folder it changed is put back and its turn is void; its folder links the
 *   wave's cross-repository dependencies (`waveSlotDependencies`)
 * - An orchestrating turn's brief (`brief.md`) holds the documents its session starts from: the goal, the wave's tasks with
 *   their states, the index of the waves around it (`surroundingsText`, fetched by the runner: their texts are read on
 *   demand), the whole facts of the contracts the wave lists with the names of its own and the store's others, what runs now
 *   (free pi-slots, the started tasks of the open waves on its target), the plan's scouts
 * - Its turn ends with `orchestration_done {summary, plan_complete, deviations, owner_changes, breaking, follow_ups, limits}`, the entries
 *   marked owner also as `owner_notes`; the wave runner (`wave-build.ts`) moves the stage. Its decisions are only the
 *   changes to those in force (contract closing-changes), so a turn that can end with a closing is told their keys
 * - The session is one thread per wave (`runRoleChild`), resumed for every turn: a turn hands over by the tool of its
 *   contract (`turnHandOver`), a closing by `orchestration_done`, which `recordOrchestration` records once accepted. A
 *   relay turn closes only when the plan or its `plan_complete` changed
 * - A session that ran on a Pi process of its own has no thread: a turn outside orchestrating opens the new one with
 *   the last brief (`briefForNewThread`)
 * - The orchestrator gets its output notice between two steps (`outputNoticeHook`)
 * - A goal changed after a finished turn (`waves.update`) gets a turn too, told the goal before and the wave's tasks;
 *   so does a wave whose holders ended (the stage's `detail` says why), told its tasks to add what it still lacks
 * - Every turn on a wave but one on disputed findings opens with what happened since the last one, oldest first (`sinceLastTurn`), before the prompt's
 *   text, so it decides knowing all of it: the pool messages waiting for it (`waitingPoolMessages`), the supervisor's
 *   messages an earlier release left in the log (`untoldMessages`), the changes of the contracts its
 *   wave lists (`untoldContractChanges`, never its own writes), the whole reports of its coders who finished
 *   (`untoldTaskHandoffs`, contract coder-hand-over: once the coder handed over, while its gates and review
 *   still run, else once the task is done; one too long for a turn is cut and kept whole in a file, `fittedReport`), its central branch's syncs (`untoldSyncMessages`, contract target-sync; a silent sync has none) and the tests a
 *   coder at work repeats slowly without a pass (`untoldStuckTests`, contract test-runs); a turn that ran to
 *   its end records all of them told in one `told` event, one cut short or failed gives them again. The pool messages are
 *   confirmed after that event: one whose confirmation was lost is known by its id there and only confirmed
 * - No turn starts while the message pools cannot be reached: it rejects with `PoolsUnreachableError`, or ends as a failed
 *   turn when the engine cannot be reached either (the pools' tool server needs it)
 * - A coder's question is one of those pool messages: any turn may be given it and answers it with `reply`, or asks its
 *   supervisor first; the wave runner notes one left open to the supervisor (`questionsLeftOpen`)
 * - A ruling (`ruleOn`) is a turn on a task blocked after its rounds or on the wave's rejection or failed suites: it rules with its tools,
 *   then ends with `orchestration_done`, restating the closing's other fields as they stand after the ruling (the plan report reads the last one)
 * - Disputed findings of a review get a turn for them alone (`ruleOnFindings`): it hands over by `rule_on_findings`, cannot
 *   close, and is told nothing else, so what is untold still wakes the orchestrator afterwards
 * - Handoffs and syncs queue until another turn runs or a decision nears (`relayReason`, `wave-build.ts`; contract
 *   coder-hand-over: once the closing says `plan_complete`, a handoff that leaves nothing open brings no turn about by itself, also at
 *   the wave's end, so a wave may be reviewed with it untold). A turn on them gives the building wave a relay turn (`relayChanges`): it passes changes on to its coders and acts on handoffs and syncs (continue, or change what is pending); its closing is
 *   recorded as an `orchestrated` event, as a ruling's is
 * - A relay turn of a wave that stands still as it launches is told so (`standstillLines`), whatever woke it, and its `told`
 *   event names that standstill: one such turn per standstill
 * - Once the wave's review passed it writes the wave's changelog entry and its summary for the user (`writeChangelog`, contract
 *   merge-summary): asked in one question outside its conversation (`askThreadFor`) with the reports of the wave's reviews and the
 *   handoffs no turn was told, which stay untold as the session keeps nothing of it. Without an answer a short turn
 *   without a closing hands the entry over by `wave_changelog`; the summary never costs a turn
 * - Each turn records what it works on (`OrchestratorTurn`, given by its caller) in its `orchestrator_launch`; views and
 *   stats read a turn's subject from there, never from its prompt
 * - Each launched turn, the changelog question outside the conversation included, leaves one `orchestrator_turn` run fact
 *   as it ends (`recordWakeUp`): what woke it, its own usage and whether it changed or told something. A turn whose agent
 *   never started leaves none
 * - Every turn kind runs at the wave's thinking level: a level changed within a session loses its prompt cache
 * - Every turn kind runs on the same tier (`orchestratorAgent`), so a session keeps its model while its goal stays: the
 *   `orchestrator` role tier when the goal names a file or directory of the map at the wave's base
 *   (`goalNamesMapDirectory`, goalMap's rule), else `GOAL_WITHOUT_PATHS_TIER`: such a goal gives nothing to start from.
 *   Role tier and models are those of the settings stored with the wave, never the repository's later ones
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { withLock } from "../base/lock.ts";
import type { MessageId } from "harness-bridge/message-pools";
import { confirmMessages, pendingMessages } from "../agents/message-client.ts";
import { MESSAGE_TOOL_NAME, type PendingMessage } from "../agents/message-host.ts";
import { messageData, postAddress } from "../agents/messages.ts";
import { ORCHESTRATION_DONE, RULE_ON_FINDINGS, WAVE_CHANGELOG, type FindingRuling, type OrchestrationDone, type RuleOnFindings, type WaveChangelog } from "agent-definitions/contracts";
import { disputedText, findingIdFaults } from "../task/findings.ts";
import { readHandOver } from "../agents/hand-over.ts";
import { checkRuleOnFindings, findingsToRuleOn, type RuleOnFindingsGiven } from "./finding-rulings.ts";
import { checkOrchestrationDone, ORCHESTRATION_DONE_TOOL, recordOrchestration } from "./orchestration-closing.ts";
import { composedPrompt, runRoleChild, withRoleSlot, type RoleHandOver, type RoleLaunch, type RoleRun, type ComposedPrompt } from "../agents/role-child.ts";
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { compose, storyFormat } from "../agents/context-launcher.ts";
import { deliveredUses, goalMap, goalNamesMapDirectory, type MapContext } from "../agents/context-map.ts";
import { recordMapUse } from "../agents/map-use.ts";
import { planScouts, type PlanScout } from "../agents/scouts.ts";
import { SPAWN_SUBAGENT_TOOL_NAME } from "../agents/subagents.ts";
import { waveContractName } from "./contracts.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { stuckTestKey, stuckTests, type StuckTest } from "../pool/test-streaks.ts";
import { readCommands, recordRunFact, type OrchestratorTurnFact } from "../base/run-facts.ts";
import { type AgentLaunch, type Standstill, type Tier, type Usage, type WakeReason } from "../answers.ts";
import { entryText } from "memory-store/changelog";
import { CHANGELOG_FORMAT } from "../task/commitmsg.ts";
import { sessionSummary, type SessionSummary } from "../task/task-views.ts";
import { tasksWithIds, type TaskRecord } from "../task/tasks.ts";
import { contractNames, contractNote, contractsByStability, readContract, readWaveDecisions } from "./contracts.ts";
import { isActingCall, ORCHESTRATOR_TURN_LOCK, orchestratorHome, turnsSince, usageOutsideSince } from "./orchestrator-session.ts";
import { addUsage, errorText, FactoryError, ifMissing, short } from "../base/util.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import { untoldContractChanges, untoldHandoffs, untoldMessages, untoldStuckTests, untoldSyncMessages, DEFAULT_THINKING, type OrchestratorTurn, type OwnerNote, type WaveEvent, type WaveFinalReview, type WaveFold, type WaveTaskReview } from "./wave-record.ts";
import { waveUpstreams, type WaveUpstream } from "./wave-links.ts";
import { isMapUpdateScout } from "./wave-map-update.ts";
import { handedOverMessageIds } from "./older-messages.ts";
import { toldMessageIds, untoldAnswerCount } from "./wave-questions.ts";
import { isOnStackCommit } from "./wave-queue.ts";
import { appendWaveEvent, readWave, readWaveSyncs, waveSlotDependencies } from "./wave-store.ts";
import type { RunStep, StepDecision, TurnId } from "harness-bridge";
import { dueOrchestratorNotice, ORCHESTRATOR_NOTICE_TYPE, stepEntry, type SessionEntry } from "../task/output-limits.ts";
import { askThreadFor, bareToolName } from "../agents/thread-transcript.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { agentEngine } from "../base/engine.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

export { ORCHESTRATOR_TURN_LOCK, orchestratorHome } from "./orchestrator-session.ts";

/** In the orchestrator's directory: what its last orchestrating turn was told. */
const BRIEF_FILE = "brief.md";

/** The orchestrator's closing of a wave, restated in full by every `orchestration_done`; its decisions stand in the wave's contract. */
export type OrchestrationClosing = {
  summary: string;
  /** The wave needs no further task as far as the orchestrator knows. */
  plan_complete: boolean;
  deviations: string[];
  owner_changes: string[];
  breaking: string[];
  follow_ups: string[];
  limits: string[];
  owner_notes: OwnerNote[];
};

/** What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it edited. */
export type OrchestratorRun = { closing: OrchestrationClosing | null; edited: string[] };

/**
 * What the runner knows for an orchestrating turn: `reason` what woke it, `before` the goal its last finished turn was given (null before one),
 * the wave's tasks with their states, and the started unfinished tasks of the open waves on its target (`running`).
 */
export type OrchestratingSituation = {
  reason: WakeReason;
  before: string | null;
  tasks: { key: string; title: string; state: string }[];
  running: { wave: string; key: string; state: string; files: string[] }[];
};

/** Why a relay turn runs: `reason` is recorded, `because` is what the orchestrator reads. */
export type WakeUp = { reason: WakeReason; because: string };

/** The contracts' section: every fact of the contracts the wave lists. */
async function contractsSection(fold: WaveFold & { plan: string }): Promise<string[]> {
  const listed = contractsByStability(fold.contracts ?? []);
  const contractTexts = await Promise.all(
    listed.map(async (name) => {
      const facts = await readContract(fold.plan, name, true);
      return [`### ${name}`, "", ...[...facts].map(([path, text]) => `#### ${path}\n\n${text}\n`)];
    }),
  );
  return listed.length === 0 ? ["(none listed)", ""] : contractTexts.flat();
}

/** The lines naming the wave's own contract and the store's contracts it does not list. */
async function waveContractLines(fold: WaveFold & { plan: string }): Promise<string[]> {
  const listed = fold.contracts ?? [];
  const otherNames = (await contractNames(fold.plan)).filter((name) => !listed.includes(name));
  return [
    `The wave's own contract (where orchestration_done stores your decisions): ${waveContractName(fold.tag)}`,
    `The store's other contracts: ${otherNames.join(", ") || "(none)"}`,
  ];
}

/** What a turn that can end with a closing reads of the decisions in force: their keys alone. */
async function decisionKeysLine(fold: WaveFold & { plan: string }): Promise<string> {
  const { decisions } = await readWaveDecisions(fold.plan, fold.tag);
  if (decisions.length === 0) return "No decision is in force yet: a closing states all decisions of the wave, each under a key of your own.";
  const keys = decisions.map(({ key }) => key).join(", ");
  return `Decisions in force, by key: ${keys}. A closing states only what is new (under a new key), changed (whole, under its key) or withdrawn (its key in withdrawn); every other decision still holds.`;
}

/** The waves of the upstreams, without those cancelled. */
function standingWaves(upstreams: readonly WaveUpstream[]): WaveFold[] {
  return upstreams.flatMap(({ wave }) => (wave === null || wave.stage === "cancelled" ? [] : [wave]));
}

/**
 * What its branch holds of the waves it comes after not merged yet: their commits, or for a wave an earlier release started a
 * stack commit, which holds their change in its files, not in its history.
 */
async function upstreamLines(fold: WaveFold, earlierWaves: readonly WaveFold[]): Promise<string[]> {
  const isOnStack = await isOnStackCommit(fold);
  const held = earlierWaves.filter((earlier) => earlier.repo === fold.repo && earlier.stage !== "merged" && (earlier.isBuilt || isOnStack));
  if (held.length === 0) return [];
  const tags = held.map((earlier) => earlier.tag).join(", ");
  if (!isOnStack) {
    return [`Its central branch holds the commits of the waves ${tags}, not merged yet: what they still change, such as a review fix, is merged into it as it comes.`];
  }
  return [`Its central branch starts on a stack commit holding the changes of the waves ${tags}, not merged yet: their code is in its files, not in its history (git log shows one stack commit, none of their commits).`];
}

/** The free pi-slots now. */
export async function freeSlotLine(): Promise<string> {
  const { cap, slots } = await lookPiSlots();
  const heldCount = slots.filter((entry) => entry.owner !== null).length;
  return `Free pi-slots: ${Math.max(0, cap - heldCount)} of ${cap}.`;
}

/** The started, unfinished tasks of the open waves on the wave's target. */
async function runningSection(running: OrchestratingSituation["running"]): Promise<string[]> {
  const slotLine = await freeSlotLine();
  const taskLines = running.map((task) => `- ${task.wave} ${task.key} (${task.state}): ${task.files.join(", ") || "(no declared files)"}`);
  return [slotLine, "", ...(taskLines.length === 0 ? ["(no task runs)"] : taskLines)];
}

/** Who started a scout: a wave's tag (a removed wave's short id), a task's short id or its plan. */
async function scoutStarter(scout: PlanScout): Promise<string> {
  const { kind, id } = scout.caller;
  if (kind === "plan") return "the plan";
  if (kind !== "wave" || id === null) return `${kind} ${short(id)}`;
  const tag = await readWave(id).then((wave) => wave.fold.tag, () => short(id));
  return `wave ${tag}`;
}

/** The scouts' section: every scout of the plan's store but the waves' map updates, with its type, state, starter, concern, questions, writes and report. */
export async function scoutsSection(store: string): Promise<string[]> {
  const scouts = (await planScouts(store)).filter((scout) => !isMapUpdateScout(scout));
  const usage = `Read the report of a finished scout that covers your concern; for a running one call ${SPAWN_SUBAGENT_TOOL_NAME} with its type and exactly its task and you get its report.`;
  const entries = await Promise.all(
    scouts.map(async (scout) => {
      const questions = scout.questions.map((question) => `  - asks: ${question}`);
      const written = scout.written.length === 0 ? [] : [`  - wrote: ${scout.written.join(", ")}`];
      const report = scout.reportPath === null ? [] : [`  - report: ${scout.reportPath}`];
      return [`- ${short(scout.id)} (${scout.role}, ${scout.state}, started by ${await scoutStarter(scout)}): ${scout.concern}`, ...questions, ...written, ...report];
    }),
  );
  return scouts.length === 0 ? ["(none)"] : [usage, "", ...entries.flat()];
}

/** The turn's brief, the documents the session starts from (the header says which). */
async function orchestratingBrief(fold: WaveFold & { plan: string }, folder: string, goalMapViews: string | undefined, surroundings: string | null, situation: OrchestratingSituation): Promise<ComposedPrompt> {
  const { before, tasks } = situation;
  const isGoalChanged = before !== null && before !== fold.goal;
  const isTasksShown = before !== null || tasks.length > 0;
  const startNowFirst = "Write first the tasks that can start now (they wait for no task, and no running task holds their files), the longest first, then those that wait.";
  const instruction =
    before === null
      ? `Write the wave's contracts and tasks, then end the turn with ${ORCHESTRATION_DONE_TOOL}. ${startNowFirst} The wave may start with a first task or a few and no further plan: close with plan_complete: false then, and you are woken on the coders' handoffs to add the next tasks. After plan_complete: true a handoff that leaves nothing open wakes you no more: the wave starts its remaining tasks and goes to its review without you.`
      : isGoalChanged
        ? `The goal changed: write the tasks for what was added or changed (waves.add; waves.add with replaces for a task not done that no longer fits; tasks.update for a task of yours whose fields change; tasks.message for a started task the changed goal affects without changing its fields; contract_write for a contract that changes), add none for what the tasks cover already, then end the turn with ${ORCHESTRATION_DONE_TOOL}. ${startNowFirst}`
        : `The goal did not change: add the tasks the wave still lacks, from the code as it is now (waves.add), then end the turn with ${ORCHESTRATION_DONE_TOOL}. ${startNowFirst}`;
  const specifications = fold.specifications ?? [];
  const earlierWaves = standingWaves(await waveUpstreams(fold));
  const header = [
    `# Wave ${fold.tag}: ${fold.title}`,
    "",
    `The code is in ${folder} (the wave's central branch, read only). The memory store ${fold.plan} is the plan's (contracts, run/); the map is the repository's: its index of directories is in your system prompt, the full views of the directories your goal names follow the goal, map_read reads any other directory with the list of its files, or a file.`,
    ...(await waveContractLines(fold)),
    ...(await upstreamLines(fold, earlierWaves)),
  ];
  const lines = (section: string[]): string => section.join("\n").trim();
  const context = await compose("orchestrator", {
    root: folder,
    surroundings: surroundings ?? `The store ${fold.plan} has no plan record.`,
    ownContracts: lines(await contractsSection(fold)),
    header: lines(header),
    goal: fold.goal,
    mapViews: goalMapViews,
    specifications: specifications.length === 0 ? undefined : `The wave serves the specifications: ${specifications.join(", ")}`,
    why: fold.detail ?? undefined,
    goalBefore: isGoalChanged ? before : undefined,
    tasks: isTasksShown ? tasks.map((task) => `- ${task.key} (${task.state}): ${task.title}`).join("\n") || "(none)" : undefined,
    running: lines(await runningSection(situation.running)),
    scouts: lines(await scoutsSection(fold.plan)),
    instruction,
  });
  return composedPrompt(context);
}

/** Heading of what a turn is told before its own text; `protocol/orchestrator.md` names it. */
const SINCE_HEADING = "## Since your last turn (oldest first)";

/** Told for a `done` task whose coder wrote nothing: the orchestrator still learns that it ended. */
const NO_HANDOFF = "(no handoff)";

/** The most of one coder's report a turn is told: about twice what all but one in a hundred final messages take. */
const REPORT_MAX_CHARS = 10_000;

/** A started task of the wave with its record and what its session says. */
type StartedTask = { key: string; title: string; record: TaskRecord; summary: SessionSummary };

async function startedTasks(fold: WaveFold): Promise<StartedTask[]> {
  const records = await tasksWithIds(fold.tasks.filter((task) => task.started).map((task) => task.id));
  const started = await Promise.all(
    fold.tasks.map(async ({ key, title, id }) => {
      const record = records.get(id);
      if (record === undefined) return [];
      return [{ key, title, record, summary: await sessionSummary({ dir: record.sessionDir, id: record.sessionId }) }];
    }),
  );
  return started.flat();
}

/** What the coder of a `done` task leaves: its hand-over and, when it wrote on after it or handed over nothing, its final message. */
function finalReport({ handoff, lastMessage }: SessionSummary): string {
  if (lastMessage === null) return NO_HANDOFF;
  return handoff === null || handoff === lastMessage ? lastMessage : `${handoff}\n\n${lastMessage}`;
}

/**
 * The report of the task `key` as a turn is told it: one over `REPORT_MAX_CHARS` loses its middle (what a
 * hand-over leaves open stands at its beginning) and is stored whole in the orchestrator's directory, which its `read` tool reaches.
 */
async function fittedReport(waveId: string, key: string, report: string): Promise<string> {
  if (report.length <= REPORT_MAX_CHARS) return report;
  const reportFile = join(orchestratorHome(waveId).dir, `report-${key}.md`);
  await writeFile(reportFile, report);
  const halfChars = REPORT_MAX_CHARS / 2;
  // A cut can split a surrogate pair.
  const beginning = report.slice(0, halfChars).toWellFormed();
  const end = report.slice(-halfChars).toWellFormed();
  const cutNote = `[Cut here: ${report.length - REPORT_MAX_CHARS} of ${report.length} characters left out, a turn is told at most ${REPORT_MAX_CHARS} of a report. The whole report is in ${reportFile}: read it with the read tool.]`;
  return [beginning, cutNote, end].join("\n\n");
}

/** The `handoffs` with each report cut to what a turn is told (`fittedReport`). */
function fittedHandoffs(waveId: string, handoffs: UntoldItems["handoffs"]): Promise<UntoldItems["handoffs"]> {
  return Promise.all(handoffs.map(async (untold) => ({ ...untold, handoff: await fittedReport(waveId, untold.key, untold.handoff) })));
}

/**
 * The handoffs of the wave's started tasks no turn of its orchestrator was told yet (contract coder-hand-over); `events` its log.
 * A task not cancelled has one once its coder handed over, whatever its state; a `done` task has `finalReport`.
 */
function untoldTaskHandoffs(tasks: readonly StartedTask[], events: readonly WaveEvent[]): ReturnType<typeof untoldHandoffs> {
  const handoffs = tasks.map(({ key, title, record, summary }) => {
    const { hasOpenPoints } = summary;
    const state = summary.snapshot?.state;
    // From the first report: later rounds must not restart the time a handoff has waited.
    const at = summary.handoffAt ?? summary.snapshot?.at ?? record.createdAt;
    if (state === "cancelled") return { key, title, handoff: null, hasOpenPoints, at };
    const handoff = state === "done" ? finalReport(summary) : summary.handoff;
    return { key, title, handoff, hasOpenPoints, at };
  });
  return untoldHandoffs(events, handoffs);
}

/** The reports of tests the coders at work repeat (contract test-runs) no turn was told yet, each with its task's key. */
async function untoldTaskStuckTests(waveId: string, tasks: readonly StartedTask[], events: readonly WaveEvent[]): Promise<(StuckTest & { key: string })[]> {
  const keysAtWork = new Map(tasks.filter(({ summary }) => summary.snapshot?.state === "running").map(({ key, record }) => [record.id, key]));
  if (keysAtWork.size === 0) return [];
  const untold = untoldStuckTests(events, stuckTests(await readCommands(waveId)));
  return untold.flatMap((stuck) => {
    const key = keysAtWork.get(stuck.task);
    return key === undefined ? [] : [{ ...stuck, key }];
  });
}

export interface UntoldItems {
  messages: ReturnType<typeof untoldMessages>;
  contractChanges: ReturnType<typeof untoldContractChanges>;
  handoffs: ReturnType<typeof untoldTaskHandoffs>;
  syncMessages: ReturnType<typeof untoldSyncMessages>;
  stuckTests: Awaited<ReturnType<typeof untoldTaskStuckTests>>;
  isEmpty: boolean;
}

const NOTHING_UNTOLD: UntoldItems = { messages: [], contractChanges: [], handoffs: [], syncMessages: [], stuckTests: [], isEmpty: true };

/** The process that holds the message pools gave no answer: whether something waits for the orchestrator is unknown. */
export class PoolsUnreachableError extends Error {}

const orchestratorPost = (wave: string) => postAddress({ role: "orchestrator", wave });

/**
 * The pool messages no settled turn of the wave's orchestrator was given yet, oldest first; `events` its log. Confirms
 * those a turn was given and those the log holds as `message` events, which a turn is told from there.
 */
export async function waitingPoolMessages(wave: string, events: readonly WaveEvent[]): Promise<PendingMessage[]> {
  const post = orchestratorPost(wave);
  const known = toldMessageIds(events).union(handedOverMessageIds(events));
  return reachPools(async () => {
    const { waiting = [], handled = [] } = Object.groupBy(await pendingMessages(post), ({ message }) => (known.has(message.id) ? "handled" : "waiting"));
    if (handled.length > 0) await confirmMessages(post, handled.map(({ message }) => message.id));
    return waiting;
  });
}

/** What `access` to the message pools answers; its failure is a `PoolsUnreachableError`. */
export async function reachPools<Answer>(access: () => Promise<Answer>): Promise<Answer> {
  try {
    return await access();
  } catch (error) {
    throw new PoolsUnreachableError(`the message pools cannot be reached: ${errorText(error)}`, { cause: error });
  }
}

/** What the wave's log and its tasks hold that its orchestrator was not told yet; pool messages: `waitingPoolMessages`. */
export async function untoldItems(fold: WaveFold, events: readonly WaveEvent[]): Promise<UntoldItems> {
  const messages = untoldMessages(events);
  const contractChanges = untoldContractChanges(events, fold.id);
  const tasks = await startedTasks(fold);
  const handoffs = untoldTaskHandoffs(tasks, events);
  const syncMessages = untoldSyncMessages(events, await readWaveSyncs(fold.id));
  const stuckTests = await untoldTaskStuckTests(fold.id, tasks, events);
  const isEmpty = [messages, contractChanges, handoffs, syncMessages, stuckTests].every((items) => items.length === 0);
  return { messages, contractChanges, handoffs, syncMessages, stuckTests, isEmpty };
}

/** What a turn reads of a test a coder repeats, with what it can do about it. */
function stuckTestText({ key, test, runs, spentMs }: UntoldItems["stuckTests"][number]): string {
  return [
    `The coder of ${key} ran ${test} ${runs} times in a row without a pass, ${Math.round(spentMs / 60_000)} min in all. Nothing was stopped; you decide:`,
    `- \`send\` of ${MESSAGE_TOOL_NAME} to ${key}: run one case alone, set a short limit, or take another approach`,
    `- \`tasks.cancel\` of ${key}`,
    "- Nothing, when the runs bring it forward",
  ].join("\n");
}

/** The untold items and pool messages as one section, oldest first; empty without any. */
function sinceLastTurn({ messages, contractChanges, handoffs, syncMessages, stuckTests, isEmpty }: UntoldItems, poolMessages: readonly PendingMessage[]): string[] {
  if (isEmpty && poolMessages.length === 0) return [];
  const items = [
    ...poolMessages.map(({ message, text }) => ({ at: message.at, title: messageData(message).author === "owner" ? "Message written by the owner" : "Message", text })),
    ...messages.map(({ at, text, question }) => ({ at, title: "Message of the supervisor", text: question === null ? text : `To your question "${question}": ${text}` })),
    ...contractChanges.map((event) => ({ at: event.at, title: "Contract change", text: contractNote(event.name, event.changes ?? []) })),
    ...handoffs.map(({ at, key, title, handoff }) => ({ at, title: `Handoff of ${key}: ${title}`, text: handoff })),
    ...syncMessages.map(({ at, message }) => ({ at, title: "Sync of the wave's central branch", text: message })),
    ...stuckTests.map((stuck) => ({ at: stuck.at, title: `${stuck.key} repeats a slow test`, text: stuckTestText(stuck) })),
  ].toSorted((left, right) => Date.parse(left.at) - Date.parse(right.at));
  return [SINCE_HEADING, "", ...items.map(({ at, title, text }) => `### ${at.slice(11, 16)} UTC, ${title}\n\n${text}\n`), "## This turn", ""];
}

type TurnKind = "orchestrate" | "rule_on_block" | "rule_on_rejection" | "rule_on_findings" | "relay" | "changelog";

export type TurnDeps = { cancelled: () => boolean; signal: AbortSignal; log: (text: string) => void; turnFailed?: (error: string) => void };

/** Whether a turn of `kind` may end with a closing. */
const canClose = (kind: TurnKind): boolean => kind !== "changelog" && kind !== "rule_on_findings";

/** What a turn of `kind` hands over; an accepted closing is recorded for the wave `ids` and given to `onRecorded`. `disputed`: the findings it rules on. */
function turnHandOver(kind: TurnKind, disputed: string[], ids: { wave: string; plan: string }, onRecorded: (closing: OrchestrationClosing) => void): RoleHandOver {
  if (kind === "changelog") return { contract: WAVE_CHANGELOG, expect: "required" };
  const given: RuleOnFindingsGiven = { findings: disputed };
  if (kind === "rule_on_findings") return { contract: RULE_ON_FINDINGS, expect: "required", given, check: checkRuleOnFindings };
  return {
    contract: ORCHESTRATION_DONE,
    expect: kind === "relay" ? "optional" : "required",
    check: checkOrchestrationDone,
    apply: async (closing) => onRecorded(await recordOrchestration(closing as OrchestrationDone, ids)),
  };
}

/** What a turn that was not cut short produced: `entry` a changelog turn's ("" for none), `rulings` one on disputed findings, `closing` the recorded one. */
type TurnRun = { entry: string; rulings: FindingRuling[]; closing: OrchestrationClosing | null; edited: string[]; isSettled: boolean };

const FAILED_TURN: TurnRun = { entry: "", rulings: [], closing: null, edited: [], isSettled: false };

/** Why no agent can run now, null when the engine answers. */
async function engineFailure(log: (text: string) => void): Promise<string | null> {
  try {
    // Asked: this process keeps its connection also once the engine is down.
    await (await agentEngine(log)).harnesses();
    return null;
  } catch (error) {
    return errorText(error);
  }
}

/** Tells the turn the notice due between two of its steps (`dueOrchestratorNotice`). */
function outputNoticeHook(): (step: RunStep) => StepDecision {
  let turn: TurnId | undefined;
  let entries: SessionEntry[] = [];
  let countedTokens = 0;
  return (step) => {
    // A turn opens with a prompt, so its span starts anew.
    if (step.turn !== turn) {
      turn = step.turn;
      entries = [];
      countedTokens = 0;
    }
    entries.push(stepEntry(step.calls.map((call) => bareToolName(call.name)), step.run.outputTokens - countedTokens));
    countedTokens = step.run.outputTokens;
    const notice = dueOrchestratorNotice(entries);
    if (notice === null) return { action: "continue" };
    entries.push({ type: "custom_message", customType: ORCHESTRATOR_NOTICE_TYPE });
    return { action: "continue", message: notice };
  };
}

/** The tier of an orchestrator turn whose wave's goal names no file or directory of the map. */
const GOAL_WITHOUT_PATHS_TIER: Tier = "huge";

/** The launch of an orchestrator turn on the wave `fold`: the `orchestrator` role tier of the settings stored with the wave, or `GOAL_WITHOUT_PATHS_TIER`. */
async function orchestratorAgent(fold: WaveFold): Promise<AgentLaunch> {
  const settings = resolveSettings([fold.overrides]);
  const isGoalNamingPaths = await goalNamesMapDirectory(fold.repo, fold.goal ?? "", fold.base);
  const tier = isGoalNamingPaths ? roleTier(settings, "orchestrator") : GOAL_WITHOUT_PATHS_TIER;
  return { tier, model: settings.models[tier], thinking: fold.thinking ?? DEFAULT_THINKING };
}

function turnOutcome(run: RoleRun | null, isCancelled: boolean): OrchestratorTurnFact["outcome"] {
  if (run === null || run.end.kind === "cancelled" || isCancelled) return "cut_short";
  return run.end.kind === "settled" ? "settled" : "failed";
}

/** The changelog entry a turn of `kind` handed over, "" for none. */
function handedOverEntry(kind: TurnKind, run: RoleRun | null): string {
  if (kind !== "changelog" || run?.handOver.kind !== "accepted") return "";
  return entryText((run.handOver.value as WaveChangelog).entry);
}

/** The rulings a turn on disputed findings handed over, none for another turn. */
function handedOverRulings(kind: TurnKind, run: RoleRun): FindingRuling[] {
  if (kind !== "rule_on_findings" || run.handOver.kind !== "accepted") return [];
  return (run.handOver.value as RuleOnFindings).rulings;
}

/** Records the run fact of one wake-up of the orchestrator of `fold`, which ends now. */
function recordWakeUp(fold: WaveFold & { plan: string }, wakeUp: Pick<OrchestratorTurnFact, "at" | "reason" | "outcome" | "usage" | "acted">): Promise<void> {
  return recordRunFact({ fact: "orchestrator_turn", endedAt: new Date().toISOString(), wave: fold.id, plan: fold.plan, session: orchestratorHome(fold.id).sessionId, ...wakeUp });
}

/** What `read` answers of a session for a run fact; a failure is logged and leaves it unknown, null. */
async function knownOrNull<Value>(read: Promise<Value>, log: (text: string) => void): Promise<Value | null> {
  try {
    return await read;
  } catch (error) {
    log(`reading what a turn of the orchestrator did: ${errorText(error)}`);
    return null;
  }
}

/** Runs the turn `launch` of the wave's orchestrator, woken by `reason`, and records its run fact however it ends. */
async function runRecorded(fold: WaveFold & { plan: string }, { kind, reason }: { kind: TurnKind; reason: WakeReason }, launch: RoleLaunch): Promise<RoleRun | null> {
  const at = new Date().toISOString();
  let isAgentSeen = false;
  let outcome: OrchestratorTurnFact["outcome"] = "failed";
  let entry = "";
  try {
    const run = await runRoleChild("orchestrator", { ...launch, onEvent: () => void (isAgentSeen = true) });
    outcome = turnOutcome(run, launch.cancelled());
    if (outcome === "settled") entry = handedOverEntry(kind, run);
    return run;
  } finally {
    const turns = (await knownOrNull(turnsSince({ dir: launch.dir, id: launch.sessionId }, at), launch.log)) ?? [];
    const isKnown = turns.length > 0;
    const hasCalledToAct = isKnown ? turns.some((turn) => turn.calls.some(isActingCall)) : null;
    const usage = turns.reduce<Usage | null>((sum, turn) => addUsage(sum, turn.usage), null);
    if (isKnown || isAgentSeen) await recordWakeUp(fold, { at, reason, outcome, usage, acted: kind === "changelog" ? entry !== "" : hasCalledToAct });
  }
}

/**
 * One turn of the wave's orchestrator in its session, in a reading folder at the tip of the wave's central branch; `prompt` gets the session's
 * folder and the map of the goal at the wave's base; `reason`: what woke it; `subject`: what it works on, recorded in its
 * `orchestrator_launch`; `standstill`: the one its prompt tells of; `disputed`: the ids of the findings it rules on. Its `kind` decides what it hands over (`turnHandOver`).
 * Null when cut short; `PoolsUnreachableError` before it starts when only the message pools cannot be reached.
 */
async function orchestratorTurn(fold: WaveFold & { plan: string }, turn: { kind: TurnKind; reason: WakeReason; subject: OrchestratorTurn; prompt: (folder: string, map: MapContext) => Promise<{ text: string; parts?: ComposedPrompt["parts"] }>; standstill?: Standstill | null; disputed?: string[] }, deps: TurnDeps): Promise<TurnRun | null> {
  const { dir, sessionId } = orchestratorHome(fold.id);
  await mkdir(dir, { recursive: true });
  return await withLock(join(dir, ORCHESTRATOR_TURN_LOCK), `the orchestrator of wave ${fold.tag} is busy`, Number.POSITIVE_INFINITY, async () => {
    const brief = turn.kind === "orchestrate" ? [] : await briefForNewThread(dir, sessionId);
    const wave = await readWave(fold.id);
    const { events } = wave;
    const isForDisputeAlone = turn.kind === "rule_on_findings";
    const untold = isForDisputeAlone ? NOTHING_UNTOLD : await untoldItems(wave.fold, events);
    const { messages, contractChanges, handoffs, syncMessages, stuckTests, isEmpty } = untold;
    let poolMessages: PendingMessage[];
    try {
      // Read also for a turn that is not told them: without the pools' tool server it could not hand over.
      const waiting = await waitingPoolMessages(fold.id, events);
      poolMessages = isForDisputeAlone ? [] : waiting;
    } catch (error) {
      const failure = await engineFailure(deps.log);
      if (failure === null) throw error;
      deps.turnFailed?.(failure);
      return FAILED_TURN;
    }
    const toldReports = await fittedHandoffs(fold.id, handoffs);
    // DECISION GATE: Orchestrator tier, model and thinking: factory, by the wave's goal, stored settings and level (orchestratorAgent)
    const agent = await orchestratorAgent(fold);
    await appendWaveEvent(fold.id, { kind: "orchestrator_launch", agent, turn: turn.subject });
    const tip = await git(runCommand, fold.repo, ["rev-parse", `refs/heads/${fold.branch}`]);
    const slotRequest = { repo: fold.repo, commit: tip, dependencies: waveSlotDependencies(fold), owner: { kind: "wave" as const, id: fold.id }, child: false, session: { dir, id: sessionId }, cancelled: deps.cancelled };
    let recorded: OrchestrationClosing | null = null;
    const handOver = turnHandOver(turn.kind, turn.disputed ?? [], { wave: fold.id, plan: fold.plan }, (closing) => void (recorded = closing));
    const run = await withRoleSlot(slotRequest, async (slot, folder) => {
      const map = await goalMap(folder, fold.goal ?? "", fold.base);
      const turnPrompt = await turn.prompt(folder, map);
      const closingLines = canClose(turn.kind) ? ["", await decisionKeysLine(fold)] : [];
      const prompt = [...brief, ...sinceLastTurn({ ...untold, handoffs: toldReports }, poolMessages), turnPrompt.text, ...closingLines].join("\n");
      const values = { [AGENT_VALUE.orchestratorPlan]: fold.plan, [AGENT_VALUE.orchestratorWave]: fold.id, [AGENT_VALUE.orchestratorWorktree]: folder };
      const systemMap = { mapIndex: map.inputs.mapIndex };
      const launch: RoleLaunch = { slot, systemMap, dir, sessionId, agentRole: "orchestrator", handle: `orchestrator:${fold.id}`, caller: { kind: "wave" as const, id: fold.id }, agent, rolePrompt: undefined, prompt, promptParts: turnPrompt.parts, values, log: deps.log, cancelled: deps.cancelled, handOver, afterStep: outputNoticeHook() };
      // The reviewed wave merges without its entry rather than after the reset.
      const run = await runRecorded(fold, turn, turn.kind === "changelog" ? { ...launch, skipsResetWait: true } : launch);
      // The index in the system prompt delivers no directory; only an orchestrating turn's brief holds the goal's views.
      const briefViews = turn.kind === "orchestrate" ? map.delivered : [];
      await recordMapUse(fold.plan, deliveredUses(briefViews, "orchestrator", sessionId));
      return run;
    });
    if (run === null || run.end.kind === "cancelled" || deps.cancelled()) return null;
    if (run.end.kind === "failed") deps.turnFailed?.(run.end.error ?? "its run ended without an error message");
    const isSettled = run.end.kind === "settled";
    const toldHandoffs = handoffs.length === 0 ? {} : { handoffs: handoffs.map(({ key }) => key) };
    const toldSyncs = syncMessages.length === 0 ? {} : { syncs: syncMessages.length };
    const toldStuckTests = stuckTests.length === 0 ? {} : { stuckTests: stuckTests.map(stuckTestKey) };
    const messageIds = poolMessages.map(({ message }) => message.id);
    const toldPoolMessages = messageIds.length === 0 ? {} : { messages: messageIds };
    const answers = isForDisputeAlone ? 0 : untoldAnswerCount(events);
    const toldAnswers = answers === 0 ? {} : { answers };
    const standstill = turn.standstill ?? null;
    const toldStandstill = standstill === null ? {} : { standstill: standstill.since };
    const hasTold = !isEmpty || messageIds.length > 0 || answers > 0 || standstill !== null;
    if (isSettled && hasTold) await appendWaveEvent(fold.id, { kind: "told", count: messages.length, contracts: contractChanges.length, ...toldHandoffs, ...toldSyncs, ...toldStuckTests, ...toldPoolMessages, ...toldAnswers, ...toldStandstill });
    if (isSettled) await confirmTold(fold.id, messageIds, deps.log);
    return { entry: handedOverEntry(turn.kind, run), rulings: handedOverRulings(turn.kind, run), closing: recorded, edited: run.edited, isSettled };
  }, deps.signal);
}

/** Confirms the messages the log holds as told; a failure is only logged, as the next `waitingPoolMessages` confirms them. */
async function confirmTold(wave: string, ids: MessageId[], log: (text: string) => void): Promise<void> {
  if (ids.length === 0) return;
  try {
    await confirmMessages(orchestratorPost(wave), ids);
  } catch (error) {
    log(`confirming the messages of the turn: ${errorText(error)}`);
  }
}

/**
 * The brief a turn outside orchestrating opens with when its session has no thread yet: the session ran on a Pi process
 * of its own, so the thread that starts knows nothing of the wave.
 */
async function briefForNewThread(dir: string, sessionId: string): Promise<string[]> {
  if ((await sessionThread({ dir, id: sessionId })) !== null) return [];
  const brief = await ifMissing(readFile(join(dir, BRIEF_FILE), "utf8"), null);
  if (brief === null) return [];
  return ["Your brief, as your last orchestrating turn got it (the tasks may have moved on since):", "", brief, ""];
}

/** One orchestrating turn of the wave's orchestrator for the wave `fold`; `surroundings`: the index of the waves around it, null for a store without a plan record. Null when cut short. */
export async function runOrchestrator(fold: WaveFold & { plan: string }, surroundings: string | null, deps: TurnDeps, situation: OrchestratingSituation): Promise<OrchestratorRun | null> {
  const { dir } = orchestratorHome(fold.id);
  await mkdir(dir, { recursive: true });
  const briefFile = join(dir, BRIEF_FILE);
  const isGoalChanged = situation.before !== null && situation.before !== fold.goal;
  const opening = !isGoalChanged ? "A wave needs orchestrating" : `The goal of wave ${fold.tag} changed`;
  // The brief names the turn's folder, known once it is leased.
  const prompt = async (folder: string, map: MapContext) => {
    const brief = await orchestratingBrief(fold, folder, map.inputs.mapViews, surroundings, situation);
    await writeFile(briefFile, brief.text);
    return { text: `${opening}: its brief is in ${briefFile}, read it with the read tool.`, parts: brief.parts };
  };
  const run = await orchestratorTurn(fold, { kind: "orchestrate", reason: situation.reason, subject: "orchestrating", prompt }, deps);
  return run === null ? null : { closing: run.closing, edited: run.edited };
}

/**
 * The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`), `detail` what blocked it.
 * Answers the turn's closing (null: it ended without `orchestration_done`), null when cut short.
 */
export async function ruleOn(fold: WaveFold & { plan: string }, task: { id: string; key: string } | null, detail: string, deps: TurnDeps): Promise<{ closing: OrchestrationClosing | null } | null> {
  const isRejected = fold.reason === "rejected";
  const waveSubject = !isRejected ? `Wave ${fold.tag} had its suites fail before its merge` : `Wave ${fold.tag} was rejected after its fix tasks`;
  const howToRule = !isRejected && task === null
    ? "Read the output file the detail names and rule with waves.add of a fix task that names the failing tests. What you leave unruled goes to the supervisor."
    : "Rule with tasks.retry (another round, with your message), waves.add with replaces (a new task in place of the blocked one) or waves.add of a fix task. What you leave unruled goes to the supervisor.";
  const closing = `Then end the turn with ${ORCHESTRATION_DONE_TOOL}, restating its other fields in full for the code and the tasks as they stand after this ruling: the deviations, owner changes and breaking changes the wave's code does not contradict. Its decisions follow the rule below, this ruling's included.`;
  const subject = task === null ? waveSubject : `Task ${task.key} (${task.id}) of wave ${fold.tag} is blocked after its rounds`;
  const prompt = [
    `${subject}; rule on it:`,
    "",
    detail,
    "",
    howToRule,
    closing,
  ].join("\n");
  const waveReason = isRejected ? "wave_rejected" : "suites_failed";
  const wakeReason = task === null ? waveReason : "task_blocked";
  const run = await orchestratorTurn(fold, { kind: task === null ? "rule_on_rejection" : "rule_on_block", reason: wakeReason, subject: "ruling", prompt: async () => ({ text: prompt }) }, deps);
  return run === null ? null : { closing: run.closing };
}

/** What a turn on the disputed findings of `review` reads: `disputes` their texts with both sides' reasons. */
function disputePrompt(fold: WaveFold, review: WaveTaskReview | WaveFinalReview, disputes: string): string {
  const isOfTask = "key" in review;
  const reviewed = isOfTask ? `task ${review.key} of wave ${fold.tag}, round ${review.round}` : `wave ${fold.tag}, wave review round ${review.round}`;
  const code = isOfTask ? `The task's code is not in your folder yet: read it with tasks.diff and its key.` : "The code is in your folder.";
  const fixer = isOfTask ? "the task's coder" : "a fix task of the wave";
  return [
    `The review of ${reviewed}, is in dispute: findings were rejected with a reason, which the reviewer did not accept. Decide them:`,
    "",
    disputes,
    "",
    `Weigh both reasons against the code the finding cites. ${code}`,
    `- \`must_fix: true\`: the finding goes to ${fixer} with your reason and is not disputed again`,
    "- `must_fix: false`: it is closed for good, and no later review raises it again",
    `This turn is for the dispute alone: change nothing else. Then end it with ${RULE_ON_FINDINGS.name}, each finding by its id exactly once. Without your ruling the reviewer's rejection stands.`,
  ].join("\n");
}

/** The rulings a turn on `disputed` was accepted with whose runner died before it recorded them; null without any. */
async function rulingsOfDeadTurn(waveId: string, review: WaveTaskReview | WaveFinalReview, disputed: readonly string[]): Promise<FindingRuling[] | null> {
  const { events } = await readWave(waveId);
  const hasTurnBegun = events.some((event) => event.kind === "orchestrator_launch" && event.at >= review.at);
  if (!hasTurnBegun) return null;
  const { dir, sessionId } = orchestratorHome(waveId);
  const left = await readHandOver({ dir, id: sessionId }, RULE_ON_FINDINGS);
  if (left.kind !== "accepted") return null;
  const { rulings } = left.value;
  const isOnThese = findingIdFaults("rulings", rulings.map(({ finding }) => finding), disputed).length === 0;
  return isOnThese ? rulings : null;
}

/**
 * The orchestrator's turn on the disputed findings of `review` (`findingsToRuleOn`), and on nothing else. Answers its rulings,
 * none when it ended without an accepted hand-over; null when cut short.
 */
export async function ruleOnFindings(fold: WaveFold & { plan: string }, review: WaveTaskReview | WaveFinalReview, deps: TurnDeps): Promise<FindingRuling[] | null> {
  const findings = findingsToRuleOn(fold, review);
  const disputed = findings.map(({ id }) => id);
  const left = await rulingsOfDeadTurn(fold.id, review, disputed);
  if (left !== null) return left;
  const text = disputePrompt(fold, review, disputedText(findings, review));
  const run = await orchestratorTurn(fold, { kind: "rule_on_findings", reason: "finding_disputed", subject: "ruling", prompt: async () => ({ text }), disputed }, deps);
  return run === null ? null : run.rulings;
}

/** What a relay turn reads of its wave's standstill. */
function standstillLines({ reason, tasks, next, waiting }: Standstill): string[] {
  const waitingWaves = waiting.map(({ id, tag }) => `${tag} (${short(id)})`).join(", ");
  return [
    `The wave stands still: ${reason}. Nothing of it runs or can start and nobody was asked, so no handoff will come:`,
    `- Tasks it stands still on: ${tasks.join(", ")}`,
    `- What helps: ${next}`,
    `- Waves that wait for this one: ${waitingWaves || "(none)"}`,
    "Get it going in this turn, or ask your supervisor. You are not woken for this standstill again: left as it is, it goes to your supervisor.",
    "",
  ];
}

/**
 * The orchestrator's turn on the messages, contract changes, coders' handoffs, central branch syncs and repeated slow tests it was not told,
 * while its wave builds, or while an orchestrating turn waits for its own question or a conflict's task:
 * `wakeUp` says what woke it (`relayTurn`); it passes each change on to the coders it affects and acts on each handoff and sync. A closing it ends with is recorded as a
 * building wave's `orchestrated` event, `standstill` (why the wave stands still as the turn launches) as told, so the report reads the closing after the plan changed; else the orchestrating turn is still to come. True: ran to its end (told recorded);
 * false: its pi failed; null: cut short.
 */
export async function relayChanges(fold: WaveFold & { plan: string }, tasks: OrchestratingSituation["tasks"], wakeUp: WakeUp, deps: TurnDeps, standstill: Standstill | null = null): Promise<boolean | null> {
  const isBuilding = fold.stage === "building";
  const prompt = [
    `Wave ${fold.tag} ${isBuilding ? "builds" : "is not planned yet: that turn waits for the answer to your own open question or for the task that resolves a conflict"}; you are woken because ${wakeUp.because}. Its tasks:`,
    "",
    ...tasks.map((task) => `- ${task.key} (${task.state}): ${task.title}`),
    "",
    ...(standstill === null ? [] : standstillLines(standstill)),
    `Answer each question above with \`reply\` of ${MESSAGE_TOOL_NAME}; one that the code and the contracts do not settle goes to your supervisor first, by your rule on a coder's question.`,
    "Pass each change above on to the coders it affects: a message with what it means for their task, tasks.update for a task whose fields change, waves.add for work the wave lacks. Tell no coder a change that does not affect its task.",
    `Act on each handoff by your rule After each coder's handoff: continue, or change what is pending.`,
    `For each sync: its running coders get it from the factory; re-brief or re-plan the pending tasks it affects (tasks.update, a message, waves.add).`,
    `Call ${ORCHESTRATION_DONE_TOOL} at the end only when this turn changed the plan or whether it is complete: a closing may change plan_complete alone. Otherwise end the turn without it.`,
  ].join("\n");
  const run = await orchestratorTurn(fold, { kind: "relay", reason: wakeUp.reason, subject: "relaying", prompt: async () => ({ text: prompt }), standstill }, deps);
  if (run === null) return null;
  if (run.closing !== null && isBuilding) await appendWaveEvent(fold.id, { kind: "orchestrated", ...run.closing, goal: fold.goal as string });
  return run.isSettled;
}

/** The handoffs no turn of the wave's orchestrator was told yet, as a turn is told them; empty without any. */
async function untoldHandoffSection(waveId: string): Promise<string[]> {
  const { fold, events } = await readWave(waveId);
  const { handoffs } = await untoldItems(fold, events);
  const reports = await fittedHandoffs(waveId, handoffs);
  return sinceLastTurn({ messages: [], contractChanges: [], handoffs: reports, syncMessages: [], stuckTests: [], isEmpty: reports.length === 0 }, []);
}

/** The reports of the wave's final reviews, oldest first; empty without any. */
function reviewReportSection({ reviews }: WaveFold): string[] {
  const reports = reviews.flatMap(({ round, report }) => (report === undefined ? [] : [`### Round ${round}\n\n${report}\n`]));
  return reports.length === 0 ? [] : ["## Reports of the wave's reviews (oldest first)", "", ...reports];
}

/** What the orchestrator writes about its reviewed wave: `entry` "" when it gave no usable one, `summary` absent when it gave none. */
export type WaveTexts = { entry: string; summary?: string };

/** The question for the summary, and for the changelog entry when the repository `keepsChangelog`; `format`: the user's story format. */
function waveTextsQuestion(fold: WaveFold, keepsChangelog: boolean, format: string | null): string[] {
  const wanted = keepsChangelog ? "its changelog entry and a summary for the user" : "a summary of it for the user";
  const entryRequest = keepsChangelog ? ["The changelog entry goes into `entry`:", CHANGELOG_FORMAT] : ["`entry` stays empty: the repository keeps no changelog."];
  return [
    `Wave ${fold.tag} passed its review and is about to merge. Write ${wanted}, from what you know of the wave as it was built, the handoffs and the review reports; call no tool and change nothing.`,
    ...entryRequest,
    "",
    "The summary goes into `summary`. The user reads it once the wave merged and did not follow its work. Condense, in plain words:",
    "- what changed: what the user can see or do differently now",
    "- how to try it",
    "- numbers that matter, only measured ones",
    "- what is unfinished or stays open",
    "Leave out what does not apply.",
    ...(format === null ? [] : ["Write the summary in this story format:", format.trim()]),
  ];
}

/** The texts the orchestrator's answer to `waveTextsQuestion` gives. */
function waveTextsOf({ entry, summary = "" }: WaveChangelog, keepsChangelog: boolean): WaveTexts {
  const givenSummary = summary.trim();
  return { entry: keepsChangelog ? entryText(entry) : "", ...(givenSummary === "" ? {} : { summary: givenSummary }) };
}

/**
 * The changelog entry of the reviewed wave and its summary for the user, from what its orchestrator's session knows, the
 * reports of its reviews and the handoffs it was not told yet; null when cut short. Without `keepsChangelog` the summary alone.
 * It leaves nothing in the session, so its later turns pay nothing for it, unless the entry takes a turn: the summary never does.
 */
export async function writeChangelog(fold: WaveFold & { plan: string }, deps: TurnDeps, keepsChangelog = true): Promise<WaveTexts | null> {
  // Not marked told: the session keeps nothing of the question, so a later turn still has to be given them.
  const question = [...reviewReportSection(fold), ...(await untoldHandoffSection(fold.id)), ...waveTextsQuestion(fold, keepsChangelog, await storyFormat())].join("\n");
  const engine = await agentEngine(deps.log);
  const { dir, sessionId } = orchestratorHome(fold.id);
  const session = { dir, id: sessionId };
  const cutShort = new Promise<null>((resolve) => {
    if (deps.signal.aborted) resolve(null);
    deps.signal.addEventListener("abort", () => resolve(null), { once: true });
  });
  const hasThread = (await sessionThread(session)) !== null;
  const at = new Date().toISOString();
  const asked = await Promise.race([askThreadFor(engine, session, WAVE_CHANGELOG, question, deps.log), cutShort]);
  const isCutShort = deps.signal.aborted || deps.cancelled();
  const texts = isCutShort || asked === null ? null : waveTextsOf(asked, keepsChangelog);
  if (hasThread) {
    const outcome = texts === null ? "failed" : "settled";
    const hasGivenText = texts !== null && (texts.entry !== "" || texts.summary !== undefined);
    const usage = isCutShort ? null : await knownOrNull(usageOutsideSince(session, at), deps.log);
    await recordWakeUp(fold, { at, reason: "changelog", outcome: isCutShort ? "cut_short" : outcome, usage, acted: hasGivenText });
  }
  if (isCutShort) return null;
  if (texts !== null) return texts;
  if (!keepsChangelog) return { entry: "" };
  const prompt = [
    `Wave ${fold.tag} passed its review and is about to merge. Write its changelog entry, from what you know of the wave as it was built, and hand it over with ${WAVE_CHANGELOG.name}; call no other tool and change nothing:`,
    CHANGELOG_FORMAT,
  ].join("\n");
  const run = await orchestratorTurn(fold, { kind: "changelog", reason: "changelog", subject: "changelog", prompt: async () => ({ text: prompt }) }, deps);
  return run === null ? null : { entry: run.entry };
}
