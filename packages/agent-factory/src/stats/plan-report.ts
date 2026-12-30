/**
 * A plan's numbers per wave and task, and its agents' failed tool calls: `planFigures` collects them for the action
 * `plans.report` and for the document `run/report.md` of the plan's store, which `writePlanReport` rewrites from state.
 * It is written when a wave of the plan merges (the wave runner) and when the plan lands; `plans.report` writes nothing.
 * A new figure of both belongs into `planFigures`; `planReport` adds only what the action alone answers.
 * Both hold the plan's summary: the orchestrators' closings, migrations, decisions, frictions and open points, which the
 * lean landing card (`views/plan-card.ts`) only counts and points here for.
 * - Every cost and count derives in `metrics.ts` over the agents' runs (a final wave's from its kept record): dollars,
 *   unrounded, null when unknown; text formats them with `dollars`
 * - The map section counts deliveries, reads and writes of directories only; lines about files count nowhere
 * - Tool failures leave out probes (`isProbe` of `agents/session-figures.ts`), which are counted per role apart
 * - The supervisor's failures are those of the sessions that declared the plan or its waves: the factory home's log they
 *   come from holds those of every Pi session on the machine
 * - What the plan cost the machine is the `insights` answer (`insights.ts`) over the plan's own waves, agents and commands
 *   within its window; the machine samples are of everything that ran on it. A plan without such facts gets one line
 */
import { join } from "node:path";
import { readScouts, taskTimeline } from "../task/task-views.ts";
import { type AgentLaunch, type AgentRun, type CommandInsight, type Insights, type MachineInsight, type MachineUsage, MODEL_ROLES, type ModelRole, type PlanState, type PressurePoint, type Spread, type State, type SubjectUsage, type TaskAgents, type TaskRound, type TaskTime, type TestSelection, type Usage, type UsageSum, type WaveFinding, type WaveStage, type WaveTime } from "../answers.ts";
import { lookWave, type WaveLook } from "../wave/wave-views.ts";
import { isWavesAddCall } from "../wave/orchestrator-session.ts";
import { planView } from "../plan/plan-views.ts";
import { readColdResumes, recordColdResumes, type ColdResumeItem } from "./cold-resumes.ts";
import { insightsOf, insightWaveOf } from "./insights.ts";
import { BYTES_PER_GIB, lowestKnown, orUnknown, UNKNOWN, unmeasuredText } from "./insights-machine.ts";
import { planSpecifications } from "../plan/plan-store.ts";
import { planStageText } from "../detail-text.ts";
import { planStageFields, planWaves, servedSpecifications, specificationState } from "../views/plan-answer.ts";
import { planPoints, type Point } from "../plan/plan-points.ts";
import { waveFindings } from "../views/wave-answers.ts";
import { readMapUse, writeMapReport, type MapReport, type MapUseEntry } from "../agents/map-use.ts";
import { approvedAt, isApproved } from "../wave/finding-rulings.ts";
import { type OrchestrationClosing, orchestratorHome } from "../wave/orchestrator.ts";
import { CONTRACT_DIR, decisionsOfFact } from "../wave/contracts.ts";
import { waveContractName } from "../wave/contracts.ts";
import { withLock } from "../base/lock.ts";
import type { CardSection } from "../base/card.ts";
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { factoryHome } from "../base/home.ts";
import { readRunFacts, type RunFacts } from "../base/run-facts.ts";
import { readArchitectLog, type ArchitectEvent } from "../plan/architect.ts";
import type { Spent } from "../task/state.ts";
import { selectionText } from "../task/gates.ts";
import { facts, memoryStoreRoot } from "../base/store.ts";
import { AGENT_ROLES, FORMER_AGENT_ROLES, type RecordedAgentRole } from "../agents/agent-roles.ts";
import { readToolFailures, type ToolFailure } from "../agents/tool-failures.ts";
import { isProbe } from "../agents/session-figures.ts";
import { tasksWithIds } from "../task/tasks.ts";
import { addUsage, cacheHitRate, dollars, duration, errorText, FactoryError, kiloTokens, oneLine, plural, short, writeAtomic } from "../base/util.ts";
import type { WaveEvent, WaveFile } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { cost, known, runsUsage, sumAll, taskCost, unknownRuns } from "../agents/metrics.ts";

export type TaskReport = {
  key: string;
  /** `pending` before it started. */
  state: State | "pending";
  /** Its own run, its scouts' and its review records (`taskCost`); null: unknown. */
  cost: number | null;
  /** The coder's round; null for a task without a record (pending, or removed). */
  rounds: number | null;
  timeMs: Spent<State | "gates">["ms"];
  timeouts: number;
  flaky: string[];
  /** What its latest gate step that printed a selection line ran; null without one. */
  testSelection: TestSelection | null;
  agents: TaskAgents | null;
  /** From its last approving task review to its merge, ms; null for a task not merged or never approved. */
  approvalToMergeMs: number | null;
};

export type WaveReport = {
  id: string;
  tag: string;
  stage: WaveStage;
  /** Its orchestrator's run, every turn: output tokens and cost (null without a session) and its distinct launches. */
  orchestrator: { output: number | null; cost: number | null; launches: AgentLaunch[] };
  /** The distinct launches of its reviewer, task reviews and wave reviews by time. */
  reviewer: { launches: AgentLaunch[] };
  /** Every scout of the wave and of its tasks, oldest first: each is one launch. */
  scouts: { id: string; concern: string; agent: AgentLaunch }[];
  cost: number | null;
  timeMs: WaveTime;
  /** How many reviews of the whole wave ran, whatever their verdict. */
  reviews: number;
  rejections: { task: string | null; round: number; files: string[] }[];
  timeouts: number;
  flaky: string[];
  tasks: TaskReport[];
  /** From the wave's start to its first task, ms; null before a task started. */
  timeToFirstTaskMs: number | null;
  /** Its tasks' time `running` over the wall time from its first task to its first review (or now, or its end); null without a started task. */
  averageCodersRunning: number | null;
  /** The sum of its tasks' `approvalToMergeMs`; null when none has one. */
  approvalToMergeMs: number | null;
};

/** Each distinct launch (same tier, model and thinking) in order of first use. */
function distinctLaunches(launches: readonly AgentLaunch[]): AgentLaunch[] {
  const isSame = (first: AgentLaunch, second: AgentLaunch) => first.tier === second.tier && first.model === second.model && first.thinking === second.thinking;
  return launches.filter((launch, index) => launches.findIndex((earlier) => isSame(earlier, launch)) === index);
}

/** The `read` calls of the wave's orchestrator before its first `waves.add` (all without one), its brief left out; null without a session. */
function readsBeforeFirstTask(waveId: string, orchestrator: WaveLook["orchestrator"]): number | null {
  if (orchestrator === null) return null;
  const brief = join(orchestratorHome(waveId).dir, "brief.md");
  const calls = orchestrator.turns.flatMap((turn) => turn.calls);
  const firstTask = calls.findIndex(isWavesAddCall);
  const callsBefore = firstTask === -1 ? calls : calls.slice(0, firstTask);
  return callsBefore.filter((call) => call.name === "read" && call.arguments.path !== brief).length;
}

const millisBetween = (from: string, to: string) => Date.parse(to) - Date.parse(from);

/** The wave's start: its first `orchestrating` stage event, else when it began (a declared goal writes no such event). */
function waveStart(events: readonly WaveEvent[], began: string | null): string | null {
  const orchestrating = events.find((event) => event.kind === "stage" && event.stage === "orchestrating");
  return orchestrating?.at ?? began;
}

/** The average coders running, from `firstTask` to the first review (else `ended`, else now); null without a task or wall time. */
function averageCodersRunning(events: readonly WaveEvent[], ended: string | null, runningMs: readonly number[], firstTask: string | null): number | null {
  if (firstTask === null) return null;
  const reviewStart = events.find((event) => event.kind === "stage" && event.stage === "reviewing")?.at;
  const wallMs = millisBetween(firstTask, reviewStart ?? ended ?? new Date().toISOString());
  return wallMs > 0 ? runningMs.reduce((sum, ms) => sum + ms, 0) / wallMs : null;
}

/** The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's shared read. */
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[]): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null; look: WaveLook }> {
  const look = await lookWave(declaration.id, all);
  const { view, events, orchestrator, began, ended, taskLooks } = look;
  const taskStarts = events.flatMap((event) => (event.kind === "task" ? [event.at] : []));
  const firstTask = taskStarts.sort()[0] ?? null;
  const start = waveStart(events, began);
  const runs = fold.kept?.runs ?? look.runs;
  type Review = { round: number; verdict: string; findings: { file: string }[] };
  const cited = (review: Review, task: string | null) => ({ task, round: review.round, files: [...new Set(review.findings.map((finding) => finding.file))] });
  const rejectedTaskReviews = fold.taskReviews.filter((review) => review.verdict === "rejected").map((review) => cited(review, review.key));
  const rejectedWaveReviews = fold.reviews.filter((review) => review.verdict === "rejected").map((review) => cited(review, null));
  const tasks = view.tasks.map(({ key, state, taskId }): TaskReport => {
    const taskLook = taskLooks.get(key);
    const task = taskLook?.view;
    const approval = fold.taskReviews.findLast((review) => review.taskId === taskId && isApproved(review));
    const passedAt = (approval && approvedAt(approval))
      ?? fold.taskPasses.findLast((pass) => pass.taskId === taskId)?.at;
    const approvalToMergeMs = task?.state === "done" && task.at !== null && passedAt !== undefined ? millisBetween(passedAt, task.at) : null;
    const taskCostOf = (id: string) => taskCost(runs, fold.taskReviews.filter((review) => review.taskId === id), id);
    return { key, state, cost: taskId === null ? null : taskCostOf(taskId), rounds: task?.round ?? null, timeMs: taskLook?.spent ?? {}, timeouts: task?.timeouts?.length ?? 0, flaky: task?.flaky ?? [], testSelection: task?.testSelection ?? null, agents: task?.agents ?? null, approvalToMergeMs };
  });
  const approvalToMerge = tasks.flatMap((task) => (task.approvalToMergeMs === null ? [] : [task.approvalToMergeMs]));
  const orchestratorLaunches = events.flatMap((event) => (event.kind === "orchestrator_launch" ? [event.agent] : []));
  const reviews = [...fold.taskReviews, ...fold.reviews].sort((first, second) => first.at.localeCompare(second.at));
  const taskScoutReads = await Promise.all(fold.tasks.flatMap((task) => (task.started ? [readScouts({ kind: "task", id: task.id })] : [])));
  const scoutViews = [...(await readScouts({ kind: "wave", id: fold.id })), ...taskScoutReads.flat()].map((scout) => scout.view);
  scoutViews.sort((first, second) => first.createdAt.localeCompare(second.createdAt));
  const orchestratorRuns = runs.filter((run) => run.type === "orchestrator");
  const flaky = [...new Set([...view.gates.flatMap((gate) => gate.flaky ?? []), ...tasks.flatMap((task) => task.flaky)])];
  const report: WaveReport = {
    id: declaration.id,
    tag: declaration.tag,
    stage: view.stage,
    orchestrator: { output: runsUsage(orchestratorRuns)?.output ?? null, cost: cost(orchestratorRuns), launches: distinctLaunches(orchestratorLaunches) },
    reviewer: { launches: distinctLaunches(reviews.map((review) => review.agent)) },
    scouts: scoutViews.map(({ id, concern, agent }) => ({ id, concern, agent })),
    cost: cost(runs),
    timeMs: view.time,
    reviews: fold.reviews.length,
    rejections: [...rejectedTaskReviews, ...rejectedWaveReviews],
    timeouts: view.timeouts.length,
    flaky,
    tasks,
    timeToFirstTaskMs: start === null || firstTask === null ? null : millisBetween(start, firstTask),
    averageCodersRunning: averageCodersRunning(events, ended, [...taskLooks.values()].map((look) => look.spent.running ?? 0), firstTask),
    approvalToMergeMs: approvalToMerge.length === 0 ? null : approvalToMerge.reduce((sum, ms) => sum + ms, 0),
  };
  return { report, runs, window: { began, ended }, orchestratorReads: readsBeforeFirstTask(declaration.id, orchestrator), look };
}

/** When a wave ran: null before it started, `ended` null until it ends. */
export type WaveWindow = { began: string | null; ended: string | null };

type WaveFigures = { wave: WaveFile; findings: WaveFinding[] } & Awaited<ReturnType<typeof waveReport>>;

/** `failures` (oldest first) and `count` leave out probes, `probes` counts them. */
export type ToolFailureSummary = { role: string; count: number; probes: number; failures: ToolFailure[] }[];

const SUPERVISOR_ROLE = "supervisor";

/**
 * Per role with any, the plan's failed tool calls and probes: its agents' from the plan's log, the supervisor's from the factory
 * home's log: those of the sessions that declared the plan or a wave of it, while its waves ran (from the first start to the
 * last end, open while one has not ended).
 */
async function toolFailureSummary(plan: PlanState, waves: readonly WaveFigures[]): Promise<ToolFailureSummary> {
  const agentFailures = await readToolFailures(plan.plan);
  const declaringSessions = new Set([plan.origin, ...waves.map(({ wave }) => wave.declaration.origin)]);
  const windows = waves.map(({ window }) => window);
  const starts = windows.flatMap((window) => (window.began === null ? [] : [window.began])).sort();
  const isOpen = windows.some((window) => window.ended === null);
  const lastEnd = windows.map((window) => window.ended ?? "").sort().at(-1) ?? "";
  const isInPlanWindow = (at: string) => starts.length > 0 && at >= starts[0]! && (isOpen || at <= lastEnd);
  const isOfPlanSupervisor = ({ role, agent, at }: ToolFailure) => role === SUPERVISOR_ROLE && declaringSessions.has(agent) && isInPlanWindow(at);
  const supervisorFailures = (await readToolFailures(null)).filter(isOfPlanSupervisor);
  const entries = [...agentFailures, ...supervisorFailures];
  return [...AGENT_ROLES, ...FORMER_AGENT_ROLES, SUPERVISOR_ROLE].flatMap((role) => {
    const ofRole = entries.filter((entry) => entry.role === role);
    const failures = ofRole.filter((entry) => !isProbe(entry.tool, entry.error));
    const probes = ofRole.length - failures.length;
    return ofRole.length === 0 ? [] : [{ role, count: failures.length, probes, failures }];
  });
}

export function toolFailureText(summary: ToolFailureSummary): string {
  const roleText = ({ role, count, probes }: ToolFailureSummary[number]) => `${role} ${count}${probes === 0 ? "" : ` (${probes} probes)`}`;
  return summary.length === 0 ? "none" : summary.map(roleText).join(", ");
}

function toolFailureMarkdown(summary: ToolFailureSummary): string[] {
  const failureLine = (failure: ToolFailure) => {
    const action = failure.action === null ? "" : ` ${failure.action}`;
    return `- ${failure.role} ${failure.tool}${action} (${short(failure.agent)}): ${failure.error.split("\n")[0]}`;
  };
  const lines = summary.flatMap((entry) => entry.failures.map(failureLine));
  return lines.length === 0 ? [] : ["## Tool failures", "", ...lines, ""];
}

/** Per role, the cache share of all its agents' calls summed (`cacheHitRate`), null without one. */
function wholeSessionCache(runs: readonly AgentRun[]): Record<ModelRole, number | null> {
  const rate = (role: ModelRole) => cacheHitRate(runs.filter((run) => run.type === role).reduce<Usage | null>((sum, run) => addUsage(sum, run.usage), null));
  return Object.fromEntries(MODEL_ROLES.map((role) => [role, rate(role)])) as Record<ModelRole, number | null>;
}

export type ColdResumeSummary = { role: RecordedAgentRole; count: number; extraCost: number }[];

/** Per role with at least one cold resume, their count and extra cost in dollars, unrounded. */
function coldResumeSummary(items: readonly ColdResumeItem[]): ColdResumeSummary {
  return [...AGENT_ROLES, ...FORMER_AGENT_ROLES].flatMap((role) => {
    const ofRole = items.filter((item) => item.role === role);
    return ofRole.length === 0 ? [] : [{ role, count: ofRole.length, extraCost: ofRole.reduce((sum, item) => sum + item.extraCost, 0) }];
  });
}

/** Each role's cold resumes and their extra cost. */
export function coldResumeText(summary: ColdResumeSummary): string {
  return summary.length === 0 ? "none" : summary.map(({ role, count, extraCost }) => `${role} ${count} ${dollars(extraCost)}`).join(", ");
}

/** The map-use log of the plan, failing with the file it could not read. */
async function readPlanMapUse(store: string): Promise<MapUseEntry[]> {
  try {
    return await readMapUse(store);
  } catch (error) {
    throw new FactoryError("failed", `${join(memoryStoreRoot(), store, "run", "map-use.jsonl")} is unreadable: ${errorText(error)}`);
  }
}

const PATH_CHARACTER = /[A-Za-z0-9._/-]/;

/** Whether `text` holds `path` starting at a token boundary, so `src/pi/` does not cite `pi/`. */
function isNamedAt(text: string, path: string): boolean {
  for (let at = text.indexOf(path); at !== -1; at = text.indexOf(path, at + 1)) {
    if (at === 0 || !PATH_CHARACTER.test(text[at - 1]!)) return true;
  }
  return false;
}

/** Whether a map-use line counts for the map section: not a file view, nor a test directory, of which the map keeps no page. */
function isMapPageLine(use: MapUseEntry): boolean {
  return !("target" in use) || (use.target === "directory" && use.state !== null);
}

/** The plan's map section from its map-use log and its waves' decisions; undefined without any map-use line that counts (`isMapPageLine`). */
async function mapReport(store: string, waves: readonly { wave: WaveFile; orchestratorReads: number | null }[]): Promise<MapReport | undefined> {
  const uses = (await readPlanMapUse(store)).filter(isMapPageLine);
  if (uses.length === 0) return undefined;
  const outcomes = uses.flatMap((use) => (use.kind === "write" ? [use.outcome] : []));
  const pageUses = uses.flatMap((use) => (use.kind === "delivered" || use.kind === "read" ? [use] : []));
  const pagesDelivered = pageUses.filter((use) => use.kind === "delivered" && use.state !== "none");
  const decisions = (await Promise.all(waves.map(({ wave }) => waveDecisions(store, wave)))).flat();
  const pageDirectories = new Set(pageUses.map((use) => use.path).filter((directory) => directory !== ""));
  const isCited = (directory: string) => decisions.some((decision) => isNamedAt(decision, `${directory}/`));
  return {
    pagesDelivered: pagesDelivered.length,
    pagesCurrent: pagesDelivered.filter((use) => use.state === "current").length,
    confirms: outcomes.filter((outcome) => outcome === "confirm").length,
    replacements: outcomes.filter((outcome) => outcome === "replace").length,
    refusedWrites: outcomes.filter((outcome) => outcome === "refused").length,
    pagesCited: [...pageDirectories].filter(isCited).length,
    orchestratorReadsBeforeFirstTask: waves.flatMap(({ wave, orchestratorReads }) => (orchestratorReads === null ? [] : [{ wave: wave.declaration.tag, reads: orchestratorReads }])),
  };
}

/** What the plan cost the machine within `from` and `to`, and where the time of its started tasks went. */
export type PlanMachine = Insights["machine"] & { taskTimes: TaskTime[] };

type LookedWave = { wave: WaveFile; look: WaveLook };

/** The plan's machine figures from its first wave's start to its landing, or now; null when no work of its is recorded with a machine. */
async function planMachine(plan: PlanState, waves: readonly LookedWave[]): Promise<PlanMachine | null> {
  const now = new Date().toISOString();
  const from = waves.flatMap(({ look }) => (look.began === null ? [] : [look.began])).sort()[0];
  if (from === undefined) return null;
  const to = plan.stage === "landed" && plan.landed !== null ? plan.landed.at : now;
  const window = { from, to };
  const facts = planFacts(await readRunFacts("all", { samples: window }), plan.plan, waves, to);
  const hasMachineFacts = [...facts.launches, ...facts.commands].some(({ machine }) => machine !== undefined);
  if (!hasMachineFacts) return null;
  const insightWaves = await Promise.all(waves.map(({ wave, look }) => insightWaveOf(wave, look)));
  const { machine, taskTimes } = insightsOf({ scope: "all", waves: insightWaves, landings: [], at: now, facts, window, failures: null });
  return { ...machine, taskTimes };
}

/**
 * `facts` with the launches and commands of the plan alone, those of its waves and those of no wave that name it (its
 * architect, its scouts); and nothing from `to` on, which the task times would count.
 */
function planFacts(facts: RunFacts, store: string, waves: readonly LookedWave[], to: string): RunFacts {
  const waveIds = new Set(waves.map(({ wave }) => wave.declaration.id));
  const isOfPlan = (fact: { wave: string | null; plan: string | null }) => (fact.wave === null ? fact.plan === store : waveIds.has(fact.wave));
  const isEnded = ({ endedAt }: { endedAt: string }) => endedAt < to;
  return {
    ...facts,
    launches: facts.launches.filter((launch) => isOfPlan(launch) && launch.at < to),
    commands: facts.commands.filter((command) => isOfPlan(command) && isEnded(command)),
    gates: facts.gates.filter(isEnded),
    spans: facts.spans.filter(isEnded),
  };
}

/** What the action's answer and the document both show; `map` undefined without any map-use line. */
type PlanFigures = {
  waves: WaveFigures[];
  coldResumes: ColdResumeSummary;
  toolFailures: ToolFailureSummary;
  map: MapReport | undefined;
  points: { open: Point[]; closed: number };
  summary: CardSection[];
  machine: PlanMachine | null;
};

/** Collects the plan's figures from its state and its wave files, `waveFiles` being all of them; writes nothing. */
async function planFigures(plan: PlanState, waveFiles: readonly WaveFile[]): Promise<PlanFigures> {
  const store = plan.plan;
  const waves = await Promise.all(
    waveFiles.map(async (wave) => ({ wave, findings: await waveFindings(wave.declaration), ...(await waveReport(wave, waveFiles)) })),
  );
  const toolFailures = await toolFailureSummary(plan, waves);
  const points = await planPoints(store);
  const open = points.filter((point) => point.state === "open");
  return {
    waves,
    coldResumes: coldResumeSummary(await readColdResumes(store)),
    toolFailures,
    map: await mapReport(store, waves),
    points: { open, closed: points.length - open.length },
    summary: await planSummary(store, waves, toolFailures, open),
    machine: await planMachine(plan, waves),
  };
}

/** Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. */
export async function planReport(store: string) {
  const { plan, waves } = await planWaves("plans.report", store);
  const specifications = await planSpecifications(plan.plan);
  const questionsOf = async (taskId: string | null) => {
    const record = taskId === null ? undefined : (await tasksWithIds([taskId])).get(taskId);
    if (record === undefined) return 0;
    const { entries } = await taskTimeline(record, 0);
    return entries.filter((entry) => entry.kind === "question").length;
  };
  const figures = await planFigures(plan, waves);
  const waveReports = await Promise.all(
    figures.waves.map(async ({ wave, findings, report }) => {
      const taskIds = new Map(wave.fold.tasks.map((task) => [task.key, task.started ? task.id : null]));
      const tasks = await Promise.all(report.tasks.map(async (task) => ({ ...task, questions: await questionsOf(taskIds.get(task.key) ?? null) })));
      return { ...report, specifications: servedSpecifications(wave.fold.specifications, specifications), findings: findings.length, tasks };
    }),
  );
  const waveRuns = figures.waves.flatMap((wave) => wave.runs);
  // The plan's architect and scouts belong to no wave: counted once beside them.
  const planRuns = (await planView(plan.plan))?.agents ?? [];
  const runs = [...waveRuns, ...planRuns];
  const runsOfType = (agentRuns: readonly AgentRun[], type: AgentRun["type"]) => agentRuns.filter((run) => run.type === type);
  const launchesOf = (log: readonly ArchitectEvent[]) => distinctLaunches(log.flatMap((event) => (event.kind === "launch" ? [event.agent] : [])));
  return {
    plan: plan.plan,
    ...planStageFields(plan),
    cost: cost(runs),
    orchestrator: { cost: cost(runsOfType(waveRuns, "orchestrator")) },
    architect: { cost: cost(runsOfType(planRuns, "architect")), launches: launchesOf(await readArchitectLog(plan.plan)) },
    scouts: { cost: cost(runsOfType(planRuns, "scout")) },
    cache: wholeSessionCache(runs),
    coldResumes: figures.coldResumes,
    toolFailures: figures.toolFailures,
    specifications: specifications.map((specification) => ({ id: specification.id, title: specification.title, ...specificationState(specification, waveReports) })),
    waves: waveReports,
    points: figures.points,
    summary: figures.summary,
    ...(figures.map === undefined ? {} : { map: figures.map }),
    machine: figures.machine,
    unknown: unknownRuns(runs),
  };
}

const optionalDuration = (ms: number | null) => (ms === null ? "unknown" : duration(ms));

function waveReportMarkdown(wave: WaveReport): string[] {
  const launchText = (launch: AgentLaunch) => `${launch.tier} ${launch.model} thinking ${launch.thinking ?? "default"}`;
  const orchestrator = wave.orchestrator.launches.length === 0 ? "none" : `${wave.orchestrator.launches.map(launchText).join(", ")}, ${wave.orchestrator.output === null ? "?" : kiloTokens(wave.orchestrator.output)} output tokens, ${dollars(wave.orchestrator.cost)}`;
  const rejection = (rejected: WaveReport["rejections"][number]) => {
    const files = rejected.files.length === 0 ? "" : `: ${rejected.files.join(", ")}`;
    return `  - ${rejected.task ?? "the wave"}, round ${rejected.round}${files}`;
  };
  const taskLine = (task: TaskReport) => `- ${task.key}: ${task.state}${task.rounds === null ? "" : `, rounds ${task.rounds}`}${task.testSelection === null ? "" : `, tests ${selectionText(task.testSelection)}`}${task.approvalToMergeMs === null ? "" : `, approval to merge ${duration(task.approvalToMergeMs)}`}`;
  return [
    `## ${wave.tag} (${short(wave.id)}): ${wave.stage}`,
    "",
    `- orchestrator: ${orchestrator}`,
    `- cost: ${dollars(wave.cost)}`,
    `- reviews: ${wave.reviews}, rejections: ${wave.rejections.length}`,
    `- time to first task: ${optionalDuration(wave.timeToFirstTaskMs)}, average coders running: ${wave.averageCodersRunning?.toFixed(2) ?? "unknown"}, approval to merge: ${optionalDuration(wave.approvalToMergeMs)}`,
    ...wave.rejections.map(rejection),
    "",
    "### Tasks",
    "",
    ...wave.tasks.map(taskLine),
    "",
  ];
}

function mapMarkdown(map: MapReport | undefined): string[] {
  if (map === undefined) return [];
  const readLines = map.orchestratorReadsBeforeFirstTask.map(({ wave, reads }) => `  - ${wave}: ${reads}`);
  return [
    "## Map",
    "",
    `- pages delivered: ${map.pagesDelivered}, current: ${map.pagesCurrent}`,
    `- writes: ${map.confirms} confirms, ${map.replacements} replacements, ${map.refusedWrites} refused`,
    `- pages cited in decisions: ${map.pagesCited}`,
    `- orchestrator reads before its first task:${readLines.length === 0 ? " none" : ""}`,
    ...readLines,
    "",
  ];
}

// The machine section

/** The cell of a figure that does not apply: nothing ran it could be of. */
const NOTHING = "-";

const secondsText = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
/** Below a minute in seconds: `duration` would show it as 0m. */
const timeText = (ms: number) => (ms < 60_000 ? secondsText(ms) : duration(ms));
const memoryText = (bytes: number) => `${(bytes / BYTES_PER_GIB).toFixed(2)} GiB`;
const shareText = (share: number) => `${(share * 100).toFixed(1)}%`;
const spreadText = ({ median, p95 }: Spread, format: (value: number) => string) => `${orUnknown(median, format)} / ${orUnknown(p95, format)}`;
const cpuText = ({ cpuUserMs, cpuSystemMs }: Pick<MachineUsage, "cpuUserMs" | "cpuSystemMs">) => orUnknown(sumAll([cpuUserMs, cpuSystemMs]), secondsText);
const countWithUnmeasured = (count: number, unmeasured: number) => `${count}${unmeasuredText(unmeasured)}`;

/** A titled markdown table with its blank lines; nothing without a row. */
function markdownTable(title: string, columns: readonly string[], rows: readonly (readonly string[])[]): string[] {
  if (rows.length === 0) return [];
  const line = (cells: readonly string[]) => `| ${cells.map((cell) => oneLine(cell).replaceAll("|", "\\|")).join(" | ")} |`;
  return [title, "", line(columns), line(columns.map(() => "---")), ...rows.map(line), ""];
}

function machineMarkdown(machine: PlanMachine | null, waves: readonly WaveReport[]): string[] {
  if (machine === null) return ["## Machine", "", "- unknown: no machine facts are recorded for this plan", ""];
  const { from, to, machines, taskTimes } = machine;
  const tagOf = (wave: string | null) => waves.find(({ id }) => id === wave)?.tag ?? (wave === null ? "no wave" : short(wave));
  return ["## Machine", "", `- window: ${from} to ${to}`, "", ...machines.flatMap((one) => oneMachineMarkdown(one, tagOf)), ...taskTimesMarkdown(taskTimes, tagOf)];
}

function oneMachineMarkdown({ machine, commands, roles, tasks, waves, stalled, pressure, samples, recorderCpuMs }: MachineInsight, tagOf: (wave: string | null) => string): string[] {
  const shares = { cpuStalledShare: stalled.cpu, heavyCpuStalledShare: stalled.heavyCpu, agentsCpuStalledShare: stalled.agentsCpu, memoryStalledShare: stalled.memory };
  const lowestMemory = lowestKnown(pressure.map((point) => point.memoryAvailableBytes));
  return [
    `### ${machine ?? "Machine not recorded"}`,
    "",
    `- stalled: ${stalledText(shares)}`,
    `- worst span: ${worstSpanText(pressure)}`,
    `- lowest available memory: ${orUnknown(lowestMemory, memoryText)}`,
    `- sampler: ${orUnknown(recorderCpuMs, secondsText)} CPU over ${plural(samples, "sample")}`,
    "",
    ...markdownTable("Commands (cores used and core wait: median / 95th percentile)", ["use", "command", "runs", "runs per hour", "CPU", "cores used", "core wait", "peak memory", "peak processes"], commands.map(commandCells)),
    ...markdownTable("Agents by role", ["role", "launches", "CPU", "peak memory", "peak processes"], Object.entries(roles).map(([role, usage]) => [role, ...usageCells(usage)])),
    ...subjectTable("wave", waves.map((usage) => ({ name: tagOf(usage.wave), usage }))),
    ...subjectTable("task", tasks.map((usage) => ({ name: `${tagOf(usage.wave)} ${usage.key ?? short(usage.task)}`, usage }))),
  ];
}

type StalledShares = Pick<PressurePoint, "cpuStalledShare" | "heavyCpuStalledShare" | "agentsCpuStalledShare" | "memoryStalledShare">;

function stalledText(shares: StalledShares): string {
  return `machine ${orUnknown(shares.cpuStalledShare, shareText)}, heavy commands ${orUnknown(shares.heavyCpuStalledShare, shareText)}, agents ${orUnknown(shares.agentsCpuStalledShare, shareText)}, for memory ${orUnknown(shares.memoryStalledShare, shareText)}`;
}

/** The span in which the machine stalled most, for a core or for memory. */
function worstSpanText(pressure: readonly PressurePoint[]): string {
  const stalledShare = (point: PressurePoint) => Math.max(...known([point.cpuStalledShare, point.memoryStalledShare]));
  const measured = pressure.filter((point) => point.cpuStalledShare !== null || point.memoryStalledShare !== null);
  const worst = measured.toSorted((first, second) => stalledShare(second) - stalledShare(first))[0];
  if (worst === undefined) return UNKNOWN;
  return `from ${worst.at}: ${stalledText(worst)}; ${orUnknown(worst.agentsRunning, String)} agents and ${orUnknown(worst.heavyCommands, String)} heavy commands at most`;
}

function commandCells(command: CommandInsight): string[] {
  return [
    command.use ?? UNKNOWN,
    command.command,
    countWithUnmeasured(command.runs, command.unmeasured),
    orUnknown(command.runsPerHour, (runs) => runs.toFixed(2)),
    cpuText(command),
    spreadText(command.coresUsed, (cores) => cores.toFixed(2)),
    spreadText(command.coreWaitMs, secondsText),
    orUnknown(command.memoryPeakBytes, memoryText),
    orUnknown(command.pidsPeak, String),
  ];
}

function subjectTable(subject: "wave" | "task", rows: readonly { name: string; usage: SubjectUsage }[]): string[] {
  const columns = [subject, "launches", "agent CPU", "agent peak memory", "agent peak processes", "commands", "command CPU", "command peak memory", "command peak processes"];
  return markdownTable(`By ${subject}`, columns, rows.map(({ name, usage }) => [name, ...usageCells(usage.agents), ...usageCells(usage.commands)]));
}

function usageCells({ count, unmeasured, usage }: UsageSum): string[] {
  if (count === 0) return ["0", NOTHING, NOTHING, NOTHING];
  return [countWithUnmeasured(count, unmeasured), cpuText(usage), orUnknown(usage.memoryPeakBytes, memoryText), orUnknown(usage.pidsPeak, String)];
}

function taskTimesMarkdown(taskTimes: readonly TaskTime[], tagOf: (wave: string | null) => string): string[] {
  if (taskTimes.length === 0) return [];
  const nameOf = (time: TaskTime) => `${tagOf(time.wave)} ${time.key}`;
  const timeCells = (time: TaskTime) => [time.queuedMs, time.modelMs, time.toolsMs, time.testsMs, time.reviewMs].map((ms) => orUnknown(ms, timeText));
  return [
    "### Task times",
    "",
    ...markdownTable("Where each task's time went", ["task", "queued", "model calls", "tools", "tests", "review"], taskTimes.map((time) => [nameOf(time), ...timeCells(time)])),
    "Rounds",
    "",
    ...taskTimes.flatMap((time) => [`- ${nameOf(time)}: ${roundsText(time)}`, ...time.rounds.map((round) => `  - ${roundText(round)}`)]),
    "",
  ];
}

const roundCpuText = ({ agentCpuMs, commandCpuMs }: Pick<TaskRound, "agentCpuMs" | "commandCpuMs">) => `agent CPU ${orUnknown(agentCpuMs, secondsText)}, command CPU ${orUnknown(commandCpuMs, secondsText)}`;
const costText = (cost: number | null) => `cost ${orUnknown(cost, dollars)}`;

function roundsText({ rounds, discarded }: TaskTime): string {
  if (rounds.length === 0) return `rounds ${UNKNOWN}`;
  const discardedText = discarded.rounds === 0 ? "none discarded" : `${discarded.rounds} discarded (${roundCpuText(discarded)}, ${costText(discarded.cost)})`;
  return `${plural(rounds.length, "round")}, ${discardedText}`;
}

function roundText(round: TaskRound): string {
  return `round ${round.round}, ${round.cause}: ${roundCpuText(round)}${round.discarded ? `, discarded, ${costText(round.cost)}` : ""}`;
}

/** The plan's report document: its stage, minors waves, cold resumes, tool failures, summary, map and machine use, per wave its orchestrator, cost, review outcome and tasks. */
function planReportMarkdown(plan: PlanState, { waves, coldResumes, toolFailures, summary, map, machine }: PlanFigures): string {
  const reports = waves.map((wave) => wave.report);
  const minorsWaves = plan.minorsWaves.length === 0 ? "none" : plan.minorsWaves.map(short).join(", ");
  const header = [
    `# Report of plan ${plan.plan}`,
    "",
    `- stage: ${planStageText(plan)}`,
    `- minors waves: ${minorsWaves}`,
    `- cold resumes: ${coldResumeText(coldResumes)}`,
    `- tool failures: ${toolFailureText(toolFailures)}`,
    "",
  ];
  return [...header, ...toolFailureMarkdown(toolFailures), ...summaryMarkdown(summary), ...mapMarkdown(map), ...machineMarkdown(machine, reports), ...reports.flatMap(waveReportMarkdown)].join("\n").trimEnd() + "\n";
}

/** Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan. */
export async function writePlanReport(store: string): Promise<void> {
  const plan = await readPlanState(store);
  if (plan === null) return;
  const lock = join(factoryHome(), "locks", `${encodeURIComponent(store)}.report`);
  await withLock(lock, `the report of ${store} is being written`, Infinity, async () => {
    const planWaveFiles = await listWaves({ plan: store });
    await recordColdResumes(store, planWaveFiles);
    const figures = await planFigures(plan, planWaveFiles);
    if (figures.map !== undefined) await writeMapReport(store, figures.map);
    await writeAtomic(join(memoryStoreRoot(), store, "run", "report.md"), planReportMarkdown(plan, figures));
  });
}

type OrchestratorClosing = Pick<OrchestrationClosing, "deviations" | "owner_changes" | "breaking" | "limits" | "follow_ups">;

/** The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. */
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing {
  const closing = wave.events.findLast((event) => event.kind === "orchestrated");
  if (closing?.kind !== "orchestrated") return { deviations: [], owner_changes: [], breaking: [], limits: [], follow_ups: [] };
  return { deviations: closing.deviations ?? [], owner_changes: closing.owner_changes ?? [], breaking: closing.breaking ?? [], limits: closing.limits ?? [], follow_ups: closing.follow_ups ?? [] };
}

/** The deploy line of each migration script the wave's merge added; a failed git call is a line of its own. */
async function migrationLines(wave: WaveFile): Promise<string[]> {
  const merge = wave.fold.merge;
  if (merge === null) return [];
  try {
    const added = await git(runCommand, wave.declaration.repo, ["diff", "--name-only", "--diff-filter=A", merge.from, merge.to, "--", "scripts/migrate-*.ts"]);
    return added.split("\n").filter(Boolean).map((path) => `run once at deploy: bun ${path}`);
  } catch (error) {
    return [`migrations: not known (${errorText(error)})`];
  }
}

/** `<name> <count>, ...` per distinct name in order of first appearance. */
function countText(names: readonly string[]): string {
  return [...new Set(names)].map((name) => `${name} ${names.filter((other) => other === name).length}`).join(", ");
}

function pointItem(point: Point): string {
  const place = point.file === null ? "" : ` (${point.file}${point.line === null ? "" : `:${point.line}`})`;
  return `${point.kind}: ${point.text}${place}`;
}

/**
 * The plan's closing summary, each section only with items: the orchestrators' closings, migrations, each distinct
 * decision once (also one that several waves or facts of an earlier release state), frictions and open points.
 */
async function planSummary(store: string, waveFigures: readonly WaveFigures[], toolFailures: ToolFailureSummary, openPoints: readonly Point[]): Promise<CardSection[]> {
  const waves = waveFigures.map(({ wave }) => wave);
  const closings = waves.map(orchestratorClosing);
  const migrations = (await Promise.all(waves.map(migrationLines))).flat();
  const decisions = (await Promise.all(waves.map((wave) => waveDecisions(store, wave)))).flat();
  const findings = waveFigures.flatMap((figures) => figures.findings);
  const findingFriction = findings.length === 0 ? [] : [`findings: ${countText(findings.map((finding) => finding.category))}`];
  const toolFriction = toolFailures.length === 0 ? [] : [`tool failures: ${toolFailureText(toolFailures)}`];
  const sections: CardSection[] = [
    { title: "deviations", items: closings.flatMap((closing) => closing.deviations) },
    { title: "owner changes", items: closings.flatMap((closing) => closing.owner_changes) },
    { title: "breaking changes", items: closings.flatMap((closing) => closing.breaking) },
    { title: "limits", items: closings.flatMap((closing) => closing.limits) },
    { title: "migrations", items: migrations },
    { title: "follow-ups", items: closings.flatMap((closing) => closing.follow_ups) },
    { title: "decisions", items: [...new Set(decisions)] },
    { title: "frictions", items: [...findingFriction, ...toolFriction] },
    { title: "open points", items: openPoints.map(pointItem) },
  ];
  return sections.filter((section) => section.items.length > 0);
}

function summaryMarkdown(summary: readonly CardSection[]): string[] {
  return summary.flatMap((section) => [`## ${section.title[0]!.toUpperCase()}${section.title.slice(1)}`, "", ...section.items.map((item) => `- ${item.replaceAll("\n", "\n  ")}`), ""]);
}

/** The decisions of the wave's own contract, every `decisions` fact of it. */
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]> {
  const decisionFacts = await facts(store, `${CONTRACT_DIR}/${waveContractName(wave.declaration.tag)}/decisions`);
  return decisionFacts.flatMap((fact) => decisionsOfFact(fact.text));
}

