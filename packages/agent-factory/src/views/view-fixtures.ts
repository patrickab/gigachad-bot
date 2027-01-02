/**
 * Fixture views for the tests of the agent view and the cards: one full view per action, as `callAction` answers it.
 * - `answerSamples` builds the published samples of `answers.ts`, most through the factory's own pure functions; the
 *   samples of workspaces, `figures.export` and `reviews.*` are typed by hand. `scripts/answer-samples.ts` writes them to `answer-samples.ts`, so a change here needs that script run again
 * - `noticeSamples` builds the published notices through the factory's own notice builders, for readers that parse their text
 * - `regeneratedShapes` keeps `answer-shapes.json`, the samples' key paths, from losing a break unless its version was raised
 * - Every sample is deterministic (fixed ids and clock) and JSON-safe
 * - `sessionTree` alone reads the state files of the test that calls it
 */
import type { Finding } from "agent-definitions/contracts";
import type { Item } from "memory-store";
import { answeredFinding } from "../task/findings.ts";
import { minorFindings } from "../task/state.ts";
import type { TaskView } from "../answers.ts";
import { ANSWER_VERSIONS, WORKSPACE_ACTIONS, type CoderTime, type CommandFact, type MachineSample, type WaveTable, type WaveTableRow, type AgentType, type Insights, type SessionFigures, type StandstillFigure, type AgentRow, type ArchitectView, type BrainstormAnswer, type BrainstormDetails, type BrainstormLook, type BrainstormSlimAnswer, type PlanAnswer, type PlanSpecification, type PlanState, type PlanView, type WavesListAnswer, type WaveView, type WorkNode, type WorkspacesListAnswer, type WorkspaceView, type FiguresExport, type ReviewFindingsExport, type ReviewTextsExport } from "../answers.ts";
import type { EndedFold, WaveFile } from "../wave/wave-record.ts";
import type { CardTone } from "../base/card.ts";
import { foldedNotices, peerNotices, pendingNotices, type NamespaceNotices } from "../notify/notify.ts";
import type { ProofView } from "../central-worktree/central.ts";
import type { PlanStanding } from "../plan/plan-standing.ts";
import { brainstormGraph, type GraphAgentInput, type GraphTaskInput } from "../plan/brainstorm-graph.ts";
import { workGraph } from "../plan/work-graph.ts";
import { unheld } from "../wave-graph/waiting.ts";
import { listReadableWaves, planNameOf } from "../wave/wave-store.ts";
import { lookWave } from "../wave/wave-views.ts";
import { planDetails, slimAnswer } from "./brainstorm-settled.ts";
import { planStageFields, specificationState } from "./plan-answer.ts";
import { insightsOf, type InsightWave } from "../stats/insights.ts";
import type { ToolFailure } from "../agents/tool-failures.ts";
import type { AgentReading, LaunchFact, RunFacts } from "../base/run-facts.ts";
import { noticeInputs, treeInput } from "./tree-input.ts";
import { agentTable, factoryTree, LISTED_WINDOW, sessionUnknown, type FactoryTree, type TreeInput, type TreeWave } from "./view-rows.ts";

export const TASK_ID = "4ae7325b-1111-4222-8333-944445555666";
export const WAVE_ID = "3f2a91c0-aaaa-4bbb-8ccc-dddddddddddd";
export const SESSION = "0197c0de-5555-7666-8777-888899990000";
/** A kept wave's table without agents, for fixtures whose readers ignore it. */
export const EMPTY_TABLE: WaveTable = { wave: WAVE_ID, tag: "factory/w1", plan: "", at: "2025-01-02T10:30:00.000Z", rows: [], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "" };

export function task(over: Partial<TaskView> = {}): TaskView {
  return {
    id: TASK_ID,
    role: "coder",
    repo: "/home/me/git/app",
    branch: "feat-x",
    title: "feat(waves): declare a wave",
    createdAt: "2025-01-02T10:07:16.000Z",
    tag: "factory/w1",
    plan: "agent-factory/waves",
    wave: null,
    contextHandles: { coder: `coder:${TASK_ID}`, reviewer: null },
    origin: null,
    sessionId: SESSION,
    sessionPath: `/home/me/.pi/agent/sessions/${SESSION}.jsonl`,
    state: "running",
    round: 1,
    reason: "start",
    at: "2025-01-02T10:09:00.000Z",
    question: null,
    running: true,
    interrupted: false,
    settings: { branch: "master", maxRounds: 3 },
    agents: { coder: { tier: "big", model: "anthropic/opus", thinking: null } },
    rounds: [],
    usage: { input: 1200, output: 300, cacheRead: 0, cacheWrite: 0, cost: 2.1 },
    lastMessage: null,
    context: null,
    failure: null,
    review: null,
    merged: null,
    minors: [],
    notes: [],
    flaky: [],
    silentSince: null,
    actions: ["tasks.cancel", "tasks.message"],
    ...over,
  };
}

type WaveTask = WaveView["tasks"][number];
export const waveTask = (key: string, state: WaveTask["state"], after: string[] = [], id = `${key.padEnd(8, "0").slice(0, 8)}-1111-4222-8333-944445555666`): WaveTask => ({
  key,
  title: `the ${key}`,
  after,
  stackedOn: [],
  model: "big",
  role: "coder",
  taskId: state === "pending" ? null : id,
  sessionId: state === "pending" ? null : SESSION,
  state,
  interrupted: false,
  usage: state === "pending" ? null : { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 1 },
  context: null,
  time: state === "pending" ? 0 : 480_000,
  id,
  merged: null,
});

export function wave(over: Partial<WaveView> = {}): WaveView {
  return {
    id: WAVE_ID,
    repo: "/home/me/git/app",
    tag: "factory/w1",
    plan: null,
    title: "the wave mechanism",
    request: "Review the wave mechanism as a whole: SECRET-REQUEST",
    branch: "master-factory-w1",
    after: [],
    target: "master",
    origin: SESSION,
    createdAt: "2025-01-02T10:00:00.000Z",
    stage: "building",
    stages: ["building"],
    stackedOn: [],
    scouts: [],
    reason: null,
    detail: null,
    running: true,
    interrupted: false,
    standstill: null,
    stuck: false,
    unreachable: [],
    attention: false,
    tasks: [waveTask("record", "done"), waveTask("actions", "running", ["record"]), waveTask("docs", "pending", ["actions"])],
    counts: { total: 3, done: 1 },
    reviews: [],
    gates: [],
    merge: null,
    points: null,
    minors: [],
    notes: [],
    updates: [],
    usage: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, cost: 18.4 },
    time: { coding: 2_460_000, gates: 360_000, review: 0, merge: 0, waiting: 0, total: 2_700_000 },
    timeouts: [],
    silentSince: null,
    actions: ["waves.add", "waves.cancel"],
    ...over,
  };
}

const FOLD_TASK_ID = `record00-1111-4222-8333-944445555666`;

/** An ended wave as its fold keeps it: merged at `spent.since`, with its kept record of one done task and its coder. */
export function waveFold(over: Partial<EndedFold> = {}): EndedFold {
  return {
    id: WAVE_ID,
    repo: "/home/me/git/app",
    tag: "factory/w1",
    plan: null,
    title: "feat(waves): the wave mechanism",
    branch: "master-factory-w1",
    target: "master",
    base: "0ab12cd",
    isBuilt: true,
    origin: SESSION,
    createdAt: "2025-01-02T10:00:00.000Z",
    overrides: {},
    after: [],
    started: true,
    stage: "merged",
    reason: null,
    detail: null,
    tasks: [],
    reviews: [],
    gates: [],
    merge: null,
    points: null,
    updates: [],
    conflicts: [],
    taskReviews: [],
    taskPasses: [],
    fixes: 0,
    minorsTasks: [],
    orchestration: null,
    reviewBegan: true,
    gatedCommit: null,
    mergeHold: { ms: 0, since: null },
    spent: { since: "2025-01-02T10:30:00.000Z", ms: {} },
    timeouts: [],
    kept: {
      runs: [{ id: `coder:${FOLD_TASK_ID}`, type: "coder", origin: SESSION, plan: null, wave: WAVE_ID, task: FOLD_TASK_ID, started: "2025-01-02T10:01:00.000Z", time: 1_800_000, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 1 }, firstTurn: null, active: false }],
      tasks: [{ key: "record", id: FOLD_TASK_ID, role: "coder", state: "done", time: 1_200_000 }],
      began: "2025-01-02T10:00:00.000Z",
      ended: "2025-01-02T10:30:00.000Z",
      table: EMPTY_TABLE,
    },
    ...over,
  };
}

export const review = (verdict: "approved" | "rejected" | "failed", findings: WaveView["reviews"][number]["findings"] = []): WaveView["reviews"][number] => ({
  round: 2,
  at: "2025-01-02T11:00:00.000Z",
  sessionId: SESSION,
  agent: { tier: "big", model: "openai/gpt", thinking: null },
  verdict,
  status: verdict === "failed" ? "malformed" : "ok",
  findings,
  usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.9 },
  wallMs: 360_000,
});

const REVIEW_FINDINGS: Finding[] = [
  { id: "5e0f7a21", severity: "high", file: "src/wave/wave-runner.ts", line: 309, claim: "A wave whose tasks can never start\nstays building forever.", failing_scenario: "Its only task waits for a cancelled one.", fix: "Block the wave." },
  { id: "c41b9d08", severity: "medium", file: "src/task/tasks.ts", line: null, claim: "tasks.start can put a task onto a wave's central branch.", failing_scenario: null, fix: "Refuse that branch." },
];
export const FINDINGS = REVIEW_FINDINGS.map(answeredFinding);

const PROOF_ID = "9c1d2e3f-aaaa-4bbb-8ccc-dddddddddddd";

export function proof(over: Partial<ProofView> = {}): ProofView {
  return {
    id: PROOF_ID,
    repo: "/home/me/git/app",
    branch: "master",
    commit: "0ab12cd0ab12cd0ab12cd0ab12cd0ab12cd0ab12",
    origin: SESSION,
    createdAt: "2025-01-02T10:00:00.000Z",
    state: "failing",
    steps: [
      { command: "bun run types", passed: true, wallMs: 4000, flaky: [] },
      { command: "bun test", passed: false, wallMs: 60_000, flaky: [] },
    ],
    flaky: [],
    failing: { step: "bun test", cause: "gate", tail: "(fail) the wave merges\n1 fail", log: "/home/me/.pi/agent/factory/proofs/x.failing.log" },
    endedAt: "2025-01-02T10:01:00.000Z",
    running: false,
    interrupted: false,
    ...over,
  };
}

export const PLAN = "agent-factory/waves";
export const NOW = "2025-01-02T11:00:00.000Z";

export function agent(over: Partial<AgentRow> & Pick<AgentRow, "id" | "type">): AgentRow {
  return {
    origin: SESSION,
    plan: null,
    wave: WAVE_ID,
    task: null,
    started: "2025-01-02T10:01:00.000Z",
    time: 60_000,
    agent: { tier: "big", model: "test/big", thinking: null },
    tag: "factory/w1",
    usage: { input: 100, output: 2000, cacheRead: 300, cacheWrite: 0, cost: 1.5 },
    sessionIds: [`session-${over.id}`],
    context: 4000,
    cacheHit: 0.75,
    firstTurn: null,
    status: "idle",
    active: false,
    name: over.type,
    description: "idle",
    ...over,
  };
}

/** A wave's look as the tree reads it: the default wave with an agent of each type (orchestrator, reviewer, a coder per started task, a scout). */
export function waveLook(over: Partial<TreeWave> = {}): TreeWave {
  const view = over.view ?? wave();
  const coders = view.tasks.filter((row) => row.state !== "pending").map((row) => agent({ id: `coder:${row.id}`, type: "coder", wave: view.id, task: row.id, tag: view.tag, status: row.state, active: row.state === "running", name: row.key, description: row.title }));
  const place = { wave: view.id, tag: view.tag };
  const agents = over.agents ?? [
    agent({ id: `orchestrator:${view.id}`, type: "orchestrator", ...place, started: view.createdAt, status: "orchestrating", active: true, description: "orchestrating" }),
    agent({ id: `reviewer:${view.id}`, type: "reviewer", ...place }),
    ...coders,
    agent({ id: "scout:5c0a1234-0000-4000-8000-000000000001", type: "scout", ...place, status: "running", active: true, description: "how a.txt is made" }),
  ];
  return {
    view,
    agents,
    runs: agents,
    unknown: [],
    began: view.createdAt,
    ended: null,
    ...over,
  };
}

/** A plan whose architect's one turn ended done; `usage` holds the architect's cost. */
export function planView(over: Partial<PlanView> = {}): PlanView {
  const at = "2025-01-02T09:50:00.000Z";
  const usage = { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, cost: 1.5 };
  const architect: ArchitectView = { agent: { tier: "big", model: "test/big", thinking: null }, usage, context: 9000, firstTurn: null, time: 300_000, turns: [{ id: "turn-1", at, origin: SESSION, state: "done", error: null, specifications: [], proposals: ["Split specification-2 of plan views"], goalConflicts: [{ goals: ["specification-1", "specification-2"], conflict: "Both own the parser" }] }] };
  return {
    plan: PLAN,
    architect,
    usage,
    agents: [agent({ id: `architect:${PLAN}`, type: "architect", origin: null, plan: PLAN, wave: null, tag: null, started: at, time: 300_000, status: "done", description: "done", usage })],
    ...over,
  };
}

const LISTED = [waveLook({ view: wave({ plan: PLAN }) }), waveLook({ view: wave({ id: "77b0c2e1-0000-4000-8000-000000000000", tag: "factory/w0", stage: "merged" }), agents: [], ended: "2025-01-02T10:30:00.000Z" })];

/** A wave that stands still, in the wave list alone: the tree and the plan of the samples hold waves that go on or ended. */
const STANDING_WAVE = wave({
  id: "5c1d7e42-0000-4000-8000-000000000000",
  tag: "factory/w2",
  tasks: [waveTask("record", "blocked"), waveTask("docs", "pending", ["record"])],
  counts: { total: 2, done: 0 },
  standstill: { cause: "task_blocked", tasks: ["record"], since: "2025-01-02T10:20:00.000Z", reason: "task record is blocked (gates)", next: "tasks.retry, tasks.cancel, or waves.add with a task that replaces it", waiting: [{ id: "8e90ab13-0000-4000-8000-000000000000", tag: "factory/w3" }] },
  stuck: true,
  attention: true,
});

const PLAN_NAME = planNameOf(PLAN);
const LISTED_INPUT: TreeInput = { waves: LISTED, plans: [planView()], maps: {}, planIdentities: { [PLAN]: { key: PLAN, name: PLAN_NAME } }, others: [], ended: [], unknown: [], brainstorm: null, workspaces: [], window: LISTED_WINDOW, at: NOW };
const SPECIFICATION: PlanSpecification = {
  id: "specification-1",
  title: "feat(waves): declare a wave",
  repo: "/home/me/git/app",
  today: ["Every task merges on its own."],
  requirements: ["A wave's tasks merge once, reviewed together."],
  constraints: ["No second way onto a branch."],
  from: ["decision-1"],
};

const brainstormLog = (...fields: ({ id: string } & Record<string, unknown>)[]) => ({
  seq: fields.length,
  items: fields.map((field, index) => ({ seq: index + 1, at: "2025-01-02T09:00:00.000Z", by: "user", priority: 0, from: [], ...field }) as Item),
});

const WAITING_PLAN_NAME = "wave-graph";
const WAITING_REASON = "it draws the waves";

/**
 * A brainstorm whose idea leads by a question and its decision to the approved plan of `PLAN` and its one
 * specification, and to a second approved plan whose specification links to that one. Its record keeps the link line of
 * an earlier release, as a plan's answered `after` lines stay part of the shape.
 */
function brainstormLook(): BrainstormLook {
  const { repo, ...specification } = SPECIFICATION;
  const logs = {
    idea: brainstormLog({ id: "idea-1", title: "waves", text: "Tasks that belong together merge together.", parked: "no" }),
    question: brainstormLog({ id: "question-1", title: "Who merges a wave?", text: "Each task, or the wave once?", from: ["idea-1"] }),
    decision: brainstormLog({ id: "decision-1", title: "The wave merges once", text: "One review and one merge per wave.", from: ["question-1"] }),
    plan: brainstormLog({ id: "plan-1", plan_name: PLAN_NAME, approved: "yes", architect: "no", factory_plans: [PLAN], from: ["decision-1"], after: [], parked: "no" }, { id: "plan-2", plan_name: WAITING_PLAN_NAME, approved: "yes", architect: "no", factory_plans: [], after: [`plan-1: ${WAITING_REASON}`], from: ["decision-1"] }),
    specification: brainstormLog(
      { ...specification, plan_name: PLAN_NAME, repo: "", estimate: "two days", after: [] },
      { ...specification, id: "specification-2", title: "feat(waves): draw the waves", plan_name: WAITING_PLAN_NAME, repo: "", estimate: "one day", after: [`${SPECIFICATION.id}: ${WAITING_REASON}`] },
    ),
    point: brainstormLog(),
    feedback: brainstormLog(),
  };
  return { repo, store: "app/brainstorm", logs };
}

/** The standing of the plan of `PLAN`, alike in `brainstorm.get` and `plans.get`. */
const RUNNING_STANDING: PlanAnswer["standing"] = { state: "running", why: null, after: [] };

/** The building wave with its tasks and the plan that waits for its plan. The wave's timeline: its done task merged, an agent's last fact a minute after it started, the cache split shown. */
function brainstormSample(look: BrainstormLook): BrainstormAnswer {
  const [building] = LISTED;
  const taskInput = ({ id, title, state }: WaveTask): GraphTaskInput => {
    if (state === "pending") return { id, title, state, span: null };
    const span = { start: "2025-01-02T10:01:00.000Z", end: state === "done" ? "2025-01-02T10:21:00.000Z" : null };
    return state === "done" ? { id, title, state, span, commit: { hash: "0ab12cd", title } } : { id, title, state, span };
  };
  const tasks = building.view.tasks.map(taskInput);
  const span = { start: building.view.createdAt, end: null };
  const waves = [{ id: building.view.id, tag: building.view.tag, title: building.view.title, planName: PLAN_NAME, stage: building.view.stage, specifications: [SPECIFICATION.id], span, tasks }];
  const lastFact = "2025-01-02T10:02:00.000Z";
  const waveAgents: GraphAgentInput[] = building.agents.map((run) => ({ run, lastFact, parentId: run.type === "coder" ? run.id.slice(run.id.indexOf(":") + 1) : building.view.id }));
  const cachedUsage = { input: 10, output: 10, cacheRead: 4000, cacheWrite: 1200, cost: 1.5 };
  const planAgents: GraphAgentInput[] = planView().agents.map((run) => ({ run: { ...run, usage: cachedUsage }, lastFact: "2025-01-02T09:55:00.000Z", planName: PLAN_NAME }));
  const graph = brainstormGraph({ logs: look.logs, plans: [{ planName: PLAN_NAME, status: "building" }, { planName: WAITING_PLAN_NAME, status: "planned" }], waves, tasks: [], agents: [...waveAgents, ...planAgents] });
  const standings = new Map<string, PlanStanding>([
    ["plan-1", { ...unheld("running"), after: [], isStarted: true }],
    ["plan-2", { state: "waiting", why: `it waits for wave ${building.view.tag} of plan ${PLAN_NAME}`, cause: "dependency", waitsFor: [building.view.id], after: [{ id: "plan-1", reason: WAITING_REASON, fulfilled: false }], isStarted: false }],
  ]);
  const workTasks = building.view.tasks.map((row) => ({ ...row, reason: null, failure: null }));
  const work = workGraph({ logs: look.logs, standings, waves: [{ ...building.view, isStarted: true, isBuilt: false, isProofRunning: false, tasks: workTasks }], upstreams: new Map() });
  return { ...look, version: ANSWER_VERSIONS["brainstorm.get"], graph, work };
}

/** `brainstormSample` with a point and a feedback, its building plan read as ended, every span closed: a plan's state alone decides what a slim answer leaves out. */
function endedPlanSample(look: BrainstormLook): BrainstormAnswer {
  const point = { id: "point-1", key: "handover", kind: "handover", state: "open", text: "The docs name the old command.", file: "", line: 0, waveId: WAVE_ID, wave: "factory/w1", task: "docs", why: "", from: ["plan-1"] };
  const feedback = { id: "feedback-1", kind: "runtime", what: "The suite ran twice.", cost: "4 min", suggestion: "Run the changed file alone.", task: "docs", wave: "factory/w1", from: ["plan-1"] };
  const answer = brainstormSample({ ...look, logs: { ...look.logs, point: brainstormLog(point), feedback: brainstormLog(feedback) } });
  // No plan waits for a wave of the ended one, which the slim answer would keep: its committed shape holds plans alone.
  const planNode = (node: WorkNode): WorkNode => ({ ...node, waitsFor: [], state: node.id === "plan-1" ? "done" : node.state });
  const nodes = answer.work.nodes.map((node) => (node.kind === "plan" ? planNode(node) : node));
  const graphNodes = answer.graph.nodes.map((node) => (node.span?.end === null ? { ...node, span: { ...node.span, end: "2025-01-02T10:40:00.000Z" } } : node));
  return { ...answer, graph: { ...answer.graph, nodes: graphNodes }, work: { nodes } };
}

function detailsSample(answer: BrainstormAnswer): BrainstormDetails {
  return {
    version: ANSWER_VERSIONS["brainstorm.details"],
    plans: planDetails(answer, ["plan-1"]),
  };
}

/** The standing wave after a rejecting review, for the published shape of findings. */
const REJECTED_WAVE: WaveView = { ...STANDING_WAVE, reviews: [review("rejected", FINDINGS)], minors: minorFindings(2, REVIEW_FINDINGS) };

function wavesListSample(look: BrainstormLook): WavesListAnswer {
  return { version: ANSWER_VERSIONS["waves.list"], waves: [...LISTED.map((listed) => listed.view), REJECTED_WAVE], orchestrators: [], plans: [...LISTED_INPUT.plans], agents: agentTable(LISTED_INPUT, NOW), brainstormRef: { repo: look.repo, store: look.store }, brainstorm: brainstormSample(look), workspaces: workspacesListSample().workspaces, unknown: sessionUnknown(LISTED_INPUT) };
}

function planSample(): PlanAnswer {
  const plan: PlanState = { plan: PLAN, planName: PLAN_NAME, repo: "/home/me/git/app", branch: "master-waves", worktree: "/home/me/.pi/agent/factory/plans/waves", target: "master", brainstormRepo: "/home/me/git/app", origin: SESSION, stage: "open", landed: null, landingFailure: null, minorsWaves: [] };
  const waves = LISTED.map(({ view }, index) => ({
    id: view.id,
    tag: view.tag,
    title: view.title,
    stage: view.stage,
    specifications: index === 0 ? [SPECIFICATION.id] : [],
    cost: view.usage?.cost ?? null,
    tasks: view.tasks.map(({ key, title, state, merged }) => ({ key, title, state, commit: merged, files: [`src/${key}.ts`] })),
  }));
  const specifications = [{ ...SPECIFICATION, ...specificationState(SPECIFICATION, waves) }];
  return { version: ANSWER_VERSIONS["plans.get"], plan: PLAN, ...planStageFields(plan), standing: RUNNING_STANDING, specifications, waves, unknown: [] };
}

/** A table row with session figures; `rounds`: a coder's rounds after its first; `time`: null for a wave kept before task times were. */
function tableRow(role: AgentType, id: string, wallMs: number, output: number, cost: number, rounds?: number, time: CoderTime | null = null): WaveTableRow {
  const figures: SessionFigures = {
    output: { total: output, reasoning: output / 4, toolArguments: output / 4, text: output / 2 },
    input: { total: output * 10, cacheRead: output * 8, cacheWrite: output, uncached: output },
    tools: { read: { calls: 3, outTokens: 30, inTokens: 900 } },
    failedCalls: 1,
    probes: 2,
    turns: 4,
    peakContext: output * 5,
    waitingMs: 0,
  };
  const coder = rounds === undefined ? {} : { coder: { outputBeforeFirstChange: output / 2, linesChanged: 40, linesPerThousandOutput: 40_000 / output, rounds: Array.from({ length: rounds }, (_, index) => ({ round: index + 2, trigger: "review" as const })), time } };
  return { role, name: id, id, tier: "big", model: "test/big", figures, wallMs, cost, ...coder };
}

/** A merged wave of `PLAN`: an orchestrator, a reviewer, a coder per task and five scouts, the last one far slower; `times`: the kept task times by key. */
function insightWave(id: string, tag: string, began: string, ended: string, keys: readonly string[], specifications: readonly string[], times: Record<string, CoderTime> = {}): InsightWave {
  const taskIds = keys.map((key) => `${key}0000-1111-4222-8333-944445555666`);
  const coders = taskIds.map((taskId, index) => tableRow("coder", `coder:${taskId}`, 600_000 * (index + 1), 20_000, 2.5, index, times[keys[index]!]));
  const scoutTimes = [60_000, 90_000, 120_000, 150_000, 900_000];
  const scouts = scoutTimes.map((time, index) => tableRow("scout", `scout:${id.slice(0, 8)}-${index}`, time, 1000, 0.1));
  const rows = [tableRow("orchestrator", `orchestrator:${id}`, 1_200_000, 8000, 1.2), tableRow("reviewer", `reviewer:${id}`, 300_000, 3000, 0.8), ...coders, ...scouts];
  // The scouts work for the first task; the orchestrator and reviewer for none.
  const runs = rows.map(({ id: agent, role, wallMs, cost }, index) => {
    const coderIndex = coders.findIndex((coder) => coder.id === agent);
    const task = coderIndex !== -1 ? taskIds[coderIndex] : role === "scout" ? taskIds[0] : null;
    return { id: agent, type: role, task, started: began, time: wallMs, usage: { input: index, output: index, cacheRead: 0, cacheWrite: 0, cost: cost ?? 0 } };
  });
  const tasks = keys.map((key, index) => ({ key, id: taskIds[index], state: "done" as const, time: 600_000 * (index + 1) }));
  const table: WaveTable = { ...EMPTY_TABLE, wave: id, tag, plan: PLAN, at: ended, rows, estimated: "Estimated: tool argument and result tokens are characters divided by 4." };
  return { id, tag, plan: PLAN, began, ended, table, runs, tasks, titles: Object.fromEntries(keys.map((key) => [key, `feat: ${key}`])), specifications, mergedAt: ended, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true } };
}

const CODER_SESSION = "0197c0de-6666-7666-8777-888899990000";
const STORE_CODER_SESSION = "0197c0de-7777-7666-8777-888899990000";
const MACHINE = "workstation";
const RELEASE = "0123456789abcdef0123456789abcdef01234567";
const EARLIER_RELEASE = "89abcdef0123456789abcdef0123456789abcdef";
const EARLIER_WAVE_ID = "77b0c2e1-0000-4000-8000-000000000000";

/** The task times of `factory/w1`: `record` passes in its first round, a review rejects the first of `store`. */
const TASK_TIMES: Record<string, CoderTime> = {
  record: { modelMs: 600_000, toolsMs: 420_000, reviewMs: 60_000, rounds: [{ round: 1, trigger: "start", startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:26:00.000Z", cost: 2.5 }] },
  store: {
    modelMs: 540_000,
    toolsMs: 480_000,
    reviewMs: 120_000,
    rounds: [
      { round: 1, trigger: "start", startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:15:00.000Z", cost: 1.5 },
      { round: 2, trigger: "review", startedAt: "2025-01-02T10:15:00.000Z", endedAt: "2025-01-02T10:25:00.000Z", cost: 1 },
    ],
  },
};

/** What each measured agent used: every role has known figures, else its paths would be committed as `null`. */
const AGENT_READINGS: AgentReading[] = [
  { at: "2025-01-02T10:14:00.000Z", session: STORE_CODER_SESSION, machine: MACHINE, usage: { cpuUserMs: 50_000, cpuSystemMs: 9000, cpuStalledMs: 1000, memoryPeakBytes: 800_000_000, pidsPeak: 28 } },
  { at: "2025-01-02T10:25:00.000Z", session: STORE_CODER_SESSION, machine: MACHINE, usage: { cpuUserMs: 120_000, cpuSystemMs: 21_000, cpuStalledMs: 3000, memoryPeakBytes: 950_000_000, pidsPeak: 32 } },
  { at: "2025-01-02T10:25:00.000Z", session: CODER_SESSION, machine: MACHINE, usage: { cpuUserMs: 90_000, cpuSystemMs: 15_000, cpuStalledMs: 2000, memoryPeakBytes: 900_000_000, pidsPeak: 30 } },
  { at: "2025-01-02T10:30:00.000Z", session: SESSION, machine: MACHINE, usage: { cpuUserMs: 40_000, cpuSystemMs: 8000, cpuStalledMs: 500, memoryPeakBytes: 420_000_000, pidsPeak: 14 } },
];

function launchFact(at: string, agent: string, role: AgentType, session: string, chars: LaunchFact["chars"]): LaunchFact {
  const usage = AGENT_READINGS.findLast((reading) => reading.session === session)?.usage ?? null;
  return { at, agent, role, wave: WAVE_ID, plan: PLAN, model: "big", provider: "test", chars, session, tier: "big", thinking: "medium", release: RELEASE, parts: [], prices: null, machine: MACHINE, usage };
}

/** The gate step of `record` and a test run in each round of `store`; all measured, else a figure's path would be committed with `null`. */
function commandFacts(storeCoder: string): CommandFact[] {
  const ofWave = { machine: MACHINE, wave: WAVE_ID, plan: PLAN, exit: 0, limited: true };
  const storeTests = { ...ofWave, task: "store", agent: storeCoder, use: "probe" as const, command: "bun test" };
  return [
    {
      ...ofWave, task: "record", agent: null, use: "check", command: "bun run types",
      booking: { cores: 4, askedAt: "2025-01-02T10:25:00.000Z", gotAt: "2025-01-02T10:25:02.000Z" },
      startedAt: "2025-01-02T10:25:02.000Z", endedAt: "2025-01-02T10:25:40.000Z",
      usage: { cpuUserMs: 78_000, cpuSystemMs: 9000, cpuStalledMs: 4000, memoryPeakBytes: 1_600_000_000, pidsPeak: 41 },
    },
    {
      ...storeTests,
      booking: { cores: 2, askedAt: "2025-01-02T10:09:50.000Z", gotAt: "2025-01-02T10:10:00.000Z" },
      startedAt: "2025-01-02T10:10:00.000Z", endedAt: "2025-01-02T10:11:00.000Z",
      usage: { cpuUserMs: 66_000, cpuSystemMs: 12_000, cpuStalledMs: 6000, memoryPeakBytes: 700_000_000, pidsPeak: 25 },
    },
    {
      ...storeTests,
      booking: { cores: 2, askedAt: "2025-01-02T10:20:00.000Z", gotAt: "2025-01-02T10:20:30.000Z" },
      startedAt: "2025-01-02T10:20:30.000Z", endedAt: "2025-01-02T10:21:30.000Z",
      usage: { cpuUserMs: 80_000, cpuSystemMs: 16_000, cpuStalledMs: 9000, memoryPeakBytes: 750_000_000, pidsPeak: 27 },
    },
  ];
}

/** The machine under load, then without a heavy command. */
const MACHINE_SAMPLES: MachineSample[] = [
  { at: "2025-01-02T10:10:30.000Z", machine: MACHINE, cpuStalledShare: 0.12, memoryStalledShare: 0.004, memoryAvailableBytes: 18_000_000_000, heavy: { cpuStalledShare: 0.2, commands: 1 }, agents: { cpuStalledShare: 0.05, running: 3 }, recorderCpuMs: 40 },
  { at: "2025-01-02T10:20:45.000Z", machine: MACHINE, cpuStalledShare: 0.18, memoryStalledShare: 0.01, memoryAvailableBytes: 15_000_000_000, heavy: { cpuStalledShare: 0.3, commands: 1 }, agents: { cpuStalledShare: 0.07, running: 3 }, recorderCpuMs: 45 },
  { at: "2025-01-02T10:35:00.000Z", machine: MACHINE, cpuStalledShare: 0, memoryStalledShare: 0, memoryAvailableBytes: 24_000_000_000, heavy: { cpuStalledShare: 0, commands: 0 }, agents: { cpuStalledShare: 0, running: 1 }, recorderCpuMs: 35 },
];

/**
 * Run facts of `factory/w1` (`factory/w0` predates them but for its orchestrator's launch, by the release before), 10:00 to 10:30 on one machine: the orchestrator works
 * throughout, the coder of `record` waits 1 min for a slot, works 10:05-10:25 under one rate-limit incident, its gate
 * queues 1 min and runs 1 min, the reviewer waits 30 s for the last free reading folder, the landing takes 2 min.
 * The coder of `store` works 10:05-10:25 beside it.
 */
function insightRunFacts(): RunFacts {
  const coder = "coder:record0000-1111-4222-8333-944445555666";
  const storeCoder = "coder:store0000-1111-4222-8333-944445555666";
  const rateLimit = { at: "2025-01-02T10:10:00.000Z", agent: coder, role: "coder" as const, wave: WAVE_ID, plan: PLAN, model: "test/big", provider: "test", message: "429 Too Many Requests", latencyMs: null };
  return {
    coveredWaves: [WAVE_ID],
    launches: [
      // Before the sample's machine window: its unmeasured usage would type the machine figures as null.
      { ...launchFact("2025-01-02T08:59:00.000Z", `orchestrator:${EARLIER_WAVE_ID}`, "orchestrator", "0197c0de-8888-7666-8777-888899990000", { systemPrompt: 12_000, brief: 4000, map: 6000, contracts: 3000, other: 1000 }), wave: EARLIER_WAVE_ID, release: EARLIER_RELEASE },
      launchFact("2025-01-02T10:00:00.000Z", `orchestrator:${WAVE_ID}`, "orchestrator", SESSION, { systemPrompt: 12_000, brief: 4000, map: 6000, contracts: 3000, other: 1000 }),
      launchFact("2025-01-02T10:05:00.000Z", coder, "coder", CODER_SESSION, { systemPrompt: 10_000, brief: 2000, map: 5000, contracts: 3000, other: 0 }),
      launchFact("2025-01-02T10:05:00.000Z", storeCoder, "coder", STORE_CODER_SESSION, { systemPrompt: 10_000, brief: 2000, map: 5000, contracts: 3000, other: 0 }),
    ],
    spans: [
      { wave: WAVE_ID, kind: "agent", agent: `orchestrator:${WAVE_ID}`, startedAt: "2025-01-02T10:00:00.000Z", endedAt: "2025-01-02T10:30:00.000Z" },
      { wave: WAVE_ID, kind: "slot_wait", agent: coder, startedAt: "2025-01-02T10:04:00.000Z", endedAt: "2025-01-02T10:05:00.000Z" },
      { wave: WAVE_ID, kind: "agent", agent: coder, startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:25:00.000Z" },
      { wave: WAVE_ID, kind: "slot_wait", agent: `reviewer:${WAVE_ID}`, startedAt: "2025-01-02T10:26:00.000Z", endedAt: "2025-01-02T10:26:30.000Z", folders: { inUse: 20, cap: 20 } },
      { wave: WAVE_ID, kind: "agent", agent: storeCoder, startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:25:00.000Z" },
      { wave: WAVE_ID, kind: "landing", agent: null, startedAt: "2025-01-02T10:27:00.000Z", endedAt: "2025-01-02T10:29:00.000Z" },
    ],
    gates: [
      {
        kind: "task", wave: WAVE_ID, plan: PLAN, task: "record",
        queuedAt: "2025-01-02T10:24:00.000Z", startedAt: "2025-01-02T10:25:00.000Z", endedAt: "2025-01-02T10:26:00.000Z",
        steps: [{ name: "bun run types", durationMs: 40_000, exit: 0 }, { name: "bun scripts/changed-tests.ts", durationMs: 20_000, exit: 0 }],
        passed: true, tests: { run: 12, failed: 0 }, flaky: [],
      },
    ],
    providerEvents: [{ ...rateLimit, kind: "stop_reason" }, { ...rateLimit, kind: "rate_limit" }],
    specInputs: [{ plan: PLAN, at: "2025-01-02T09:55:00.000Z", repo: { sourceFiles: 120, sourceChars: 480_000, map: { unexplored: 10, stale: 5, check: 3, current: 102 } }, specifications: [{ id: SPECIFICATION.id, requirements: 1, textChars: 900, estimate: "one wave" }] }],
    waves: [{ at: "2025-01-02T10:00:00.000Z", wave: WAVE_ID, plan: PLAN, repo: "/home/me/git/app", base: "master" }],
    contextChanges: [],
    orchestratorTurns: [
      { at: "2025-01-02T10:00:00.000Z", endedAt: "2025-01-02T10:04:00.000Z", wave: WAVE_ID, plan: PLAN, session: SESSION, reason: "started", outcome: "settled", usage: { input: 100, output: 6000, cacheRead: 40_000, cacheWrite: 9000, cost: 0.9 }, acted: true },
      { at: "2025-01-02T10:26:00.000Z", endedAt: "2025-01-02T10:27:00.000Z", wave: WAVE_ID, plan: PLAN, session: SESSION, reason: "handoff_overdue", outcome: "settled", usage: { input: 50, output: 2000, cacheRead: 50_000, cacheWrite: 1000, cost: 0.3 }, acted: false },
    ],
    handOvers: [
      { at: "2025-01-02T10:30:00.000Z", agent: `orchestrator:${WAVE_ID}`, role: "orchestrator", wave: WAVE_ID, plan: PLAN, session: SESSION, path: "tool", expect: "required", outcome: "accepted", wasMissing: true, malformed: 0, refused: 1 },
      { at: "2025-01-02T09:58:00.000Z", agent: "planner", role: "planner", wave: null, plan: PLAN, session: SESSION, path: "text", expect: "required", outcome: "accepted", wasMissing: false, malformed: 1, refused: 0 },
    ],
    commands: commandFacts(storeCoder),
    agentReadings: AGENT_READINGS,
    machineSamples: MACHINE_SAMPLES,
  };
}

/**
 * `insights` over all waves: two merged waves of `PLAN`, which landed; the first serves `SPECIFICATION`, has run facts and
 * waited for an earlier wave. Split at the release that launched it, the second wave ran on the one before: the committed shape then types the comparison too.
 */
function insightsSample(): Insights {
  const reviewUsage = { input: 100, output: 1500, cacheRead: 20_000, cacheWrite: 4000, cost: 0.4 };
  const waves: InsightWave[] = [
    {
      ...insightWave(WAVE_ID, "factory/w1", "2025-01-02T10:00:00.000Z", "2025-01-02T10:30:00.000Z", ["record", "store"], [SPECIFICATION.id], TASK_TIMES),
      queued: { ms: 300_000, since: null },
      mergeHold: { ms: 120_000, since: null },
      reviews: [{ scope: "since_rejection", usage: reviewUsage, wallMs: 120_000 }, { scope: "whole", usage: reviewUsage, wallMs: 180_000 }],
    },
    insightWave(EARLIER_WAVE_ID, "factory/w0", "2025-01-02T09:00:00.000Z", "2025-01-02T09:40:00.000Z", ["fold"], []),
  ];
  const failures: ToolFailure[] = [
    { at: "2025-01-02T10:12:00.000Z", role: "coder", agent: CODER_SESSION, tool: "edit", action: null, error: "oldText not found" },
    { at: "2025-01-02T10:13:00.000Z", role: "coder", agent: CODER_SESSION, tool: "bash", action: null, error: "(no output)\n\nCommand exited with code 1" },
  ];
  const window = { from: "2025-01-02T09:00:00.000Z", to: NOW };
  const answer = insightsOf({ scope: "all", waves, landings: [{ plan: PLAN, landedAt: "2025-01-02T10:45:00.000Z" }], split: RELEASE, at: NOW, facts: insightRunFacts(), window, failures });
  // Neither wave stood still; without a figure its key paths would not be in the committed shape.
  const figures: StandstillFigure[] = [{ plan: PLAN, week: "2024-12-30", cause: "task_stopped", count: 1, ms: 1_200_000 }];
  return { ...answer, standstills: { ...answer.standstills, figures } };
}

const WORKSPACE: WorkspaceView = {
  id: "5b1e0c7a-2222-4333-8444-955556666777",
  repo: "app",
  title: "Fix the login form",
  owner: "thread-42",
  branch: "workspace-5b1e0c7a",
  target: "master",
  path: "/home/me/.pi/agent/factory/pi-slots/app/2",
  state: "open",
  base: "9c4f1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b",
  behind: 2,
  conflict: null,
  lastLand: { ok: false, reason: "gates", detail: "bun run types: src/login.ts(12,3): error TS2322" },
  review: {
    state: "done",
    verdict: "changes",
    findings: ["src/login.ts:12 high: the password is logged"],
    typedFindings: [{ id: "f3a91c07", file: "src/login.ts", line: 12, severity: "high", claim: "the password is logged", failing_scenario: "A failed login writes the password into the server log.", fix: "Log the user name only." }],
    earlier: [
      { finding: "f3a91c07", is_settled: false, reason: "The failed login still logs the password." },
      { finding: "0b62d8e4", is_settled: true, reason: "The form keeps the typed name now." },
    ],
    failure: null,
    brief: "The form must keep the typed name after a failed login; no retry limit is deliberate.",
    reviewedTree: "4b7e2d9c1a5f8036e2b4c6d8f0a1b3c5d7e9f102",
  },
  commitMessage: "Keep the typed name after a failed login\n\nThe form no longer clears it.",
  fullRun: null,
  createdAt: "2025-01-02T09:00:00.000Z",
  lastActiveAt: "2025-01-02T09:00:00.000Z",
  // A string, though the factory answers null: the committed shape takes the path's type from here.
  releasesAt: "2025-01-09T10:20:00.000Z",
  cost: 0.42,
  actions: [...WORKSPACE_ACTIONS],
};

/** What a workspace in state `conflict` accepts. */
const CONFLICT_ACTIONS = WORKSPACE_ACTIONS.filter((action) => action !== "workspaces.review");

/** An open workspace refused at its gates, its fields apart from `over`. */
export function workspace(over: Partial<WorkspaceView> = {}): WorkspaceView {
  return { ...WORKSPACE, ...over };
}

/** `workspaces.get` of a workspace in conflict: every object member of the view is present, so the committed shape types them. */
const workspaceSample = (): WorkspaceView => ({
  ...WORKSPACE,
  state: "conflict",
  conflict: { files: ["src/login.ts"], target: "master" },
  actions: CONFLICT_ACTIONS,
  fullRun: {
    proof: PROOF_ID,
    state: "failed",
    failing: "bash factory/gates.sh",
    fixTask: { id: "7d3a2e9c-4444-4555-8666-b77778888999", title: "fix: repair the full gates after 9c4f1a2b" },
  },
});

/** `workspaces.list`: one open workspace refused at its gates, one in conflict whose review runs. */
const workspacesListSample = (): WorkspacesListAnswer => ({
  version: ANSWER_VERSIONS["workspaces.get"],
  workspaces: [
    WORKSPACE,
    {
      ...WORKSPACE,
      id: "6c2f1d8b-3333-4444-8555-a66667777888",
      title: "Add the export button",
      owner: null,
      branch: "workspace-6c2f1d8b",
      path: "/home/me/.pi/agent/factory/pi-slots/app/3",
      state: "conflict",
      conflict: { files: ["src/export.ts"], target: "master" },
      lastLand: null,
      review: { state: "running" },
      actions: CONFLICT_ACTIONS,
    },
  ],
});

/** The reviewer sessions of the sample's two workspace reviews, which are their ids. */
const WORKSPACE_REVIEW_ID = "0197c0de-aaaa-7666-8777-888899990001";
const FAILED_WORKSPACE_REVIEW_ID = "0197c0de-bbbb-7666-8777-888899990002";

/**
 * `figures.export` of a merged, covered wave, where every figure is known, and a cancelled, uncovered one, where
 * every figure that may be unknown is null.
 */
function figuresExportSample(): FiguresExport {
  const documentTaskId = FOLD_TASK_ID;
  const openTaskId = "0be11a5e-1111-4222-8333-944445555666";
  const usage = { input: 100, output: 1500, cacheRead: 20_000, cacheWrite: 4000, cost: 0.4 };
  return {
    version: ANSWER_VERSIONS["figures.export"],
    release: null,
    at: NOW,
    waves: [
      {
        wave: WAVE_ID, tag: "factory/w1", plan: PLAN, launchRelease: RELEASE, releases: [RELEASE], coderModels: ["openai/gpt"],
        stage: "merged", isCovered: true,
        beganAt: "2025-01-02T10:00:00.000Z", startedAt: "2025-01-02T10:05:00.000Z", mergedAt: "2025-01-02T10:30:00.000Z", endedAt: "2025-01-02T10:30:00.000Z",
        startToMergeMs: 1_500_000, queuedMs: 300_000, mergeHoldMs: 120_000, workMs: 1_380_000, wallMs: 1_800_000,
        cost: 3.9, orchestratorCost: 0.5, reviewCost: 0.8,
        wakeUps: [{ reason: "started", count: 1, acted: 1, cost: 0.3 }, { reason: "wave_rejected", count: 1, acted: 0, cost: null }],
        runtimeParts: [{ part: "agents", ms: 1_320_000 }, { part: "landing", ms: 480_000 }],
        agentMs: 1_500_000,
        flow: {
          coders: { averageRunning: 0.8, peakRunning: 1, averageFree: 0.1, peakFree: 1 },
          longestChain: { keys: ["record"], ms: 900_000, codingMs: 600_000, notCodingMs: [{ state: "reviewing", ms: 240_000 }, { state: "gates", ms: 60_000 }] },
          idleMs: 60_000,
        },
      },
      {
        wave: EARLIER_WAVE_ID, tag: "factory/w0", plan: PLAN, launchRelease: null, releases: [], coderModels: [],
        stage: "cancelled", isCovered: false,
        beganAt: "2025-01-02T09:00:00.000Z", startedAt: null, mergedAt: null, endedAt: "2025-01-02T09:40:00.000Z",
        startToMergeMs: null, queuedMs: 0, mergeHoldMs: 0, workMs: null, wallMs: null,
        cost: null, orchestratorCost: null, reviewCost: null,
        wakeUps: null,
        runtimeParts: null,
        agentMs: null,
        flow: { coders: null, longestChain: null, idleMs: 0 },
      },
    ],
    tasks: [
      {
        wave: WAVE_ID, task: TASK_ID, key: "record", role: "coder", state: "done",
        durationMs: 900_000, cost: 2.5, roundCount: 2,
        queuedMs: 30_000, modelMs: 400_000, toolsMs: 100_000, testsMs: 90_000, reviewMs: 240_000,
        rounds: [
          { round: 1, cause: "start", startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:15:00.000Z", agentCpuMs: 20_000, commandCpuMs: 45_000, cost: 2, discarded: true },
          { round: 2, cause: "review", startedAt: "2025-01-02T10:15:00.000Z", endedAt: "2025-01-02T10:20:00.000Z", agentCpuMs: 5000, commandCpuMs: 0, cost: 0.5, discarded: false },
        ],
        discarded: { rounds: 1, agentCpuMs: 20_000, commandCpuMs: 45_000, cost: 2 },
      },
      {
        wave: EARLIER_WAVE_ID, task: documentTaskId, key: "fold", role: "documenter", state: "cancelled",
        durationMs: null, cost: null, roundCount: 1,
        queuedMs: null, modelMs: null, toolsMs: null, testsMs: null, reviewMs: null,
        rounds: [{ round: 1, cause: "start", startedAt: null, endedAt: null, agentCpuMs: null, commandCpuMs: null, cost: null, discarded: true }],
        discarded: { rounds: 1, agentCpuMs: null, commandCpuMs: null, cost: null },
      },
      {
        wave: EARLIER_WAVE_ID, task: openTaskId, key: "store", role: "coder", state: "blocked",
        durationMs: null, cost: null, roundCount: 0,
        queuedMs: null, modelMs: null, toolsMs: null, testsMs: null, reviewMs: null,
        rounds: [],
        discarded: { rounds: 0, agentCpuMs: null, commandCpuMs: null, cost: null },
      },
    ],
    agents: [
      {
        wave: WAVE_ID, agent: "orchestrator:3f2a91c0", task: null, role: "orchestrator", tier: "big", model: "openai/gpt",
        startedAt: "2025-01-02T10:05:00.000Z", wallMs: 300_000, cost: 0.5,
        figures: {
          output: { total: 8000, reasoning: 2000, toolArguments: 2000, text: 4000 },
          input: { total: 80_000, cacheRead: 64_000, cacheWrite: 8000, uncached: 8000 },
          tools: [{ tool: "factory", calls: 3, outTokens: 600, inTokens: 1800 }],
          failedCalls: 1, probes: 2, turns: 4, peakContext: 30_000, waitingMs: 60_000,
        },
        orchestrator: { beforeFirstTask: { output: 3000, input: 30_000, ms: 90_000 }, tasksCut: 1, longestChain: 1, relays: { changed: 1, acknowledged: 0 } },
        launches: 1,
        launchChars: [{ part: "systemPrompt", chars: 12_000 }, { part: "brief", chars: 4000 }],
      },
      {
        wave: WAVE_ID, agent: "coder:4ae7325b", task: TASK_ID, role: "coder", tier: "small", model: "openai/gpt",
        startedAt: "2025-01-02T10:06:00.000Z", wallMs: 600_000, cost: 2.5,
        figures: {
          output: { total: 20_000, reasoning: 5000, toolArguments: 5000, text: 10_000 },
          input: { total: 200_000, cacheRead: 160_000, cacheWrite: 20_000, uncached: 20_000 },
          tools: [{ tool: "read", calls: 8, outTokens: 300, inTokens: 2700 }, { tool: "edit", calls: 2, outTokens: 900, inTokens: 100 }],
          failedCalls: 0, turns: 12, peakContext: 60_000, waitingMs: 0,
        },
        coder: {
          outputBeforeFirstChange: 4000,
          linesChanged: 120,
          linesPerThousandOutput: 6,
          rounds: [{ round: 2, trigger: "review" }],
          time: {
            modelMs: 400_000,
            toolsMs: 100_000,
            reviewMs: 240_000,
            rounds: [{ round: 1, trigger: "start", startedAt: "2025-01-02T10:05:00.000Z", endedAt: "2025-01-02T10:15:00.000Z", cost: 2 }],
          },
        },
        launches: 1,
        launchChars: [{ part: "map", chars: 6000 }, { part: "contracts", chars: 3000 }],
      },
      {
        wave: WAVE_ID, agent: "reviewer:3f2a91c0", task: TASK_ID, role: "reviewer", tier: "big", model: "openai/gpt",
        startedAt: "2025-01-02T10:15:00.000Z", wallMs: 120_000, cost: 0.4, figures: null,
        reviewer: {
          findings: [{ severity: "high", count: 1 }, { severity: "medium", count: 2 }],
          reviews: { approved: 1, rejected: 1, failed: 0 },
          tokensPerReview: 25_600,
          changeFindings: { total: 1, ledToChange: 1 },
        },
        launches: 2,
        launchChars: [{ part: "other", chars: 1000 }],
      },
      {
        wave: WAVE_ID, agent: "scout:4ae7325b", task: TASK_ID, role: "scout", tier: "mini", model: "openai/gpt",
        startedAt: "2025-01-02T10:07:00.000Z", wallMs: 60_000, cost: 0.1, figures: null,
        scout: { tokensPerReport: 11_000 },
        launches: 1,
        launchChars: [],
      },
      {
        wave: EARLIER_WAVE_ID, agent: "orchestrator:77b0c2e1", task: null, role: "orchestrator", tier: null, model: null,
        startedAt: "2025-01-02T09:00:00.000Z", wallMs: null, cost: null, figures: null,
        orchestrator: { beforeFirstTask: null, tasksCut: 2, longestChain: 2, relays: { changed: 0, acknowledged: 0 } },
        launches: null,
        launchChars: null,
      },
      {
        wave: EARLIER_WAVE_ID, agent: "documenter:record00", task: documentTaskId, role: "documenter", tier: null, model: null,
        startedAt: "2025-01-02T09:05:00.000Z", wallMs: null, cost: null, figures: null,
        coder: {
          outputBeforeFirstChange: null,
          linesChanged: null,
          linesPerThousandOutput: null,
          rounds: [],
          time: { modelMs: null, toolsMs: null, reviewMs: 0, rounds: [{ round: 1, trigger: "start", startedAt: "2025-01-02T09:05:00.000Z", endedAt: null, cost: null }] },
        },
        launches: null,
        launchChars: null,
      },
      {
        wave: EARLIER_WAVE_ID, agent: "coder:0be11a5e", task: openTaskId, role: "coder", tier: null, model: null,
        startedAt: "2025-01-02T09:06:00.000Z", wallMs: null, cost: null, figures: null,
        coder: { outputBeforeFirstChange: null, linesChanged: null, linesPerThousandOutput: null, rounds: [], time: null },
        launches: null,
        launchChars: null,
      },
      {
        wave: EARLIER_WAVE_ID, agent: "reviewer:77b0c2e1", task: null, role: "reviewer", tier: null, model: null,
        startedAt: "2025-01-02T09:30:00.000Z", wallMs: null, cost: null, figures: null,
        reviewer: { findings: [], reviews: { approved: 0, rejected: 0, failed: 1 }, tokensPerReview: null, changeFindings: { total: 1, ledToChange: null } },
        launches: null,
        launchChars: null,
      },
      {
        wave: EARLIER_WAVE_ID, agent: "scout:77b0c2e1", task: null, role: "scout", tier: null, model: null,
        startedAt: "2025-01-02T09:10:00.000Z", wallMs: null, cost: null, figures: null,
        scout: { tokensPerReport: null },
        launches: null,
        launchChars: null,
      },
    ],
    reviews: [
      {
        id: "review-1", wave: WAVE_ID, task: TASK_ID, at: "2025-01-02T10:15:00.000Z", round: 1, scope: "whole", verdict: "rejected", status: "ok",
        session: SESSION, tier: "big", model: "openai/gpt", thinking: "high",
        findings: [{ severity: "high", count: 1 }, { severity: "medium", count: 2 }], usage, wallMs: 120_000,
      },
      {
        id: "review-2", wave: EARLIER_WAVE_ID, task: null, at: "2025-01-02T09:30:00.000Z", round: 1, scope: null, verdict: "failed", status: "malformed",
        session: null, tier: "big", model: "openai/gpt", thinking: null,
        findings: [], usage, wallMs: 180_000,
      },
    ],
    workspaceReviews: [
      {
        id: WORKSPACE_REVIEW_ID, workspace: WORKSPACE.id, at: "2025-01-02T10:45:00.000Z", verdict: "rejected", status: "ok",
        session: WORKSPACE_REVIEW_ID, tier: "big", model: "openai/gpt", thinking: "high",
        findings: [{ severity: "high", count: 1 }], usage, wallMs: 90_000,
      },
      {
        id: FAILED_WORKSPACE_REVIEW_ID, workspace: WORKSPACE.id, at: "2025-01-02T10:40:00.000Z", verdict: "failed", status: "aborted",
        session: FAILED_WORKSPACE_REVIEW_ID, tier: "big", model: "openai/gpt", thinking: null,
        findings: [], usage, wallMs: 30_000,
      },
    ],
    gates: [
      {
        id: "gate-1", kind: "task", machine: "workstation", wave: WAVE_ID, plan: PLAN, task: TASK_ID,
        queuedAt: "2025-01-02T10:13:00.000Z", startedAt: "2025-01-02T10:14:00.000Z", endedAt: "2025-01-02T10:15:00.000Z",
        queueMs: 60_000, runMs: 60_000, outcome: "passed",
        steps: [{ name: "bun run types", durationMs: 40_000, exit: 0 }], tests: { run: 12, failed: 0 }, merges: null,
      },
      {
        id: "gate-2", kind: "merge_batch", machine: null, wave: null, plan: null, task: null,
        queuedAt: "2025-01-02T10:40:00.000Z", startedAt: "2025-01-02T10:40:00.000Z", endedAt: "2025-01-02T10:45:00.000Z",
        queueMs: 0, runMs: 300_000, outcome: "aborted",
        steps: [], tests: null, merges: 2,
      },
    ],
    messages: [
      {
        id: "5b1c0000-1111-4222-8333-944445555666", kind: "question", pool: "wave", wave: WAVE_ID,
        fromRole: "coder", toRole: "coder", fromTask: TASK_ID, toTask: openTaskId,
        sentAt: "2025-01-02T10:06:00.000Z", settledAt: "2025-01-02T10:06:02.000Z", outcome: "delivered", settleMs: 2000,
        answeredAt: "2025-01-02T10:08:00.000Z", answerMs: 120_000,
      },
      {
        id: "5b1c0001-1111-4222-8333-944445555666", kind: "message", pool: "repository", wave: null,
        fromRole: "supervisor", toRole: null, fromTask: null, toTask: null,
        sentAt: "2025-01-02T10:07:00.000Z", settledAt: null, outcome: null, settleMs: null,
        answeredAt: null, answerMs: null,
      },
    ],
  };
}

/**
 * `reviews.findings` of the figures sample's reviews: a wave's finding that was fixed and settled, one that was
 * disputed, ruled on and dropped from the plan's points, one still open there, and a workspace's.
 */
function reviewFindingsSample(): ReviewFindingsExport {
  const ofWaveReview = { review: "review-1", at: "2025-01-02T10:15:00.000Z" };
  return {
    version: ANSWER_VERSIONS["reviews.findings"],
    release: null,
    at: NOW,
    findings: [
      {
        ...ofWaveReview, finding: "k3f9", file: "src/record.ts", line: 42, severity: "high",
        claim: "The record is written before it is validated.", failingScenario: "An empty title is stored.", fix: "Validate first.",
        answers: [{ round: 2, answer: "fixed", reason: "Validation now runs before the write." }],
        settlements: [{ round: 2, isSettled: true, reason: "The write follows the check." }],
        ruling: null,
        point: null,
      },
      {
        ...ofWaveReview, finding: "m7q2", file: "src/record.ts", line: 7, severity: "medium",
        claim: "The helper duplicates an existing one.", failingScenario: "The two drift apart.", fix: "Reuse the existing helper.",
        answers: [{ round: 2, answer: "rejected", reason: "They differ in how they trim." }],
        settlements: [{ round: 2, isSettled: false, reason: "The difference is not needed." }],
        ruling: { mustFix: false, reason: "Both behaviours are wanted." },
        point: { state: "dropped", why: "Ruled out by the orchestrator." },
      },
      {
        ...ofWaveReview, finding: "p5d8", file: "src/store.ts", line: null, severity: "medium",
        claim: "The new module has no test.", failingScenario: null, fix: null,
        answers: [{ round: 2, answer: "left_open", reason: "Out of this task's files." }],
        settlements: [],
        ruling: null,
        point: { state: "open", why: null },
      },
      {
        review: WORKSPACE_REVIEW_ID, at: "2025-01-02T10:45:00.000Z", finding: "t2w6", file: "src/login.ts", line: 12, severity: "high",
        claim: "An expired token is accepted.", failingScenario: "A stale session stays signed in.", fix: "Compare the expiry.",
        answers: [],
        settlements: [],
        ruling: null,
        point: null,
      },
    ],
  };
}

/** `reviews.texts` of a wave's and a workspace's review with every text, and of one that nothing was recorded of. */
function reviewTextsSample(): ReviewTextsExport {
  const recorded = {
    launchRelease: RELEASE,
    tree: "9c4f1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b",
    base: EARLIER_RELEASE,
    parts: [{ name: "role", isStable: true, text: "You review a change." }, { name: "brief", isStable: false, text: "Review the record store." }],
    paths: ["src/record.ts", "src/store.ts"],
    patch: "diff --git a/src/record.ts b/src/record.ts\n",
    report: "The record is written too early.",
  };
  return {
    version: ANSWER_VERSIONS["reviews.texts"],
    release: null,
    at: NOW,
    texts: [
      { id: "review-1", ...recorded },
      { id: WORKSPACE_REVIEW_ID, ...recorded },
      { id: "review-2", launchRelease: null, tree: null, base: null, parts: null, paths: null, patch: null, report: null },
    ],
  };
}

/** The factory tree of the session `origin` as the widget of its Pi draws it; `isWholeHistory`: over all its waves as looks, none as a kept fold. */
export async function sessionTree(origin: string, { isWholeHistory = false } = {}): Promise<FactoryTree> {
  const input = isWholeHistory ? await wholeHistoryInput(origin) : (await noticeInputs(origin, {}, null, true)).tree!;
  return factoryTree(input, new Date().toISOString());
}

async function wholeHistoryInput(origin: string): Promise<TreeInput> {
  const { waves } = await listReadableWaves({ scope: "all" });
  const own = waves.filter((file) => file.declaration.origin === origin);
  const looks = await Promise.all(own.map((file) => lookWave(file.declaration.id, waves)));
  return treeInput(looks, { origin, window: { kind: "all" } });
}

type AnswerSamples = {
  "waves.list": WavesListAnswer;
  "brainstorm.get": BrainstormAnswer;
  "brainstorm.get slim": BrainstormSlimAnswer;
  "brainstorm.details": BrainstormDetails;
  "plans.get": PlanAnswer;
  insights: Insights;
  "workspaces.get": WorkspaceView;
  "workspaces.list": WorkspacesListAnswer;
  "figures.export": FiguresExport;
  "reviews.findings": ReviewFindingsExport;
  "reviews.texts": ReviewTextsExport;
};

/** One full answer of each published action, and a slim `brainstorm.get`, over one fixture brainstorm, plan, waves and workspaces. */
export function answerSamples(): AnswerSamples {
  const look = brainstormLook();
  const endedPlan = endedPlanSample(look);
  return {
    "waves.list": wavesListSample(look),
    "brainstorm.get": brainstormSample(look),
    "brainstorm.get slim": slimAnswer(endedPlan),
    "brainstorm.details": detailsSample(endedPlan),
    "plans.get": planSample(),
    insights: insightsSample(),
    "workspaces.get": workspaceSample(),
    "workspaces.list": workspacesListSample(),
    "figures.export": figuresExportSample(),
    "reviews.findings": reviewFindingsSample(),
    "reviews.texts": reviewTextsSample(),
  };
}

/** A notice as a thread is woken with it (`brief`), beside its card's title and tone. */
export type NoticeSample = { brief: string; title: string; tone: CardTone };

/** Notices of the shapes a reader tells apart by their text. `namespaceNotices`: the actions tier's, which this module may not import. */
export function noticeSamples(namespaceNotices: NamespaceNotices): NoticeSample[] {
  const at = "2025-01-02T10:30:00.000Z";
  const merged = { at: "2025-01-02T10:30:00.000Z", from: "0ab12cd0ab12cd", to: "1a2b3c4d1a2b3c4d" };
  const planWave = (tag: string, over: Partial<WaveView>) => wave({ id: `${tag.padEnd(8, "0")}-1111-4222-8333-944445555666`, tag, plan: PLAN, ...over });
  const noticeWave = (view: WaveView, ...events: { kind: string; [field: string]: unknown }[]) => ({ view, events: events.map((event) => ({ at, ...event })) });

  const waves = [
    noticeWave(planWave("done", { stage: "merged", points: { fixed: 0, left: 0, open: 3, planOpen: 5 } }), { kind: "stage" }),
    noticeWave(planWave("told", { stage: "merged", merge: merged }), { kind: "changelog", summary: "## What changed\n\nFailed logins say why." }, { kind: "stage" }),
    noticeWave(planWave("gone", { stage: "cancelled", detail: "its goal was deleted" }), { kind: "stage" }),
    noticeWave(
      planWave("asks", { stage: "blocked", reason: "gates", detail: "the gate exited 1" }),
      { kind: "stage" },
      { kind: "note", by: "orchestrator", taskId: null, text: "May the wave be retried?\nProblem: It cost $13.36 so far.\nOptions:\n- Retry (recommended)" },
    ),
    noticeWave(planWave("lost", { interrupted: true }), { kind: "stage" }),
    noticeWave(
      planWave("news", {}),
      { kind: "note", by: "retry", taskId: null, text: "its target passes the gates again" },
      { kind: "note", taskId: null, text: "The docs lag behind." },
      { kind: "tasks", by: "reviewer", tasks: [{ key: "fix", title: "fix: the docs" }] },
      { kind: "contract", name: "login", changes: [{ path: "contracts/login", old: "one", new: "two" }], done: ["record"], paths: ["contracts/login"], by: "another-session" },
    ),
  ];
  const tasks = [
    task({ state: "waiting_answer", running: false, question: "Which parser?" }),
    task({ id: "b10cced0-1111-4222-8333-944445555666", state: "blocked", running: false, reason: "gates", failure: "bun test (exit 1)\n(fail) the wave merges" }),
    task({ id: "1057ed00-1111-4222-8333-944445555666", wave: "lost0000-1111-4222-8333-944445555666", interrupted: true, running: false }),
  ];
  const endedScout = { id: "1a2b3c4d-1111-4222-8333-944445555666", caller: { kind: "session", id: SESSION }, state: "done", interrupted: false, concern: null, report: "RESULT: found", reportPath: "/home/me/report.md", usage: null, written: [] };
  const looked = {
    scouts: [endedScout],
    gates: [proof(), proof({ id: "f1a4e000-1111-4222-8333-944445555666", state: "flaky", failing: null })],
    plans: [
      { id: "hook-1", origin: SESSION, plan: PLAN, repo: "/home/me/git/app", branch: "master", commit: merged.to, commands: ["./deploy"], exitCode: 0, pushError: null, tail: "", log: "/home/me/hook.log" },
      { id: "hook-2", origin: SESSION, plan: PLAN, repo: "/home/me/git/app", branch: "master", commit: merged.to, commands: [], exitCode: 0, pushError: null, tail: "", log: "/home/me/push.log" },
    ],
    brainstorm: [planView({ architect: { ...planView().architect!, turns: [{ id: "turn-2", at, origin: SESSION, state: "done", error: null, specifications: [], proposals: [], goalConflicts: [] }] } })],
  };

  const pending = pendingNotices(tasks, waves, looked, SESSION, namespaceNotices);
  const peerWave = waveFold({ origin: "another-session", merge: merged, title: "fix: a failed login" });
  const openWork = [{ repo: peerWave.repo, branch: peerWave.target, since: "2025-01-02T10:00:00.000Z" }];
  const peers = peerNotices(SESSION, openWork, waves, { tasks: [], waves: [{ fold: peerWave, events: [] } as unknown as WaveFile] });
  return [...pending, ...peers, ...foldedNotices(SESSION, pending.slice(0, 2))].map(({ brief, card }) => ({ brief, title: card.title, tone: card.tone }));
}

/** An answer's shape: its version and each key path (`waves[].tasks[].key`) to the JSON types seen there, sorted and joined by `|`. */
export type AnswerShape = { version: number; paths: Record<string, string> };
/** The shape file `answer-shapes.json`: one shape per action. */
export type AnswerShapes = Record<string, AnswerShape>;

const jsonType = (value: unknown): string => (value === null ? "null" : Array.isArray(value) ? "array" : typeof value);

const sortedByKey = <T>(record: Record<string, T>): Record<string, T> => Object.fromEntries(Object.entries(record).sort(([a], [b]) => a.localeCompare(b)));

/** Every key path of a JSON answer to its types; the elements of an array merge into one shape under `[]`. */
export function answerPaths(answer: unknown): Record<string, string> {
  const typesByPath = new Map<string, Set<string>>();
  const visit = (value: unknown, path: string) => {
    if (path !== "") typesByPath.set(path, (typesByPath.get(path) ?? new Set()).add(jsonType(value)));
    if (Array.isArray(value)) for (const element of value) visit(element, `${path}[]`);
    else if (value !== null && typeof value === "object") for (const [key, child] of Object.entries(value)) visit(child, path === "" ? key : `${path}.${key}`);
  };
  visit(answer, "");
  return sortedByKey(Object.fromEntries([...typesByPath].map(([path, types]) => [path, [...types].sort().join("|")])));
}

/** The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. */
export function sampleShapes(samples: AnswerSamples): AnswerShapes {
  const published = JSON.parse(JSON.stringify(samples)) as AnswerSamples;
  const versionOf = (answer: AnswerSamples[keyof AnswerSamples]): number => ("version" in answer ? answer.version : ANSWER_VERSIONS["workspaces.get"]);
  return sortedByKey(Object.fromEntries(Object.entries(published).map(([action, answer]) => [action, { version: versionOf(answer), paths: answerPaths(answer) }])));
}

/**
 * The shape file after regenerating it from the samples' shapes (contract `answer-version`):
 * - Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
 * - Raised version, or an action not committed yet: the samples' shape replaces the entry
 * - Lowered version: refused
 */
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes {
  const regenerated = Object.entries(fresh).map(([action, shape]): [string, AnswerShape] => {
    const kept = committed[action];
    if (kept === undefined || shape.version > kept.version) return [action, shape];
    if (shape.version < kept.version) throw new Error(`${action}: version ${shape.version} is below the committed ${kept.version}; a version is only raised`);
    return [action, { version: kept.version, paths: sortedByKey({ ...shape.paths, ...kept.paths }) }];
  });
  return sortedByKey(Object.fromEntries(regenerated));
}
