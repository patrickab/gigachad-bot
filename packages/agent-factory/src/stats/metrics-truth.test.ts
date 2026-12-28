/**
 * The factory's numbers against the truth on disk: every cost, count and per-task number of waves.list,
 * plans.report, the plan card and the brainstorm graph equals a sum this file makes over the fixture
 * home's session files on its own, sharing no code with `metrics.ts`; a removed session file shows as unknown.
 * - The fixture: a building wave (orchestrator, reviewer mid-review, two coders, a documenter, a wave and a task
 *   scout), an ended wave inside the listing window and one outside it with its kept record, a cancelled wave, a
 *   fast-lane task, a session scout, two plans (one landed, with an architect turn, a scout and
 *   a scout started before the listing window)
 * - A third plan: a store in a second repository named like the landed plan's (`plan-landed`) but claimed by the
 *   plan record `plan-other`, with a building wave: its own plan row, keyed by its brainstorm plan
 * - The task times a wave keeps have a wave of their own (`timedWave`): a two-round session with message times, whose
 *   figures the test takes from the file
 * - A wave task's handed review entry is the wave reviewer's call, never the task's: the ledger leaves it out
 */
import { expect, setSystemTime } from "bun:test";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { appendArchitectEvent, architectDir } from "../plan/architect.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import type { FactoryCard } from "../base/card.ts";
import { callAction } from "../core.ts";
import { git } from "../base/base-test-kit.ts";
import { TASK_ENTRY, writeSession, type Listing } from "../task/core-test-kit.ts";
import { planCard } from "../views/plan-card.ts";
import { sessionTree } from "../views/view-fixtures.ts";
import type { FactoryTree, TreeRow } from "../views/view-rows.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { WAVES_LIST_FULL_PARTS, type Insights, type State, type TaskRole, type Unknown, type WaveView } from "../answers.ts";
import { orchestratorHome } from "../wave/orchestrator.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { writeTask } from "../task/tasks.ts";
import { caseDir, commit, endedScout, seedAgentRecord, seedOrchestratorRecord, sessionCall, useWaveFixture, writeJsonl } from "../wave/wave-test-kit.ts";
import { recordWaveKept } from "../wave/wave-kept.ts";
import { appendWaveEvent, createWave, readWave, RECENT_WAVES_MS, wavePath, waveReviewsDir } from "../wave/wave-store.ts";

const test = useWaveFixture();

const MINUTE_MS = 60_000;
const PRECISION_DIGITS = 9;
const TOLERANCE = 10 ** -PRECISION_DIGITS;
const REVIEWER = { tier: "small" as const, model: "test/reviewer", thinking: null };

type Entry = { type: string; customType?: string; usage?: { cost: { total: number } }; message?: { role: string; usage?: { cost: { total: number } } }; data?: { usage?: { cost: number } } };

const entriesOf = (path: string): Entry[] =>
  readFileSync(path, "utf8")
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line) as Entry);

/** The dollars of the entries' own model calls: assistant messages and `usage` entries. */
function entriesCost(entries: readonly Entry[]): number {
  const callCost = (entry: Entry) => {
    if (entry.type === "usage") return entry.usage!.cost.total;
    const isAssistantCall = entry.type === "message" && entry.message!.role === "assistant" && entry.message!.usage !== undefined;
    return isAssistantCall ? entry.message!.usage!.cost.total : 0;
  };
  return entries.reduce((sum, entry) => sum + callCost(entry), 0);
}

const fileCost = (path: string): number => entriesCost(entriesOf(path));

const usageOf = (cost: number) => ({ input: 10, output: 1, cacheRead: 5, cacheWrite: 0, cost });

/** One agent's truth: whose it is (a wave's id, a plan store for its own agents, `tasks` outside a wave, `scouts` the session's own) and its dollars. */
type Truth = { owner: string; cost: number };

/** What the fixture holds, each number summed from its files. */
type Home = {
  origin: string;
  /** The brainstorm repository's folder: the first part of a plan row's key. */
  brainstormKey: string;
  stores: { landed: string; open: string; other: string };
  planRecords: { landed: string; open: string; other: string };
  waves: { building: string; recent: string; old: string; cancelled: string; other: string };
  truths: Truth[];
  /** Per wave, per task key: its own run, its scouts and its review records. */
  taskCosts: Record<string, Record<string, number>>;
  counts: Record<string, { done: number; total: number }>;
  /** The landed plan's done tasks, each its cost and its time (first state to done). */
  landedDoneTasks: { cost: number; time: number }[];
  landedPlanTime: number;
  reviewerFiles: { wave: string; path: string }[];
  /** The agents outside the listing window: the old wave's and the landed plan's early scout (its run's id). */
  outsideWindow: { wave: string; scout: string };
  /** A building coder's session file, its run's id and its dollars. */
  removable: { path: string; id: string; owner: string; cost: number };
};

const owned = (home: Home, owners: readonly string[]) => home.truths.filter((truth) => owners.includes(truth.owner)).reduce((sum, truth) => sum + truth.cost, 0);
const total = (home: Home) => owned(home, [...new Set(home.truths.map((truth) => truth.owner))]);
const landedPlanCost = (home: Home) => owned(home, [home.waves.recent, home.waves.old, home.stores.landed]);
const openPlanCost = (home: Home) => owned(home, [home.waves.building]);
const otherPlanCost = (home: Home) => owned(home, [home.waves.other]);
const waveIds = (home: Home) => Object.values(home.waves);

async function truthHome(): Promise<Home> {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
  const now = Date.now();
  const ago = (minutes: number) => new Date(now - minutes * MINUTE_MS).toISOString();
  const beforeWindow = (minutes: number) => ago((2 * RECENT_WAVES_MS) / MINUTE_MS + minutes);
  const origin = `session-truth-${crypto.randomUUID()}`;
  // Unique per case: plan worktrees are named by the repository's folder and the plan.
  const repo = join(caseDir, `repo-${crypto.randomUUID().slice(0, 8)}`);
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", "gates: []\n", "init");
  const otherRepo = join(caseDir, `other-${crypto.randomUUID().slice(0, 8)}`);
  mkdirSync(otherRepo);
  git(otherRepo, "init", "--quiet", "-b", "main");
  commit(otherRepo, "factory.yaml", "gates: []\n", "init");
  const landed = (await createPlanStore(repo, "plan-landed", repo, undefined)).plan;
  const open = (await createPlanStore(repo, "plan-open", repo, undefined)).plan;
  // Named like the landed plan's store after the slash, claimed by another plan record of the same brainstorm.
  const other = (await createPlanStore(otherRepo, "plan-landed", repo, undefined)).plan;
  const brainstorm = await openBrainstorm(repo);
  const planRecordOf = async (planName: string, store: string) => {
    const record = await brainstorm.logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
    await brainstorm.logs.plan.edit(record.id, { factory_plans: [store] }, "factory", record.seq);
    return record.id;
  };
  const planRecords = { landed: await planRecordOf("plan-landed", landed), open: await planRecordOf("plan-open", open), other: await planRecordOf("plan-other", other) };
  await markBrainstormSession(origin, repo);

  const truths: Truth[] = [];
  const taskCosts: Home["taskCosts"] = {};
  const counts: Home["counts"] = {};
  const own = (owner: string, path: string) => truths.push({ owner, cost: fileCost(path) });

  const declare = async (tag: string, plan: string | null, createdAt: string, goal?: string) => {
    const id = crypto.randomUUID();
    await createWave({ id, repo, tag, plan, ...(goal === undefined ? {} : { goal }), title: `feat: ${tag}`, request: "r", branch: `main-${tag.replace("/", "-")}`, target: "main", base: "abc", origin, createdAt, overrides: {} });
    return id;
  };
  const stateAt = (timestamp: string, state: State) => ({ type: "custom", customType: "factory-state", timestamp, data: { state, round: 1, reason: "" } });
  const handedReview = (timestamp: string, cost: number) => ({ type: "custom", customType: "factory-review", timestamp, data: { round: 1, status: "ok", approved: true, findings: [], model: null, sessionFile: null, wallMs: 1000, usage: usageOf(cost) } });
  const taskEntry = (timestamp: string, lane?: "fast") => ({ ...TASK_ENTRY, timestamp, data: { ...TASK_ENTRY.data, settings: { ...TASK_ENTRY.data.settings, ...(lane === undefined ? {} : { lane }) } } });
  const recordOf = (key: string, wave: string | null, plan: string | null, createdAt: string) => ({ id: crypto.randomUUID(), repo, branch: `task-${key}`, title: `feat: ${key}`, sessionId: `session-${crypto.randomUUID()}`, sessionDir: join(caseDir, "sessions"), createdAt, tag: "truth/t", plan, wave, origin, start: "" });

  /** Adds the wave's tasks, each with its session of `entries` (its first entry the task's start); answers each task's id and session file by key. */
  type TaskPlan = { key: string; role?: TaskRole; entries: object[] };
  const addTasks = async (wave: string, plan: string | null, tasks: TaskPlan[]) => {
    const records = tasks.map((task) => ({ task, record: recordOf(task.key, wave, plan, (task.entries[0] as { timestamp: string }).timestamp) }));
    const specs = records.map(({ task, record }) => ({ key: task.key, title: record.title, request: `do ${task.key}`, after: [], ...(task.role === undefined ? {} : { role: task.role }), id: record.id }));
    await appendWaveEvent(wave, { kind: "tasks", tasks: specs });
    const added: Record<string, { id: string; path: string }> = {};
    for (const { task, record } of records) {
      await writeTask(record);
      const path = writeSession(record, task.entries);
      await appendWaveEvent(wave, { kind: "task", key: task.key, taskId: record.id, sessionId: record.sessionId });
      own(wave, path);
      added[task.key] = { id: record.id, path };
    }
    return added;
  };
  const taskReview = (wave: string, at: string, key: string, taskId: string, cost: number) =>
    appendWaveEvent(wave, { kind: "task_review", round: 1, at, sessionId: wave, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: usageOf(cost), wallMs: 1000, key, taskId, tree: "tree", base: "abc", change: "change", contracts: null });
  const waveReview = (wave: string, at: string, cost: number) => appendWaveEvent(wave, { kind: "review", round: 1, at, sessionId: wave, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: usageOf(cost), wallMs: 2000 });
  const reviewerFile = async (wave: string, entries: object[]) => {
    const path = writeJsonl(join(waveReviewsDir(wave), `0_${wave}.jsonl`), entries);
    await seedAgentRecord(`reviewer:${wave}`, "reviewer", { kind: "wave", id: wave }, { dir: waveReviewsDir(wave), id: wave });
    own(wave, path);
    return path;
  };
  const stage = (wave: string, at: string, to: "building" | "merged" | "cancelled") => appendWaveEvent(wave, { at, kind: "stage", stage: to, reason: null });

  // The building wave of the open plan.
  const building = await declare("truth/building", open, ago(60), "GOAL");
  const orchestrator = orchestratorHome(building);
  const orchestratorPrompt = { type: "message", timestamp: ago(59), message: { role: "user", content: [{ type: "text", text: "A wave needs orchestrating" }] } };
  own(building, writeJsonl(join(orchestrator.dir, `0_${orchestrator.sessionId}.jsonl`), [orchestratorPrompt, sessionCall(ago(59), 0.31), sessionCall(ago(58), 0.17)]));
  await seedOrchestratorRecord(building);
  await stage(building, ago(57), "building");
  const buildingTasks = await addTasks(building, open, [
    { key: "a", entries: [taskEntry(ago(56)), stateAt(ago(56), "running"), sessionCall(ago(55), 0.23), sessionCall(ago(54), 0.05, "cache_warm"), stateAt(ago(50), "reviewing"), handedReview(ago(48), 0.13), stateAt(ago(47), "done")] },
    { key: "b", entries: [taskEntry(ago(46)), stateAt(ago(46), "running"), sessionCall(ago(45), 0.41), stateAt(ago(40), "reviewing")] },
    { key: "docs", role: "documenter", entries: [taskEntry(ago(39)), stateAt(ago(39), "running"), sessionCall(ago(38), 0.07)] },
  ]);
  const taskScout = await endedScout({ kind: "task", id: buildingTasks.a!.id }, repo, open, ago(53), [sessionCall(ago(53), 0.03)]);
  own(building, taskScout);
  own(building, await endedScout({ kind: "wave", id: building }, repo, open, ago(57), [sessionCall(ago(57), 0.02)]));
  await taskReview(building, ago(48), "a", buildingTasks.a!.id, 0.13);
  // Mid-review of b: the reviewer's session holds a call no review record has yet.
  await reviewerFile(building, [sessionCall(ago(48), 0.13), sessionCall(ago(39), 0.09)]);
  taskCosts[building] = { a: fileCost(buildingTasks.a!.path) + fileCost(taskScout) + 0.13, b: fileCost(buildingTasks.b!.path), docs: fileCost(buildingTasks.docs!.path) };
  counts[building] = { done: 1, total: 3 };

  // The other plan's building wave.
  const otherWave = await declare("truth/other", other, ago(35));
  await stage(otherWave, ago(34), "building");
  const otherTasks = await addTasks(otherWave, other, [{ key: "o", entries: [taskEntry(ago(33)), stateAt(ago(33), "running"), sessionCall(ago(32), 0.17)] }]);
  taskCosts[otherWave] = { o: fileCost(otherTasks.o!.path) };
  counts[otherWave] = { done: 0, total: 1 };

  // The landed plan: an ended wave inside the listing window and one outside it.
  const endedWave = async (tag: string, at: (minutes: number) => string, costs: { work: number; taskReview: number; review: number }) => {
    const wave = await declare(tag, landed, at(120));
    await stage(wave, at(116), "building");
    const tasks = await addTasks(wave, landed, [{ key: "t", entries: [taskEntry(at(114)), stateAt(at(114), "running"), sessionCall(at(113), costs.work), stateAt(at(100), "reviewing"), handedReview(at(99), costs.taskReview), stateAt(at(98), "done")] }]);
    await taskReview(wave, at(99), "t", tasks.t!.id, costs.taskReview);
    await waveReview(wave, at(95), costs.review);
    const reviewer = await reviewerFile(wave, [sessionCall(at(99), costs.taskReview), sessionCall(at(95), costs.review)]);
    await stage(wave, at(90), "merged");
    // A wave must end before the window as its index entry (the time of its latest event, the kept one) says.
    setSystemTime(new Date(at(90)));
    await recordWaveKept(wave);
    setSystemTime();
    taskCosts[wave] = { t: fileCost(tasks.t!.path) + costs.taskReview };
    counts[wave] = { done: 1, total: 1 };
    const doneTask = { cost: taskCosts[wave].t!, time: Date.parse(at(98)) - Date.parse(at(114)) };
    return { wave, reviewer, doneTask };
  };
  const recent = await endedWave("truth/recent", ago, { work: 0.37, taskReview: 0.11, review: 0.19 });
  const old = await endedWave("truth/old", beforeWindow, { work: 0.29, taskReview: 0.08, review: 0.14 });
  await appendArchitectEvent(landed, { kind: "turn", id: "turn-1", origin });
  const architectPrompt = { type: "message", timestamp: ago(130), message: { role: "user", content: [{ type: "text", text: "plan" }] } };
  own(landed, writeJsonl(join(architectDir(landed), "turn-1", "0_architect.jsonl"), [architectPrompt, sessionCall(ago(129), 0.53)]));
  await seedAgentRecord(`architect:${landed}`, "architect", { kind: "plan", id: landed }, { dir: join(architectDir(landed), "turn-1"), id: "architect" });
  await appendArchitectEvent(landed, { kind: "end", id: "turn-1", state: "done", decisions: [], specifications: [] });
  own(landed, await endedScout({ kind: "plan", id: landed }, repo, landed, ago(128), [sessionCall(ago(128), 0.04)]));
  const earlyScout = await endedScout({ kind: "plan", id: landed }, repo, landed, beforeWindow(125), [sessionCall(beforeWindow(125), 0.05)]);
  own(landed, earlyScout);
  await appendPlanEvent(landed, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });

  // A cancelled wave outside any plan.
  const cancelled = await declare("truth/cancelled", null, ago(200));
  await stage(cancelled, ago(195), "building");
  await addTasks(cancelled, null, [{ key: "c", entries: [taskEntry(ago(194)), stateAt(ago(194), "running"), sessionCall(ago(193), 0.06), stateAt(ago(185), "cancelled")] }]);
  await stage(cancelled, ago(180), "cancelled");
  await recordWaveKept(cancelled);
  counts[cancelled] = { done: 0, total: 0 };

  // The session's fast-lane task and its own scout.
  const fastTask = recordOf("fast", null, null, ago(30));
  await writeTask(fastTask);
  const fastPath = writeSession(fastTask, [taskEntry(ago(30), "fast"), stateAt(ago(30), "running"), sessionCall(ago(29), 0.21), stateAt(ago(25), "merging"), stateAt(ago(23), "done")]);
  own("tasks", fastPath);
  own("scouts", await endedScout({ kind: "session", id: origin }, repo, null, ago(20), [sessionCall(ago(20), 0.01)]));

  return {
    origin,
    brainstormKey: basename(repo),
    stores: { landed, open, other },
    planRecords,
    waves: { building, recent: recent.wave, old: old.wave, cancelled, other: otherWave },
    truths,
    taskCosts,
    counts,
    landedDoneTasks: [old.doneTask, recent.doneTask],
    landedPlanTime: Date.parse(ago(90)) - Date.parse(beforeWindow(120)),
    outsideWindow: { wave: old.wave, scout: `scout:${basename(dirname(dirname(earlyScout)))}` },
    reviewerFiles: [recent, old].map(({ wave, reviewer }) => ({ wave, path: reviewer })),
    removable: { path: buildingTasks.b!.path, id: `coder:${buildingTasks.b!.id}`, owner: building, cost: fileCost(buildingTasks.b!.path) },
  };
}

type Graph = { nodes: { id: string; cost: number | null }[] };
type GraphListing = Listing & { brainstorm: { graph: Graph }; cost: number | null; unknown: Unknown[] };
type ReportTask = { key: string; cost: number | null };
type PlanReport = { cost: number | null; waves: { id: string; cost: number | null; tasks: ReportTask[] }[]; unknown: Unknown[] };
type Check = [name: string, actual: number | null | undefined, expected: number];

const LISTED_PARTS = [...WAVES_LIST_FULL_PARTS, "cost"] as const;
const list = async (home: Home, params: object = {}) => (await callAction("waves.list", { origin: home.origin, parts: LISTED_PARTS, ...params })) as unknown as GraphListing;
const report = async (store: string) => (await callAction("plans.report", { plan: store })) as PlanReport;
const allRows = (rows: readonly TreeRow[]): TreeRow[] => rows.flatMap((row) => [row, ...allRows(row.rows)]);
const treeRow = (tree: FactoryTree, id: string) => allRows([...tree.now, ...tree.plans, ...tree.history]).find((row) => row.id.endsWith(`/${id}`));
const isClose = ([, actual, expected]: Check) => typeof actual === "number" && Math.abs(actual - expected) < TOLERANCE;

/** The numbers of one `waves.list` answer, and of the tree over the same waves, against the home's truths. */
function listingChecks(home: Home, name: string, listing: GraphListing, tree: FactoryTree): Check[] {
  const { header } = tree;
  const { rows, foot, totals } = listing.agents;
  const totalsCost = totals.reduce((sum, entry) => sum + (entry.cost ?? 0), 0);
  const totalsCount = totals.reduce((sum, entry) => sum + entry.count, 0);
  const footChecks = foot.flatMap((entry): Check[] => {
    const ofType = rows.filter((row) => row.type === entry.type);
    return [
      [`${name}: foot ${entry.type} count`, entry.count, ofType.length],
      [`${name}: foot ${entry.type} cost`, entry.cost, ofType.reduce((sum, row) => sum + row.usage!.cost, 0)],
      [`${name}: foot ${entry.type} time`, entry.time, ofType.reduce((sum, row) => sum + row.time!, 0)],
    ];
  });
  const footTypes = new Set(foot.map((entry) => entry.type));
  const { perTask } = header;
  const done = home.landedDoneTasks;
  const graphCost = (id: string) => listing.brainstorm.graph.nodes.find((node) => node.id === id)?.cost;
  const waveChecks = waveIds(home).flatMap((id): Check[] => {
    const row = treeRow(tree, `wave:${id}`);
    return [
      [`${name}: wave ${id} cost`, row?.cost, owned(home, [id])],
      [`${name}: wave ${id} done`, row?.count?.done, home.counts[id]!.done],
      [`${name}: wave ${id} total`, row?.count?.total, home.counts[id]!.total],
    ];
  });
  return [
    [`${name}: header cost`, header.cost, total(home)],
    [`${name}: cost`, listing.cost, total(home)],
    [`${name}: agents totals cost`, totalsCost, total(home)],
    [`${name}: agents totals count`, totalsCount, home.truths.length],
    ...footChecks,
    [`${name}: foot types`, rows.filter((row) => !footTypes.has(row.type)).length, 0],
    ...waveChecks,
    [`${name}: landed plan row cost`, treeRow(tree, `plan:${home.brainstormKey}/plan-landed`)?.cost, landedPlanCost(home)],
    [`${name}: open plan row cost`, treeRow(tree, `plan:${home.brainstormKey}/plan-open`)?.cost, openPlanCost(home)],
    [`${name}: other plan row cost`, treeRow(tree, `plan:${home.brainstormKey}/plan-other`)?.cost, otherPlanCost(home)],
    [`${name}: graph landed plan cost`, graphCost(home.planRecords.landed), landedPlanCost(home)],
    [`${name}: graph open plan cost`, graphCost(home.planRecords.open), openPlanCost(home)],
    [`${name}: graph other plan cost`, graphCost(home.planRecords.other), otherPlanCost(home)],
    [`${name}: per-task window`, perTask.window.kind === "plans" ? perTask.window.n : null, 10],
    [`${name}: per-task plans`, perTask.plans, 1],
    [`${name}: per-task tasks`, perTask.tasks, done.length],
    [`${name}: cost per task`, perTask.cost, done.reduce((sum, task) => sum + task.cost, 0) / done.length],
    [`${name}: time per task`, perTask.time, done.reduce((sum, task) => sum + task.time, 0) / done.length],
    [`${name}: all-in cost per task`, perTask.allInCost, landedPlanCost(home) / done.length],
    [`${name}: plan time per task`, perTask.throughput, home.landedPlanTime / done.length],
  ];
}

function reportChecks(home: Home, store: string, planReport: PlanReport, planCost: number): Check[] {
  const waveChecks = planReport.waves.flatMap((wave): Check[] => [
    [`report ${store}: wave ${wave.id} cost`, wave.cost, owned(home, [wave.id])],
    ...wave.tasks.map((task): Check => [`report ${store}: task ${wave.id}/${task.key} cost`, task.cost, home.taskCosts[wave.id]![task.key]!]),
  ]);
  return [[`report ${store}: cost`, planReport.cost, planCost], ...waveChecks];
}

test("every cost, count and per-task number equals an independent sum over the session files", async () => {
  const home = await truthHome();
  const windowed = await list(home);
  const all = await list(home, { all: true });
  const windowedTree = await sessionTree(home.origin);
  const allTree = await sessionTree(home.origin, { isWholeHistory: true });
  expect(windowed.waves.map((wave) => wave.id)).not.toContain(home.waves.old);
  expect(all.waves.map((wave) => wave.id)).toContain(home.waves.old);
  const landedReport = await report(home.stores.landed);
  const openReport = await report(home.stores.open);
  const otherReport = await report(home.stores.other);
  const card: FactoryCard = await planCard(home.stores.landed, { waves: [], ownerNotes: 0 });
  const reviewerChecks = await Promise.all(
    home.reviewerFiles.map(async ({ wave, path }): Promise<Check> => {
      const { wave: view } = (await callAction("waves.get", { id: wave })) as { wave: WaveView & { taskReviews: { usage: { cost: number } }[] } };
      const recorded = [...view.taskReviews, ...view.reviews].reduce((sum, review) => sum + review.usage.cost, 0);
      return [`reviewer records of ${wave}`, recorded, fileCost(path)];
    }),
  );
  const checks: Check[] = [
    ...listingChecks(home, "{origin}", windowed, windowedTree),
    ...listingChecks(home, "{origin, all}", all, allTree),
    ...reportChecks(home, home.stores.landed, landedReport, landedPlanCost(home)),
    ...reportChecks(home, home.stores.open, openReport, openPlanCost(home)),
    ...reportChecks(home, home.stores.other, otherReport, otherPlanCost(home)),
    ["plan card cents", card.cost, Math.round(landedPlanCost(home) * 100)],
    ...reviewerChecks,
  ];
  expect(checks.filter((check) => !isClose(check))).toEqual([]);
  const isOutsideWindow = (row: { id: string; wave: string | null }) => row.wave === home.outsideWindow.wave || row.id === home.outsideWindow.scout;
  expect(all.agents.rows.filter(isOutsideWindow)).toHaveLength(3);
  expect(windowed.agents.rows.filter(isOutsideWindow)).toEqual([]);
  expect([windowed.agents.rows.length, all.agents.rows.length]).toEqual([home.truths.length - 3, home.truths.length]);
  expect([windowedTree.unknown, allTree.unknown]).toEqual([[], []]);
  expect([windowed.unknown, all.unknown, landedReport.unknown, openReport.unknown, otherReport.unknown]).toEqual([[], [], [], [], []]);
});

test("a removed session file is an unknown named in every answer, its run left out of the sums", async () => {
  const home = await truthHome();
  rmSync(home.removable.path);
  const remaining = total(home) - home.removable.cost;
  const missing = expect.arrayContaining([expect.objectContaining({ kind: "agent", id: home.removable.id })]);
  const listing = await list(home);
  const tree = await sessionTree(home.origin);
  const openReport = await report(home.stores.open);
  const { unknown: waveUnknown } = (await callAction("waves.get", { id: home.removable.owner })) as { unknown: Unknown[] };
  expect([listing.unknown, tree.unknown, openReport.unknown, waveUnknown]).toEqual([missing, missing, missing, missing]);
  const checks: Check[] = [
    ["header cost", tree.header.cost, remaining],
    ["cost", listing.cost, remaining],
  ];
  expect(checks.filter((check) => !isClose(check))).toEqual([]);
});

/** A merged wave of one task that a review sent back once, recorded as kept; its id and the task's session file. */
async function timedWave(): Promise<{ wave: string; path: string }> {
  const repo = join(caseDir, `timed-${crypto.randomUUID().slice(0, 8)}`);
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", "gates: []\n", "init");
  const startMs = Date.now() - 60 * MINUTE_MS;
  const at = (seconds: number) => new Date(startMs + seconds * 1000).toISOString();
  const custom = (seconds: number, customType: string, data: object) => ({ type: "custom", customType, timestamp: at(seconds), data });
  const user = (seconds: number) => ({ type: "message", timestamp: at(seconds), message: { role: "user", content: [{ type: "text", text: "go" }] } });
  const call = (from: number, to: number, cost: number, toolCallIds: string[]) => ({
    type: "message",
    timestamp: at(to),
    message: { role: "assistant", timestamp: Date.parse(at(from)), content: toolCallIds.map((id) => ({ type: "toolCall", id, name: "bash", arguments: {} })), usage: { input: 10, output: 1, cacheRead: 5, cacheWrite: 0, cost: { total: cost } } },
  });
  const result = (seconds: number, toolCallId: string) => ({ type: "message", timestamp: at(seconds), message: { role: "toolResult", toolCallId, toolName: "bash", content: [], isError: false } });
  const entries = [
    { ...TASK_ENTRY, timestamp: at(0) },
    custom(0, "factory-round", { round: 1, trigger: "start" }), custom(0, "factory-state", { state: "running", round: 1, reason: "" }),
    // Two calls side by side: 7 s of tool time.
    user(1), call(2, 10, 0.25, ["a", "b"]), result(13, "a"), result(17, "b"), call(18, 20, 0.5, []), sessionCall(at(22), 0.0625, "cache_warm"),
    custom(30, "factory-state", { state: "reviewing", round: 1, reason: "" }),
    custom(50, "factory-round", { round: 2, trigger: "review" }), custom(50, "factory-state", { state: "running", round: 2, reason: "" }),
    // A call its turn's end cut off counts no time.
    user(51), call(52, 60, 0.125, ["c"]),
    custom(70, "factory-state", { state: "reviewing", round: 2, reason: "" }), custom(100, "factory-state", { state: "done", round: 2, reason: "" }),
  ];
  const wave = crypto.randomUUID();
  await createWave({ id: wave, repo, tag: "truth/timed", plan: null, title: "feat: timed", request: "r", branch: "main-timed", target: "main", base: "abc", origin: "s", createdAt: at(0), overrides: {} });
  await appendWaveEvent(wave, { at: at(0), kind: "stage", stage: "building", reason: null });
  const record = { id: crypto.randomUUID(), repo, branch: "task-t", title: "feat: t", sessionId: `session-${crypto.randomUUID()}`, sessionDir: join(caseDir, "sessions"), createdAt: at(0), tag: "truth/t", plan: null, wave, origin: "s", start: "" };
  await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "t", title: record.title, request: "do t", after: [], id: record.id }] });
  await writeTask(record);
  const path = writeSession(record, entries);
  await appendWaveEvent(wave, { kind: "task", key: "t", taskId: record.id, sessionId: record.sessionId });
  for (const [round, seconds] of [[1, 45], [2, 80]] as const) {
    await appendWaveEvent(wave, { kind: "task_review", round, at: at(seconds), sessionId: wave, agent: REVIEWER, verdict: round === 1 ? "rejected" : "approved", status: "ok", findings: [], usage: usageOf(0.01), wallMs: 1000, key: "t", taskId: record.id, tree: "tree", base: "abc", change: "change", contracts: null });
  }
  await appendWaveEvent(wave, { at: at(110), kind: "stage", stage: "merged", reason: null });
  await recordWaveKept(wave);
  return { wave, path };
}

test("the task times a wave keeps equal its session file's, and a table kept without them still reads", async () => {
  const { wave, path } = await timedWave();
  type TimedEntry = Entry & { timestamp: string; message?: { timestamp?: number; toolCallId?: string; content: { id?: string }[] } };
  const entries = entriesOf(path) as TimedEntry[];
  const endOf = (entry: TimedEntry) => Date.parse(entry.timestamp);
  const calls = entries.filter((entry) => entry.message?.role === "assistant");
  const modelMs = calls.reduce((sum, call) => sum + endOf(call) - call.message!.timestamp!, 0);
  const toolsMs = calls.reduce((sum, call) => {
    const callIds = call.message!.content.map((part) => part.id);
    const results = entries.filter((entry) => entry.message?.role === "toolResult" && callIds.includes(entry.message.toolCallId));
    return sum + Math.max(endOf(call), ...results.map(endOf)) - endOf(call);
  }, 0);
  const [firstStart, secondStart] = entries.flatMap((entry, index) => (entry.customType === "factory-round" ? [index] : [])) as [number, number];
  const [firstAt, secondAt] = [entries[firstStart]!.timestamp, entries[secondStart]!.timestamp];
  const times = async () => ((await callAction("insights", { wave })) as Insights).taskTimes[0]!;

  expect(await times()).toMatchObject({
    modelMs,
    toolsMs,
    reviewMs: (45 - 30 + 80 - 70) * 1000,
    rounds: [
      { round: 1, cause: "start", startedAt: firstAt, endedAt: secondAt, cost: entriesCost(entries.slice(firstStart, secondStart)), discarded: true },
      { round: 2, cause: "review", startedAt: secondAt, endedAt: entries.at(-1)!.timestamp, cost: entriesCost(entries.slice(secondStart)), discarded: false },
    ],
  });

  const withoutTime = (line: string) => (line.includes('"kind":"kept"') ? JSON.stringify(JSON.parse(line, (key, value) => (key === "time" && value?.rounds !== undefined ? undefined : value))) : line);
  writeFileSync(wavePath(wave), readFileSync(wavePath(wave), "utf8").split("\n").map(withoutTime).join("\n"));
  // Without the kept fold, which the unchanged sequence number would leave current.
  rmSync(wavePath(wave).replace(/jsonl$/, "fold"));
  const unknown = { startedAt: null, endedAt: null, cost: null };
  expect(await times()).toMatchObject({ modelMs: null, toolsMs: null, reviewMs: null, rounds: [{ round: 1, cause: "start", ...unknown }, { round: 2, cause: "review", ...unknown }] });
});
