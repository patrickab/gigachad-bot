/**
 * The factory tree's input (`treeInput`, contract wave-metrics-specification-40/assembly): the one assembly of
 * `waves.list` and the Pi widget over a listing's wave looks, with the session's agents outside waves, its brainstorm,
 * its ended waves as kept folds, the plans with their map reports and identities, the open workspaces. `noticeInputs`: what the notifier
 * judges for a session, and its tree's input when the session draws it.
 * - A final wave without a kept record is computed from its session files (`keptOf`); one that cannot be is `unknown`
 * - A wave this release cannot read (`UnreadableWave`) is left out with its tasks and named in `unknown`
 * - A session's task records are chosen by the task index (`indexedTasks`): only the chosen ones are read
 * - `noticeInputs` hands on the task records and waves it read; a looked wave's tasks are its look's, not read again
 * - The input goes to the plugin as JSON on every look that draws: it holds the fields `view-rows.ts` types and no more (`treeWave`, `treeFold`)
 * - Rows come from `wave-views.ts`'s builders (`coderRow`, `scoutAgentRow`) only
 */
import type { AgentRow, PlanView, Unknown, WaveDeclaration } from "../answers.ts";
import { basename } from "node:path";
import { findBrainstorm, sessionBrainstormLook } from "../plan/brainstorm.ts";
import { planNamesByStore } from "../plan/plan-store.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { planView, sessionPlanViews } from "../plan/plan-views.ts";
import { LISTED_WINDOW, type PlanIdentity, type RunsInput, type TreeFold, type TreeInput, type TreeWave } from "./view-rows.ts";
import { readMapReport, type MapReport } from "../agents/map-use.ts";
<<<<<<< a78f869bfc1300f391ea0ab0c6d1d15a2562f6d5
import { readScouts, taskLook, type TaskWave } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
=======
import { readScouts, taskLook, type TaskLook, type TaskView, type TaskWave } from "../task/task-views.ts";
>>>>>>> 27d2c682e3d861ae23020f5e07f8787354e93dd8
import { indexedTasks, tagInGroup, tasksWithIds, type IndexedTask, type TaskRecord } from "../task/tasks.ts";
import { errorText, oneLine } from "../base/util.ts";
import { waveFinal, type EndedFold, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import { listReadableWaves, planNameOf, sessionWaveFolds, UnreadableWave } from "../wave/wave-store.ts";
import { byStarted, coderRow, lookWave, scoutAgentRow, taskWave, type RunPlace, type WaveLook } from "../wave/wave-views.ts";
import { keptOf } from "../wave/wave-kept.ts";
import { listWorkspaces, workspaceView } from "../workspace/workspaces.ts";

/**
 * The agents of the Pi session `origin` that belong to no wave, by `started`: per task it started outside a wave the
 * coder and the task's scouts; the scouts the session sent itself. `records`: task records read already, those of the
 * session outside waves among them (else they are read).
 */
export async function sessionAgents(origin: string, records?: readonly TaskRecord[]): Promise<AgentRow[]> {
  const isOwnOutsideWaves = (task: IndexedTask) => isStartedOutsideWaves(task, origin);
  const ownRecords = records?.filter(isOwnOutsideWaves) ?? (await readRecords((await indexedTasks()).filter(isOwnOutsideWaves)));
  const tasks = await Promise.all(ownRecords.map(async (record) => taskAgents(record, await taskLook(record, await taskWave(record)))));
  const ownPlace: RunPlace = { origin, plan: null, wave: null, task: null };
  const ownScouts = (await readScouts({ kind: "session", id: origin })).map((scout) => scoutAgentRow(scout, ownPlace, null));
  return byStarted([...tasks.flat(), ...ownScouts]);
}

function isStartedOutsideWaves(task: IndexedTask, origin: string): boolean {
  return task.origin === origin && task.wave === null;
}

/** The records of `tasks`, oldest first. */
async function readRecords(tasks: readonly IndexedTask[]): Promise<TaskRecord[]> {
  return [...(await tasksWithIds(tasks.map((task) => task.id))).values()];
}

/** The agents of a task outside a wave, from its `look`: its coder and its scouts. */
export function taskAgents(record: TaskRecord, look: TaskLook): AgentRow[] {
  const place: RunPlace = { origin: record.origin, plan: null, wave: null, task: record.id };
  return [coderRow(record.tag, look, place, null), ...look.scouts.map((scout) => scoutAgentRow(scout, place, null))];
}

/**
 * The tree's input over a listing's wave `looks`. With `origin` its agents outside waves and its brainstorm join; with
 * `ended` too, its final waves outside `ended.shownIds` narrowed by `ended.filter` join as their kept folds
 * (`sessionEndedFolds`). `settled`: the waves the caller adds from looks of its own (the notifier's final, delivered
 * ones): their plans join. `repo`, a primary checkout: its open workspaces join, every open one without it.
 * `unreadable`: the waves the listing left out, named in `unknown`. `records`: as `sessionAgents` takes them.
 */
export async function treeInput(
  looks: WaveLook[],
  { origin, repo, ended: endedScope, window, settled = [], unreadable = [], records }: RunsScope & { repo?: string; unreadable?: readonly Unknown[] },
): Promise<TreeInput> {
  const { unknown, ...runs } = await runsInput(looks, { origin, ended: endedScope, window, settled, records });
  const brainstorm = origin === undefined ? null : await sessionBrainstormLook(origin);
  const planned = [...runs.waves.map((wave) => wave.view), ...settled, ...runs.ended, ...runs.plans.map((view) => ({ plan: view.plan }))];
  const maps = await mapReports(planned);
  const identities = await planIdentities(planned.flatMap((item) => (item.plan === null ? [] : [item.plan])));
  const workspaces = await openWorkspaces(repo);
  return { ...runs, unknown: namedOnce([...unreadable, ...unknown]), maps, planIdentities: identities, brainstorm, workspaces, at: new Date().toISOString() };
}

/** Which agents beside those of the looks join, as `treeInput` describes them. */
type RunsScope = { origin?: string; ended?: { shownIds: ReadonlySet<string>; filter: { repo?: string; tag?: string } }; window: TreeInput["window"]; settled?: readonly { plan: string | null }[]; records?: readonly TaskRecord[] };

/**
 * The part of `treeInput` with every agent and its runs: enough for the agents table and the session's cost. Reads the
 * session's agents outside waves, its ended waves' folds and the plan views; no brainstorm log, map report, plan identity or
 * workspace. `unknown`: the ended waves without a record.
 */
export async function runsInput(looks: readonly WaveLook[], { origin, ended: endedScope, window, settled = [], records }: RunsScope): Promise<RunsInput & Pick<TreeInput, "unknown">> {
  const others = origin === undefined ? [] : await sessionAgents(origin, records);
  const { ended, unknown } = origin !== undefined && endedScope !== undefined ? await sessionEndedFolds(origin, endedScope.shownIds, endedScope.filter) : { ended: [], unknown: [] };
  const plans = await treePlanViews(origin, [...looks.map((look) => look.view), ...settled, ...ended]);
  return { waves: looks.map(treeWave), ended: ended.map(treeFold), unknown, plans, others, window, at: new Date().toISOString() };
}

/** The open workspaces of the primary checkout `repo`, every open one without it. */
export async function openWorkspaces(repo: string | undefined): Promise<TreeInput["workspaces"]> {
  return Promise.all((await listWorkspaces({ repo })).map(workspaceView));
}

/** `items` with each wave or agent named once: a listing and the session's folds both name an unreadable wave. */
export function namedOnce(items: readonly Unknown[]): Unknown[] {
  return [...new Map(items.map((item) => [item.id, item])).values()];
}

function treeWave({ view, agents, runs, unknown, began, ended }: WaveLook): TreeWave {
  return { view, agents, runs, unknown, began, ended };
}

function treeFold({ id, repo, title, stage, plan, specifications, createdAt, reviews, taskReviews, kept }: EndedFold): TreeFold {
  return {
    id,
    repo,
    title,
    stage,
    plan,
    specifications,
    createdAt,
    reviews: reviews.map(({ verdict }) => ({ verdict })),
    taskReviews: taskReviews.map(({ taskId, usage }) => ({ taskId, usage })),
    kept: { runs: kept.runs, tasks: kept.tasks, began: kept.began, ended: kept.ended },
  };
}

/** Whether the wave reports to the session `origin` of the repository `repo`: its own, or a plan's declared without origin in `repo` (contract supervisor-notice-routing). */
function reportsTo(declaration: WaveDeclaration, origin: string, repo: string | null): boolean {
  if (declaration.origin === origin) return true;
  return declaration.origin === null && declaration.plan !== null && declaration.repo === repo;
}

/**
 * What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and with
 * `hasTree` its tree's input as `waves.list {origin}` builds it (`treeInput`). Its own work is what it started and declared, and the
 * origin-less plan waves of `repo` with their tasks (`reportsTo`). Only those records and the peers' are read; the ids in
 * `skip` not even those (the notifier's finished, delivered ones), but for the session's tasks outside waves when
 * the tree shows their agents.
 * - `tasks`, `waves`: the views of its tasks and the looks of its waves in `listReadableWaves()`'s default scope, a wave with
 *   whether it builds stuck and its log
 * - `tree`: those looks; a final wave out of the scope comes as its kept fold; null without `hasTree`. `settled`: the waves in `skip.waves` still
 *   in the scope, whose looks the caller keeps and adds to the tree
 * - `peers`: the other sessions' work on the repositories of its own, the tasks in `skip.peers` (final when read before) left out
 */
export async function noticeInputs(
  origin: string,
  skip: { tasks?: ReadonlySet<string>; waves?: ReadonlySet<string>; peers?: ReadonlySet<string> } = {},
  repo: string | null = null,
  hasTree = false,
): Promise<{ tasks: TaskView[]; waves: WaveLook[]; tree: TreeInput | null; settled: string[]; peers: { tasks: TaskView[]; waves: WaveFile[] } }> {
  const allTasks = await indexedTasks();
  const { waves: all, unreadable } = await listReadableWaves();
  const ownFiles = all.filter((file) => reportsTo(file.declaration, origin, repo)).map((file) => file.declaration);
  const ownWaveIds = new Set(ownFiles.map((declaration) => declaration.id));
  const isOwn = (task: IndexedTask) => task.origin === origin || (task.origin === null && task.wave !== null && ownWaveIds.has(task.wave));
  const repos = new Set([...allTasks.filter((task) => task.origin === origin).map((task) => task.repo), ...all.filter((file) => file.declaration.origin === origin).map((file) => file.declaration.repo)]);
  const isNoticed = (task: IndexedTask) => isOwn(task) && !skip.tasks?.has(task.id);
  const isPeer = (task: IndexedTask) => !isOwn(task) && repos.has(task.repo) && !skip.peers?.has(task.id);
  const isShown = (task: IndexedTask) => hasTree && isStartedOutsideWaves(task, origin);
  const records = await readRecords(allTasks.filter((task) => isNoticed(task) || isPeer(task) || isShown(task)));
  const files = all.filter((file) => ownWaveIds.has(file.declaration.id));
  const isSettled = (file: WaveFile) => skip.waves?.has(file.declaration.id) === true;
  const waves = await Promise.all(files.filter((file) => !isSettled(file)).map((file) => lookWave(file.declaration.id, all)));
  const viewOf = taskViewReader(waves, all);
  const viewsOf = async (chosen: readonly TaskRecord[]) => (await Promise.all(chosen.map(viewOf))).filter((view) => view !== null);
  const tasks = await viewsOf(records.filter(isNoticed));
  const peers = { tasks: await viewsOf(records.filter(isPeer)), waves: all.filter((file) => !ownWaveIds.has(file.declaration.id) && repos.has(file.declaration.repo)) };
  const settled = files.filter(isSettled).map((file) => file.declaration);
  const shownIds = new Set(files.map((file) => file.declaration.id));
  const tree = hasTree ? await treeInput(waves, { origin, repo: repo ?? undefined, ended: { shownIds, filter: {} }, window: LISTED_WINDOW, settled, unreadable, records }) : null;
  return { tasks, waves, tree, settled: settled.map((declaration) => declaration.id), peers };
}

/** Reads a task's view: from its wave's look among `looks`, else over its wave of `files` or, outside them, one read per wave; null for a task whose wave cannot be read. */
function taskViewReader(looks: readonly WaveLook[], files: readonly WaveFile[]): (record: TaskRecord) => Promise<TaskView | null> {
  const lookedViews = new Map(looks.flatMap((look) => [...look.taskLooks.values()].map(({ view }) => [view.id, view] as const)));
  const folds = new Map(files.map(({ declaration, fold }) => [declaration.id, fold]));
  const readTaskWave = (record: TaskRecord): Promise<TaskWave | UnreadableWave> =>
    taskWave(record, record.wave === null ? undefined : folds.get(record.wave)).catch((error: unknown) => (error instanceof UnreadableWave ? error : Promise.reject(error)));
  const waves = new Map<string | null, Promise<TaskWave | UnreadableWave>>();
  return async (record) => {
    const looked = lookedViews.get(record.id);
    if (looked !== undefined) return looked;
    const reading = waves.get(record.wave) ?? readTaskWave(record);
    waves.set(record.wave, reading);
    const wave = await reading;
    return wave instanceof UnreadableWave ? null : (await taskLook(record, wave)).view;
  };
}

/**
 * The folds of the final waves the Pi session `origin` declared, narrowed by `filter`, but those in `shownIds`, each
 * with its kept record: one without is computed from its session files (`keptOf`), and when that fails it is in `unknown`, as are
 * the session's waves that cannot be read and those whose origin is not known (`sessionWaveFolds`).
 */
async function sessionEndedFolds(origin: string, shownIds: ReadonlySet<string>, filter: { repo?: string; tag?: string }): Promise<{ ended: EndedFold[]; unknown: Unknown[] }> {
  const isChosen = (fold: WaveFold) =>
    waveFinal(fold.stage) &&
    !shownIds.has(fold.id) &&
    (filter.repo === undefined || fold.repo === filter.repo) &&
    (filter.tag === undefined || tagInGroup(fold.tag, filter.tag));
  const ended: EndedFold[] = [];
  const { folds, unreadable } = await sessionWaveFolds(origin);
  const unknown: Unknown[] = [...unreadable];
  const chosen = folds.filter(isChosen);
  const isLookNeeded = chosen.some((fold) => !fold.kept);
  const openWaves = isLookNeeded ? (await listReadableWaves({ scope: "open" })).waves : [];
  for (const fold of chosen) {
    try {
      ended.push({ ...fold, kept: fold.kept ?? (await keptOf(await lookWave(fold.id, openWaves))) });
    } catch (error) {
      unknown.push({ kind: "wave", id: fold.id, why: `its kept record could not be computed: ${oneLine(errorText(error))}` });
    }
  }
  return { ended, unknown };
}

/** The tree's plans: the view of every plan store of `waves`, and with `origin` the plans whose architect it gave a turn. */
async function treePlanViews(origin: string | undefined, waves: readonly { plan: string | null }[]): Promise<PlanView[]> {
  const sessionPlans = origin === undefined ? [] : await sessionPlanViews(origin);
  const sessionStores = new Set(sessionPlans.map((view) => view.plan));
  const waveStores = new Set(waves.flatMap((wave) => (wave.plan === null ? [] : [wave.plan])));
  const wavePlanViews = await Promise.all([...waveStores].filter((store) => !sessionStores.has(store)).map(planView));
  return [...wavePlanViews.filter((view) => view !== null), ...sessionPlans];
}

/** The map reports of the plan stores `of` names, by store; a store without one is left out. */
async function mapReports(of: readonly { plan: string | null }[]): Promise<Record<string, MapReport>> {
  const stores = [...new Set(of.flatMap((item) => (item.plan === null ? [] : [item.plan])))];
  const reports = await Promise.all(stores.map(async (store) => [store, await readMapReport(store)] as const));
  return Object.fromEntries(reports.flatMap(([store, report]) => (report === null ? [] : [[store, report]])));
}

/** The plan identity of each of `stores` (contract waves-list-answer, tree), claimed in the brainstorm of its `PlanState.brainstormRepo`. */
async function planIdentities(stores: readonly string[]): Promise<Record<string, PlanIdentity>> {
  const claimsOf = new Map<string, Promise<Map<string, string>>>();
  const claims = async (brainstormRepo: string) => {
    const brainstorm = findBrainstorm(brainstormRepo);
    return brainstorm === null ? new Map<string, string>() : planNamesByStore(await brainstorm.logs.plan.state());
  };
  const identityOf = async (store: string): Promise<PlanIdentity> => {
    const brainstormRepo = (await readPlanState(store))?.brainstormRepo;
    if (brainstormRepo !== undefined && !claimsOf.has(brainstormRepo)) claimsOf.set(brainstormRepo, claims(brainstormRepo));
    const planName = brainstormRepo === undefined ? undefined : (await claimsOf.get(brainstormRepo)!).get(store);
    // A store no plan record claims is a plan of its own.
    return planName === undefined ? { key: store, name: planNameOf(store) } : { key: `${basename(brainstormRepo!)}/${planName}`, name: planName };
  };
  const unique = [...new Set(stores)];
  return Object.fromEntries(await Promise.all(unique.map(async (store) => [store, await identityOf(store)] as const)));
}
