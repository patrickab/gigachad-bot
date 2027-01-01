/**
 * The brainstorm answer of `waves.list` and `brainstorm.get` (`brainstormAnswer`): its logs, the relation graph
 * (`plan/brainstorm-graph.ts`) over its plans' waves, tasks and agents, and the work graph (`plan/work-graph.ts`) over
 * the same looks.
 * - Every wave of every plan store a plan record claims (`planNamesByStore`), whatever its age or stage
 * - A standalone task joins when it comes from a brainstorm record (`from`)
 * - A plan's status in the relation graph is `planStatusOf`'s, its state in the work graph `planStandings`'
 *   (`plan/plan-standing.ts`), both over the waves read once (`planStoreWaves`)
 * - Timeline facts come from records already kept: a wave's span from its look (`began`, `ended`), a task's from its
 *   view (`taskSpan`), an agent's last fact from the looks' `lastFacts`, merged tasks' commit titles from one git call per repository,
 *   which runs beside the reads that do not need them
 * - What it takes from a final wave at rest (`WaveInput`) is computed once and kept in `<factory home>/cache/brainstorm-waves/<wave id>.json`
 *   under its `InputKey`, unless a session of the wave could not be read in full (`trackSummaryReads`). Only a cache: what can change without the wave's log (specifications' records, commits) stays out
 * - A wave's upstreams (`waveUpstreams`) are looked up only while it is not final, over the waves read here
 * - Whether a wave's gate proof runs is read (`proofGate`), never started; a final wave's is not asked
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { ANSWER_VERSIONS, type BrainstormAnswer, type BrainstormLook } from "../answers.ts";
import { commitTitlesIfPresent } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { fileStamp, writeAtomic } from "../base/util.ts";
import { brainstormGraph, type GraphAgentInput, type GraphPlanInput, type GraphTaskInput, type GraphWaveInput } from "../plan/brainstorm-graph.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { planStandings, planStatusOf, planStoreWaves } from "../plan/plan-standing.ts";
import { planNamesByStore } from "../plan/plan-store.ts";
import { servedSpecifications } from "./plan-answer.ts";
import { planLook } from "../plan/plan-views.ts";
import { isFinal, SNAPSHOT_VERSION } from "../task/state.ts";
import { taskLastFacts, taskLook, taskSpan, trackSummaryReads } from "../task/task-views.ts";
import type { TaskView } from "../answers.ts";
import { indexedTasks, tasksWithIds } from "../task/tasks.ts";
import { waveUpstreams, type WaveUpstream } from "../wave/wave-links.ts";
import { proofGate } from "../wave/wave-proof-gate.ts";
import { isOpenWave, type FoldedWave, type OpenOrEndedWave } from "../wave/wave-record.ts";
import { listReadableWaves, wavePath } from "../wave/wave-store.ts";
import { startsTasks } from "../wave/wave-tasks.ts";
import { lookWave, taskWave, type WaveLook } from "../wave/wave-views.ts";
import { workGraph, type WorkTaskInput, type WorkWaveInput } from "../plan/work-graph.ts";
import { taskAgents } from "./tree-input.ts";

/** The plan stores of each brainstorm plan name (`planNamesByStore`); a name without a store has none. */
function factoryStoresByPlanName(look: BrainstormLook, planNames: string[]): Map<string, string[]> {
  const stores = new Map(planNames.map((planName) => [planName, [] as string[]]));
  for (const [store, planName] of planNamesByStore(look.logs.plan.items)) stores.get(planName)?.push(store);
  return stores;
}

/** A task's graph input without its commit, and where its change merged: whether that commit still exists is asked on each read. */
type TaskInput = { graph: GraphTaskInput; merged: { repo: string; commit: string } | null };
/** What the answer takes from a wave's look. It must survive JSON; a change of its shape or of how a look computes it raises `WAVE_INPUT_VERSION`. */
type WaveInput = { wave: Pick<GraphWaveInput, "id" | "tag" | "title" | "stage" | "span">; tasks: TaskInput[]; agents: GraphAgentInput[]; work: WorkWaveInput };
/** `log`: the stamp of the wave's log. `removedTasks`: its started tasks without a record, whose removal no log tells. */
type InputKey = { version: string; log: string | null; removedTasks: string[] };

const WAVE_INPUT_VERSION = 5;

type CommitTitles = Map<string, { hash: string; title: string }>;

/** The titles of the merged commits of `tasks`, in one git call per repository. */
async function mergedCommitTitles(tasks: readonly TaskInput[]): Promise<CommitTitles> {
  const mergedByRepo = Map.groupBy(tasks.flatMap(({ merged }) => merged ?? []), ({ repo }) => repo);
  const titles = await Promise.all([...mergedByRepo].map(([repo, merges]) => commitTitlesIfPresent(runCommand, repo, merges.map(({ commit }) => commit))));
  return new Map(titles.flatMap((repoTitles) => [...repoTitles]));
}

function startedTaskInput(view: TaskView): TaskInput {
  const graph = { id: view.id, title: view.title, state: view.state ?? ("pending" as const), span: taskSpan(view) };
  return { graph, merged: view.merged === null ? null : { repo: view.repo, commit: view.merged } };
}

/** The graph's input of a task, with its commit once its change merged (and is still in its repository). */
function withCommit({ graph, merged }: TaskInput, commits: CommitTitles): GraphTaskInput {
  const commit = merged === null ? undefined : commits.get(merged.commit);
  return commit === undefined ? graph : { ...graph, commit };
}

async function waveInputOf({ view, agents, taskLooks, lastFacts, began, ended }: WaveLook, isBuilt: boolean): Promise<WaveInput> {
  const { id, tag, title, plan, specifications, stage, reason, detail, after, interrupted, standstill, stuck, counts, waitingForSlot } = view;
  const isProofRunning = startsTasks(stage) && (await proofGate(view)).state === "running";
  const workTasks = view.tasks.map((task): WorkTaskInput => ({
    key: task.key, id: task.id, title: task.title, after: task.after, state: task.state, interrupted: task.interrupted,
    reason: taskLooks.get(task.key)?.view.reason ?? null, failure: taskLooks.get(task.key)?.view.failure ?? null, waitingForSlot: taskLooks.get(task.key)?.view.waitingForSlot,
  }));
  return {
    wave: { id, tag, title, stage, span: began === null ? null : { start: began, end: ended } },
    tasks: view.tasks.map((task) => {
      const started = taskLooks.get(task.key)?.view;
      // Not started, or started with its record gone: no launch is known.
      return started === undefined ? { graph: { id: task.id, title: task.title, state: task.state, span: null }, merged: null } : startedTaskInput(started);
    }),
    // A run of the wave hangs under its task, else under the wave.
    agents: agents.map((run) => ({ run, lastFact: lastFacts.get(run.id) ?? null, parentId: run.task ?? id })),
    work: { id, tag, title, plan, specifications, stage, reason, detail, after, interrupted, standstill, stuck, counts, waitingForSlot, isStarted: began !== null, isBuilt, isProofRunning, tasks: workTasks },
  };
}

/** Nothing of the final wave writes any more: a cancel ends its tasks, and its runner its scouts, only after the final stage. */
function isAtRest({ view, taskLooks, agents }: WaveLook): boolean {
  const areTasksOver = [...taskLooks.values()].every(({ view: task }) => !task.running && task.state !== null && isFinal(task.state));
  const areAgentsOver = agents.every((run) => !run.active && run.status !== "interrupted");
  return !view.running && areTasksOver && areAgentsOver;
}

/** The wave's input, a final wave's from the cache while its key holds. `recordedTasks`: the ids of all tasks with a record, read before. */
async function waveInput(wave: OpenOrEndedWave, openWaves: readonly FoldedWave[], recordedTasks: ReadonlySet<string>): Promise<WaveInput> {
  const { fold } = wave;
  if (isOpenWave(wave)) return waveInputOf(await lookWave(fold.id, openWaves), fold.isBuilt);
  const cachePath = join(factoryHome(), "cache", "brainstorm-waves", `${fold.id}.json`);
  const removedTasks = fold.tasks.filter((task) => task.started && !recordedTasks.has(task.id)).map((task) => task.id);
  // Before the look: an entry appended or a task removed during it makes the kept key stale.
  const key: InputKey = { version: `${WAVE_INPUT_VERSION}.${SNAPSHOT_VERSION}`, log: fileStamp(wavePath(fold.id)), removedTasks };
  // SAFETY: only this function writes the file, and an equal key names the shape it wrote.
  const kept = (await readFile(cachePath, "utf8").then(JSON.parse).catch(() => null)) as { key: InputKey; input: WaveInput } | null;
  if (kept !== null && Bun.deepEquals(kept.key, key)) return kept.input;
  const { value: look, isComplete } = await trackSummaryReads(() => lookWave(fold.id, openWaves));
  const input = await waveInputOf(look, fold.isBuilt);
  // Only a cache: on a failure the next answer looks at the wave again.
  if (isComplete && isAtRest(look)) await writeAtomic(cachePath, JSON.stringify({ key, input })).catch(() => undefined);
  return input;
}

/** The upstreams of each of `files` that is not final, by wave id; `known`: every wave read already. */
async function openWaveUpstreams(files: readonly OpenOrEndedWave[], known: readonly OpenOrEndedWave[]): Promise<Map<string, WaveUpstream[]>> {
  const openFiles = files.filter(isOpenWave);
  return new Map(await Promise.all(openFiles.map(async ({ fold }) => [fold.id, await waveUpstreams(fold, known)] as const)));
}

export async function brainstormAnswer(look: BrainstormLook): Promise<BrainstormAnswer> {
  const planItems = [...look.logs.plan.items, ...look.logs.specification.items];
  const planNames = [...new Set(planItems.map((item) => String(item.plan_name)))];
  const brainstorm = requireBrainstorm(look.repo);
  const storesOf = factoryStoresByPlanName(look, planNames);
  const specificationsOf = (planName: string) => look.logs.specification.items.filter((item) => item.plan_name === planName);
  const wavesOfStore = await planStoreWaves(look);
  const planWaveFiles = [...storesOf].flatMap(([planName, stores]) => stores.flatMap((store) => wavesOfStore.get(store)!.map((file) => ({ planName, file }))));
  const waveFiles = planWaveFiles.sort((a, b) => a.file.declaration.createdAt.localeCompare(b.file.declaration.createdAt));
  const { waves: openWaves } = await listReadableWaves();
  const taskIndex = await indexedTasks();
  const recordedTasks = new Set(taskIndex.map((task) => task.id));
  const waveInputs = await Promise.all(waveFiles.map(async ({ planName, file }) => {
    const input = await waveInput(file, openWaves, recordedTasks);
    return { ...input, planName, specifications: servedSpecifications(file.fold.specifications, specificationsOf(planName)) };
  }));
  const agents = waveInputs.flatMap((input) => input.agents);
  const plans: GraphPlanInput[] = await Promise.all([...storesOf].map(async ([planName, stores]) => {
    const plan = { planName, stores, specifications: specificationsOf(planName) };
    return { planName, status: await planStatusOf(brainstorm, plan, wavesOfStore) };
  }));
  const outsideWaves = await tasksWithIds(taskIndex.filter((task) => task.repo === look.repo && task.wave === null).map((task) => task.id));
  const standalone = [...outsideWaves.values()].filter((record) => (record.from?.length ?? 0) > 0);
  const standaloneLooks = await Promise.all(standalone.map(async (record) => ({ record, look: await taskLook(record, await taskWave(record)) })));
  const standaloneInputs = standaloneLooks.map(({ record, look }) => ({ task: startedTaskInput(look.view), from: record.from ?? [] }));
  const planWaves = waveFiles.map(({ file }) => file);
  const planWaveIds = new Set(planWaves.map(({ fold }) => fold.id));
  const knownWaves = [...planWaves, ...openWaves.filter(({ fold }) => !planWaveIds.has(fold.id))];
  const [commits, planLooks, standings, upstreams] = await Promise.all([
    mergedCommitTitles([...waveInputs.flatMap((input) => input.tasks), ...standaloneInputs.map(({ task }) => task)]),
    Promise.all([...storesOf].flatMap(([planName, stores]) => stores.map(async (store) => ({ planName, plan: await planLook(store) })))),
    planStandings(brainstorm, look, wavesOfStore),
    openWaveUpstreams(planWaves, knownWaves),
  ]);
  const waves = waveInputs.map(({ wave, planName, specifications, tasks }): GraphWaveInput => ({ ...wave, planName, specifications, tasks: tasks.map((task) => withCommit(task, commits)) }));
  const tasks = standaloneInputs.map(({ task, from }) => ({ ...withCommit(task, commits), from }));
  // A task's reviewer outside a wave belongs to no task by its run (contract metrics): its record names the parent.
  for (const { record, look } of standaloneLooks) {
    const lastFacts = taskLastFacts(look);
    for (const run of taskAgents(record, look)) agents.push({ run, lastFact: lastFacts.get(run.id) ?? null, parentId: record.id });
  }
  for (const { planName, plan } of planLooks) {
    if (plan === null) continue;
    for (const run of plan.view.agents) agents.push({ run, lastFact: plan.lastFacts.get(run.id) ?? null, planName });
  }
  const graph = brainstormGraph({ logs: look.logs, plans, waves, tasks, agents });
  const work = workGraph({ logs: look.logs, standings, waves: waveInputs.map((input) => input.work), upstreams });
  return { ...look, version: ANSWER_VERSIONS["brainstorm.get"], graph, work };
}
