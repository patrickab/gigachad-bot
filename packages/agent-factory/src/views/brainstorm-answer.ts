/**
 * The brainstorm answer of `waves.list` and `brainstorm.get` (`brainstormAnswer`): its logs, the relation graph
 * (`plan/brainstorm-graph.ts`) over its plans' waves, tasks and agents, and the work graph (`plan/work-graph.ts`) over
 * the same looks.
 * - Every wave of every plan store a plan record claims (`planNamesByStore`), whatever its age or stage
 * - A standalone task joins when it comes from a brainstorm record (`from`)
 * - A plan's status in the relation graph is `planStatusOf`'s, its state in the work graph `planStandings`'
 *   (`plan/plan-standing.ts`), both over the waves read once (`planStoreWaves`)
 * - Timeline facts come from records already kept: a wave's span from its look (`began`, `ended`), a task's from its
 *   view (`taskSpan`), an agent's last fact from the looks' `lastFacts`, merged tasks' commit titles from one git call per repository
 */
import { ANSWER_VERSIONS, type BrainstormAnswer, type BrainstormLook } from "../answers.ts";
import { commitTitlesIfPresent } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { brainstormGraph, type GraphAgentInput, type GraphPlanInput, type GraphTaskInput, type GraphWaveInput } from "../plan/brainstorm-graph.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { planStandings, planStatusOf, planStoreWaves } from "../plan/plan-standing.ts";
import { planNamesByStore } from "../plan/plan-store.ts";
import { servedSpecifications } from "./plan-answer.ts";
import { planLook } from "../plan/plan-views.ts";
import { taskLastFacts, taskLook, taskSpan, type TaskView } from "../task/task-views.ts";
import { listTasks } from "../task/tasks.ts";
import { listReadableWaves } from "../wave/wave-store.ts";
import { lookWave, taskWave } from "../wave/wave-views.ts";
import { workGraph, type OtherWave, type WorkWaveInput } from "../plan/work-graph.ts";
import { taskAgents } from "./tree-input.ts";

/** The plan stores of each brainstorm plan name (`planNamesByStore`); a name without a store has none. */
function factoryStoresByPlanName(look: BrainstormLook, planNames: string[]): Map<string, string[]> {
  const stores = new Map(planNames.map((planName) => [planName, [] as string[]]));
  for (const [store, planName] of planNamesByStore(look.logs.plan.items)) stores.get(planName)?.push(store);
  return stores;
}

type CommitTitles = Map<string, { hash: string; title: string }>;

/** The titles of the merged commits of `views`, in one git call per repository. */
async function mergedCommitTitles(views: readonly TaskView[]): Promise<CommitTitles> {
  const mergedByRepo = new Map<string, string[]>();
  for (const view of views) {
    if (view.merged !== null) mergedByRepo.set(view.repo, [...(mergedByRepo.get(view.repo) ?? []), view.merged]);
  }
  const titles = await Promise.all([...mergedByRepo].map(([repo, commits]) => commitTitlesIfPresent(runCommand, repo, commits)));
  return new Map(titles.flatMap((repoTitles) => [...repoTitles]));
}

/** The graph's input of a started task: its span, and its commit once its change merged (and is still in its repository). */
function startedTaskInput(view: TaskView, commits: CommitTitles): GraphTaskInput {
  const task = { id: view.id, title: view.title, state: view.state ?? ("pending" as const), span: taskSpan(view) };
  const commit = view.merged === null ? undefined : commits.get(view.merged);
  return commit === undefined ? task : { ...task, commit };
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
  const waveLooks = await Promise.all(waveFiles.map(async ({ planName, file }) => {
    const { view, agents: waveRuns, taskLooks, lastFacts, began, ended } = await lookWave(file.declaration.id, openWaves);
    // A run of the wave hangs under its task, else under the wave.
    const waveAgents: GraphAgentInput[] = waveRuns.map((run) => ({ run, lastFact: lastFacts.get(run.id) ?? null, parentId: run.task ?? view.id }));
    // Not started, or started with its record gone: no launch is known.
    const taskEntries = view.tasks.map((task) => ({ task, started: taskLooks.get(task.key)?.view }));
    const specifications = servedSpecifications(file.fold.specifications, specificationsOf(planName));
    const span = began === null ? null : { start: began, end: ended };
    const wave = { id: view.id, tag: view.tag, title: view.title, planName, stage: view.stage, specifications, span };
    const work: WorkWaveInput = { ...view, isStarted: began !== null, tasks: taskEntries.map(({ task, started }) => ({ ...task, failure: started?.failure ?? null })) };
    return { wave, taskEntries, agents: waveAgents, work };
  }));
  const agents = waveLooks.flatMap((waveLook) => waveLook.agents);
  const plans: GraphPlanInput[] = await Promise.all([...storesOf].map(async ([planName, stores]) => {
    const plan = { planName, stores, specifications: specificationsOf(planName) };
    return { planName, status: await planStatusOf(brainstorm, plan, wavesOfStore) };
  }));
  const standalone = (await listTasks(look.repo)).filter((record) => record.wave === null && (record.from?.length ?? 0) > 0);
  const standaloneLooks = await Promise.all(standalone.map(async (record) => ({ record, look: await taskLook(record, await taskWave(record)) })));
  const startedViews = [...waveLooks.flatMap(({ taskEntries }) => taskEntries.flatMap(({ started }) => started ?? [])), ...standaloneLooks.map(({ look }) => look.view)];
  const commits = await mergedCommitTitles(startedViews);
  const waves: GraphWaveInput[] = waveLooks.map(({ wave, taskEntries }) => ({
    ...wave,
    tasks: taskEntries.map(({ task, started }) => started === undefined ? { id: task.id, title: task.title, state: task.state, span: null } : startedTaskInput(started, commits)),
  }));
  const tasks = standaloneLooks.map(({ record, look }) => ({ ...startedTaskInput(look.view, commits), from: record.from ?? [] }));
  // A task's reviewer outside a wave belongs to no task by its run (contract metrics): its record names the parent.
  for (const { record, look } of standaloneLooks) {
    const lastFacts = taskLastFacts(look);
    for (const run of await taskAgents(record)) agents.push({ run, lastFact: lastFacts.get(run.id) ?? null, parentId: record.id });
  }
  for (const [planName, stores] of storesOf) {
    for (const store of stores) {
      const plan = await planLook(store);
      if (plan === null) continue;
      for (const run of plan.view.agents) agents.push({ run, lastFact: plan.lastFacts.get(run.id) ?? null, planName });
    }
  }
  const graph = brainstormGraph({ logs: look.logs, plans, waves, tasks, agents });
  const standings = await planStandings(brainstorm, look, wavesOfStore);
  const otherWaves = new Map<string, OtherWave>(openWaves.map(({ fold }) => [fold.id, fold]));
  const work = workGraph({ logs: look.logs, standings, waves: waveLooks.map((waveLook) => waveLook.work), otherWaves });
  return { ...look, version: ANSWER_VERSIONS["brainstorm.get"], graph, work };
}
