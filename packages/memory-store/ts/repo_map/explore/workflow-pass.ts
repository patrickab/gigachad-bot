/**
 * The workflow pass: one scout lists the workflows that matter most, then one fresh scout per workflow follows it
 * through all modules, and what it finds goes into the run's exploration.
 *
 * - The scout log is the pass's only memory: the last usable list of the same scope is the kept list, and a workflow is
 *   explored once a scout of it was settled without a failure, whatever scope that scout was started for
 * - A workflow's name is its identity in an exploration: it keys the scout jobs, the log and the outcome
 * - Consumes ./recorded-jobs.ts (recording, collection, retry), ./records.ts, ./findings.ts (rules, form and reader of
 *   findings) and `memory-store/exploration`; the caller has started the exploration
 * - Provides `workflowPass` to ./index.ts; its texts for the dry run and the report use ../scouting/report-lines.ts
 * - Invariants:
 *   - Scouts an aborted run left open are collected first; a workflow or a list whose scout may still run gets no other one
 *   - A concern names its exploration, so that the factory never joins it to the same request of another exploration,
 *     whose log would then keep the result
 */
import { join } from "node:path";
import { addFindings } from "memory-store/exploration";
import { trackedFiles } from "../git.ts";
import { isInScope } from "../scouting/measure.ts";
import { lastJsonBlock, listAt, objectAt, REPORT_SHAPE_RULES, textAt } from "../scouting/report-block.ts";
import { effortLines, findingCountLine, leftOverText, onOneLine, pathListLines, scoutFailureLines } from "../scouting/report-lines.ts";
import type { ScoutJob } from "../scouting/scout-rounds.ts";
import type { ScoutRun } from "../scouting/types.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { FINDING_RULES, FINDINGS_FORM, findingsAt, knownFindingsRules, MAP_RULES } from "./findings.ts";
import { collectOpenJobs, pathsOfJob, runRecordedJobs, WORKFLOW_LIST_LABEL } from "./recorded-jobs.ts";
import { readScoutLog } from "./records.ts";
import type {
  AcceptedReport,
  ExplorationJob,
  ExplorePassOptions,
  ExplorePlanOptions,
  ExploringPass,
  RecordedOutcome,
  RecordedPass,
  Workflow,
  WorkflowOutcome,
  WorkflowPlan,
} from "./types.ts";

const MAX_WORKFLOWS = 20;
const NO_REASONS: ReadonlyMap<string, string> = new Map();

type WorkflowListJob = Extract<ExplorationJob, { kind: "workflow-list" }>;

interface WorkflowRun {
  options: ExplorePassOptions;
  store: ResolvedStore;
  /** Findings added to the exploration so far. */
  findingCount: number;
  /** Worded for the first workflow scout, then told to every later one. */
  knownRules?: Promise<string[]>;
}

/** What the scout log says about the exploration's workflows. */
interface Progress {
  /** The list kept for the scope, null without one. */
  keptList: Workflow[] | null;
  /** Whether a scout listing the workflows of the scope is still open. */
  isListOpen: boolean;
  /** In any scope. */
  explored: Workflow[];
}

interface Listing {
  workflows: Workflow[];
  failure: string | null;
  scoutRuns: ScoutRun[];
}

export const workflowPass: ExploringPass<WorkflowPlan, WorkflowOutcome> = {
  name: "workflows",
  run: exploreWorkflows,
  plan: planWorkflows,
  isComplete: ({ listFailure, unexplored }) => listFailure === null && unexplored.length === 0,
  planLines,
  outcomeLines,
};

async function exploreWorkflows(options: ExplorePassOptions): Promise<WorkflowOutcome> {
  const run: WorkflowRun = { options, store: await resolveStore(options.repositoryDir), findingCount: 0 };
  const { explored: exploredBefore } = await readProgress(run.store, options);

  const collectingPass = recordedPass(run, [], NO_REASONS);
  const collectedLists = await collectOpenJobs(collectingPass, ["workflow-list"]);
  const collected = await collectOpenJobs(collectingPass, ["workflow"]);

  const listing = await listWorkflows(run, collectedLists.missed);
  const { explored: exploredByNow } = await readProgress(run.store, options);
  const remaining = withoutThose(listing.workflows, namesOf(exploredByNow));
  const startable = withoutThose(remaining, collected.stillRunning);
  const started = await runJobs(run, startable.map((workflow) => ({ kind: "workflow", workflow })), collected.missed);

  const reasons = new Map([...collected.missed, ...started.missed]);
  const unexplored = withoutThose(remaining, started.done);
  return {
    listFailure: listing.failure,
    explored: [...collected.done, ...started.done],
    alreadyExplored: namesOf(exploredBefore),
    unexplored: unexplored.map(({ name }) => ({ name, reason: reasons.get(name)! })),
    findingCount: run.findingCount,
    scoutRuns: [...collectedLists.scoutRuns, ...collected.scoutRuns, ...listing.scoutRuns, ...started.scoutRuns],
  };
}

/** What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for. */
async function planWorkflows(options: ExplorePlanOptions): Promise<WorkflowPlan> {
  const { keptList, explored } = await readProgress(await resolveStore(options.repositoryDir), options);
  const alreadyExplored = namesOf(explored);
  return { workflows: keptList && namesOf(withoutThose(keptList, alreadyExplored)), alreadyExplored };
}

async function readProgress(store: ResolvedStore, { exploration, scope }: Pick<ExplorePassOptions, "exploration" | "scope">): Promise<Progress> {
  const { open, settled } = await readScoutLog(store, exploration);
  const isListOfScope = (job: ExplorationJob): boolean => job.kind === "workflow-list" && isSameScope(job.scope, scope);
  const usable = settled.filter(({ failure }) => failure === null);
  return {
    keptList: usable.findLast(({ job }) => isListOfScope(job))?.workflows ?? null,
    isListOpen: open.some(({ job }) => isListOfScope(job)),
    explored: usable.flatMap(({ job }) => (job.kind === "workflow" ? [job.workflow] : [])),
  };
}

function isSameScope(left: readonly string[], right: readonly string[]): boolean {
  return new Set(left).symmetricDifference(new Set(right)).size === 0;
}

const namesOf = (workflows: readonly Workflow[]): string[] => workflows.map(({ name }) => name);

const withoutThose = (workflows: readonly Workflow[], names: readonly string[]): Workflow[] =>
  workflows.filter(({ name }) => !names.includes(name));

// Wording the plan and the outcome

function planLines(plan: WorkflowPlan): string[] {
  const toExplore =
    plan.workflows === null
      ? ["Workflows to explore: a scout lists them first"]
      : pathListLines("Workflows to explore", plan.workflows.map(onOneLine));
  return [
    "Workflow pass (planned from the exploration as it is now):",
    ...toExplore,
    ...pathListLines("Explored before, in any scope", plan.alreadyExplored.map(onOneLine)),
  ];
}

function outcomeLines(outcome: WorkflowOutcome, wallTimeSeconds: number): string[] {
  const { listFailure } = outcome;
  const listFailureLines =
    listFailure === null ? [] : [`Listing the workflows failed, so others can be unexplored: ${onOneLine(listFailure)}`];
  return [
    "Workflow pass:",
    ...listFailureLines,
    ...scoutFailureLines(outcome.scoutRuns),
    ...pathListLines("Explored", outcome.explored.map(onOneLine)),
    ...pathListLines("Explored before, in any scope", outcome.alreadyExplored.map(onOneLine)),
    ...pathListLines("Left unexplored", outcome.unexplored.map(leftOverText)),
    findingCountLine(outcome.findingCount),
    ...effortLines("workflow pass", outcome.scoutRuns, wallTimeSeconds),
  ];
}

// Running scouts

/** The kept list of the scope, else the one a scout makes now; `refusedLists`: why a collected list did not count. */
async function listWorkflows(run: WorkflowRun, refusedLists: ReadonlyMap<string, string>): Promise<Listing> {
  const { keptList, isListOpen } = await readProgress(run.store, run.options);
  if (keptList !== null) return { workflows: keptList, failure: null, scoutRuns: [] };
  if (isListOpen) return { workflows: [], failure: "the scout that lists the workflows may still run", scoutRuns: [] };

  const listJob: WorkflowListJob = { kind: "workflow-list", scope: [...run.options.scope] };
  const { missed, scoutRuns } = await runJobs(run, [listJob], refusedLists);
  const { keptList: newList } = await readProgress(run.store, run.options);
  return { workflows: newList ?? [], failure: missed.get(WORKFLOW_LIST_LABEL) ?? null, scoutRuns };
}

function runJobs(run: WorkflowRun, jobs: readonly ExplorationJob[], refusedEarlier: ReadonlyMap<string, string>): Promise<RecordedOutcome> {
  const scoutJobs = jobs.map((job, position): ScoutJob => ({
    paths: pathsOfJob(job),
    deliveryDirectory: join(run.options.workDirectory, `${job.kind}-${position + 1}`),
  }));
  return runRecordedJobs(recordedPass(run, jobs, refusedEarlier), scoutJobs);
}

/** `refusedEarlier`: path -> why the report of a collected scout did not count. */
function recordedPass(run: WorkflowRun, jobs: readonly ExplorationJob[], refusedEarlier: ReadonlyMap<string, string>): RecordedPass {
  const { repositoryDir, factoryCommand, exploration } = run.options;
  const jobByPath = new Map(jobs.flatMap((job) => pathsOfJob(job).map((path) => [path, job])));
  const jobOf = ([path]: readonly string[]): ExplorationJob => jobByPath.get(path)!;
  return {
    repositoryDir,
    factoryCommand,
    store: run.store,
    exploration,
    jobOf,
    prepare: async (paths, _deliveryDirectory, refusedBefore) => {
      const [path] = paths;
      const refusal = refusedBefore.get(path) ?? refusedEarlier.get(path) ?? null;
      const concern = await concernOf(run, jobOf(paths), refusal);
      return { concern: concern.join("\n"), length: "full" };
    },
    accept: (job, report, scoutId) => acceptReport(run, job, report, scoutId),
  };
}

// Reading a report

async function acceptReport(run: WorkflowRun, job: ExplorationJob, report: string, scoutId: string): Promise<AcceptedReport> {
  const block = objectAt(lastJsonBlock(report), "the block");
  if (job.kind === "workflow-list") {
    const files = new Set(await trackedFiles(run.options.repositoryDir));
    return { missed: new Map(), workflows: workflowsAt(block.workflows, "workflows", job.scope, files) };
  }
  const findings = findingsAt(block.findings, "findings");
  const added = await addFindings(run.options.exploration, findings, `scout:${scoutId}`, { root: run.store.root });
  run.findingCount += added.length;
  return { missed: new Map(), workflows: [] };
}

/** Throws an Error naming the first entry that breaks a rule of WORKFLOWS_FORM. */
function workflowsAt(value: unknown, place: string, scope: readonly string[], files: ReadonlySet<string>): Workflow[] {
  const workflows = listAt(value, place, (entry, entryPlace) => workflowAt(entry, entryPlace, scope, files));
  if (workflows.length > MAX_WORKFLOWS) throw new Error(`${place} has ${workflows.length} entries, expected at most ${MAX_WORKFLOWS}`);
  const names = namesOf(workflows);
  const repeatedName = names.find((name, index) => names.indexOf(name) !== index);
  if (repeatedName !== undefined) throw new Error(`${place} names ${JSON.stringify(repeatedName)} more than once`);
  return workflows;
}

function workflowAt(value: unknown, place: string, scope: readonly string[], files: ReadonlySet<string>): Workflow {
  const entry = objectAt(value, place);
  const paths = listAt(entry.paths, `${place}.paths`, textAt);
  const unknownPath = paths.find((path) => !files.has(path));
  if (unknownPath !== undefined) throw new Error(`${place}.paths: ${unknownPath} is no tracked file of the repository`);
  if (paths.length === 0) throw new Error(`${place}.paths is empty, expected at least the file it starts in`);
  const isThroughScope = paths.some((path) => isInScope(path, scope));
  if (!isThroughScope) throw new Error(`${place}.paths names no file in ${scope.join(", ")}`);
  return { name: textAt(entry.name, `${place}.name`), description: textAt(entry.description, `${place}.description`), paths };
}

// What a scout is told

async function concernOf(run: WorkflowRun, job: ExplorationJob, refusal: string | null): Promise<string[]> {
  const { exploration, workDirectory } = run.options;
  if (job.kind === "workflow") {
    const knownRules = await (run.knownRules ??= knownFindingsRules(run.store, workDirectory));
    return exploringConcern(job.workflow, exploration, refusal, knownRules);
  }
  if (job.kind !== "workflow-list") throw new Error(`the workflow pass has no scout for a job of kind ${job.kind}`);
  const { explored } = await readProgress(run.store, run.options);
  return listingConcern(job.scope, explored, exploration, refusal);
}

function listingConcern(scope: readonly string[], explored: readonly Workflow[], exploration: string, refusal: string | null): string[] {
  return [
    `List the workflows of this repository that matter most, at most ${MAX_WORKFLOWS}, for the exploration \`${exploration}\`.`,
    "",
    "For each one a scout of its own will follow it through all modules, looking for duplication, missing abstractions and slow paths that nobody sees who reads one folder.",
    "",
    ...retryLines(refusal),
    ...scopeLines(scope),
    ...exploredLines(explored),
    ...MAP_RULES,
    ...LISTING_RULES,
    ...REPORT_SHAPE_RULES,
    ...WORKFLOWS_FORM,
  ];
}

function exploringConcern(
  { name, description, paths }: Workflow,
  exploration: string,
  refusal: string | null,
  knownRules: readonly string[],
): string[] {
  return [
    `Follow the workflow "${name}" through the whole repository and record what is worth changing, for the exploration \`${exploration}\`.`,
    "",
    `What it does: ${description}`,
    "",
    "Where it starts and the main files it runs through, as another scout named them; the list can be incomplete:",
    ...paths.map((path) => `- ${path}`),
    "",
    ...retryLines(refusal),
    ...MAP_RULES,
    ...TRACING_RULES,
    ...FINDING_RULES,
    ...knownRules,
    ...REPORT_SHAPE_RULES,
    ...FINDINGS_FORM,
  ];
}

function retryLines(refusal: string | null): string[] {
  if (refusal === null) return [];
  return ["An earlier scout had this concern, and its report did not count. Avoid the same fault:", `- ${refusal}`, ""];
}

function scopeLines(scope: readonly string[]): string[] {
  if (scope.length === 0) return [];
  return [
    "Only workflows that run through one of these files or directories, wherever they start and end; `paths` of each names at least one file there:",
    ...scope.map((path) => `- ${path}`),
    "",
  ];
}

function exploredLines(explored: readonly Workflow[]): string[] {
  if (explored.length === 0) return [];
  return [
    "Already explored. Leave these out, also under another name:",
    ...explored.map(({ name, description }) => `- ${name}: ${description}`),
    "",
  ];
}

const LISTING_RULES = [
  "## Which workflows",
  "",
  "- A workflow is what a user or an agent really triggers, from the trigger to the stored or shown result: sending a message, opening a document, merging a wave",
  "  - Jobs that run by themselves count as well: a timer, a watcher, a start of the application",
  "  - A module, a layer or a helper is no workflow, nor is a command only its developers run once",
  "- Find the triggers in the source: routes, commands, tools offered to agents, event handlers and buttons of the interface, timers, service definitions",
  "- Weigh each by how often it runs and by how many modules it crosses, and put the weightiest first",
  "  - One that runs all day through many modules comes before a rare one, and before a frequent one that stays in one file",
  "- Two triggers that run through the same code for most of the way are one workflow; name both in its description",
  "- Fewer good ones are better than a filled list",
  "",
];

const TRACING_RULES = [
  "## How to follow it",
  "",
  "1. Trace the real calls from the trigger to storage and back to what the user or agent sees, file by file: open each called function instead of trusting its name",
  "   - Go on across every border: interface to server, process to process, language to language, into the packages of this repository",
  "   - Take the usual case first, then the branches that run often, then errors and aborts",
  "2. Count on the way, for one run of the workflow, and note file and line of each:",
  "   - repeated reads: the same file, row, setting or answer read or parsed more than once",
  "   - copies: data converted, cloned or serialized again without a need, and state kept in a second place",
  "   - round trips: requests, queries and started processes, above all those inside a loop",
  "   - waits: steps that wait for one another although neither needs the other's result, polling, fixed delays, locks held during slow work",
  "   - Say for each what its number grows with: messages, files, users, the length of the history",
  "3. For every step of its own weight, search the rest of the repository for the same step built a second time, by what it does and not only by its name: other routes, other clients, other packages, scripts",
  "   - Compare the copies: where they differ without a reason, one of them is often a bug",
  "4. Ask at each border whether the workflow has to know what lies behind it, and how many places a usual change of this workflow has to touch",
  "",
  "A problem you meet in code beside the workflow is worth recording too, but do not go looking for it there.",
  "",
];

const EXAMPLE_WORKFLOW: Workflow = {
  name: "Send a chat message",
  description: "The user sends a message in a chat; the server stores it, asks the model and streams the answer back into the open view.",
  paths: ["src/web/composer.ts", "src/routes/messages.ts", "src/chats/store.ts"],
};

const WORKFLOWS_FORM = [
  "```json",
  ...JSON.stringify({ workflows: [EXAMPLE_WORKFLOW] }, null, 2).split("\n"),
  "```",
  "",
  `- \`workflows\`: at most ${MAX_WORKFLOWS}, the weightiest first; \`[]\` when there is none`,
  "- `name`: short, in the words of who triggers it, and used once",
  "- `description`: one or two sentences, from the trigger to the result",
  "- `paths`: the file it starts in, then the main files it runs through; tracked files relative to the repository's root, no directories",
  "",
];
