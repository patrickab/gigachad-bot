/**
 * The decoupling pass: scouts examine folders for mixed or spread concerns and for boundaries that are missing or
 * bypassed, starting from the coupling facts; their findings land in the run's exploration.
 *
 * - Consumes ./coupling.ts (the facts), ./recorded-jobs.ts (scouts that survive an abort), ./findings.ts (rules and form
 *   of a finding), the splitting and part files of ../scouting, and `addFindings` of memory-store/exploration
 * - Provides `decouplingPass` to ./index.ts; its texts for the dry run and the report use ../scouting/report-lines.ts
 * - Invariants:
 *   - Which folders are examined is read from the scout log only: those of every settled decoupling scout without a failure
 *   - A folder whose scout may still run gets no other one in this run
 *   - The scope chooses the folders, never the facts: a fact is told whole, also when its other side lies outside
 *   - A concern names its exploration, so that the factory never joins it to the same request of another exploration,
 *     whose log would then keep the result
 *   - A folder is never divided between scouts, so one larger than the target forms a group of its own
 */
import { mkdir } from "node:fs/promises";
import { join, posix } from "node:path";
import { addFindings } from "memory-store/exploration";
import { readDirectories } from "../notes/snapshot.ts";
import { isInScope } from "../scouting/measure.ts";
import { writeParts } from "../scouting/pack.ts";
import { lastJsonBlock, objectAt, REPORT_SHAPE_RULES } from "../scouting/report-block.ts";
import {
  effortLines,
  findingCountLine,
  leftOverText,
  pathListLines,
  plannedGroupLines,
  scoutFailureLines,
} from "../scouting/report-lines.ts";
import type { ScoutRequest } from "../scouting/scout-rounds.ts";
import { splitIntoGroups } from "../scouting/split.ts";
import type { SizedFile } from "../scouting/types.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { readCouplingFacts, type CoChange, type CouplingFacts, type FolderImports, type InternalImport } from "./coupling.ts";
import { FINDING_RULES, FINDINGS_FORM, findingsAt, knownFindingsRules, MAP_RULES } from "./findings.ts";
import { collectOpenJobs, runRecordedJobs } from "./recorded-jobs.ts";
import { readScoutLog } from "./records.ts";
import type {
  DecouplingOutcome,
  DecouplingPlan,
  ExplorePassOptions,
  ExplorePlanOptions,
  ExploringPass,
  RecordedPass,
} from "./types.ts";

/** Source of a scout's own folders. Above the check pass's 40,000: not every file has to be read whole; below its context: the other sides are read too. */
const TARGET_TOKENS = 50_000;
const BYTES_PER_TOKEN = 4;
/** Longer facts go into part files. */
const MAX_CONCERN_FACTS_CHARACTERS = 8_000;
const MAX_LISTED_IMPORTS = 5;

export const decouplingPass: ExploringPass<DecouplingPlan, DecouplingOutcome> = {
  name: "decoupling",
  run: exploreDecoupling,
  plan: planDecoupling,
  isComplete: ({ unexamined }) => unexamined.length === 0,
  planLines,
  outcomeLines,
};

/** Examine every coupled folder in the scope that this exploration has not examined yet. */
async function exploreDecoupling(options: ExplorePassOptions): Promise<DecouplingOutcome> {
  const { repositoryDir, workDirectory, scope, exploration } = options;
  const store = await resolveStore(repositoryDir);
  const facts = await readCouplingFacts(repositoryDir);
  const earlierReasons = new Map<string, string>();
  let findingCount = 0;
  const pass = recordedPass(options, store, facts, earlierReasons, (addedCount) => (findingCount += addedCount));

  const collected = await collectOpenJobs(pass, ["decoupling"]);
  for (const [folder, reason] of collected.missed) earlierReasons.set(folder, reason);

  const requestedFolders = coupledFolders(facts, scope);
  const examinedFolders = await readExaminedFolders(store, exploration);
  const openFolders = requestedFolders.filter((folder) => !examinedFolders.has(folder));
  const heldFolders = openFolders.filter((folder) => collected.stillRunning.includes(folder));
  const groups = await groupFolders(repositoryDir, openFolders.filter((folder) => !heldFolders.includes(folder)));
  const jobs = groups.map((paths, index) => ({ paths, deliveryDirectory: join(workDirectory, `decoupling-${index + 1}`) }));
  const started = await runRecordedJobs(pass, jobs);

  const held = heldFolders.map((name) => ({ name, reason: collected.missed.get(name)! }));
  const missed = [...started.missed].map(([name, reason]) => ({ name, reason }));
  return {
    examined: [...collected.done, ...started.done],
    alreadyExamined: requestedFolders.filter((folder) => examinedFolders.has(folder) && !collected.done.includes(folder)),
    unexamined: [...held, ...missed],
    findingCount,
    scoutRuns: [...collected.scoutRuns, ...started.scoutRuns],
  };
}

/** What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left. */
async function planDecoupling({ repositoryDir, scope, exploration }: ExplorePlanOptions): Promise<DecouplingPlan> {
  const store = await resolveStore(repositoryDir);
  const requestedFolders = coupledFolders(await readCouplingFacts(repositoryDir), scope);
  const examinedFolders = await readExaminedFolders(store, exploration);
  const openFolders = requestedFolders.filter((folder) => !examinedFolders.has(folder));
  return {
    groups: await groupFolders(repositoryDir, openFolders),
    alreadyExamined: requestedFolders.filter((folder) => examinedFolders.has(folder)),
  };
}

function planLines(plan: DecouplingPlan): string[] {
  return [
    "Decoupling pass (planned from the map and the exploration as they are now):",
    ...plannedGroupLines(plan.groups),
    ...pathListLines("Already examined", plan.alreadyExamined),
  ];
}

function outcomeLines(outcome: DecouplingOutcome, wallTimeSeconds: number): string[] {
  return [
    "Decoupling pass:",
    ...scoutFailureLines(outcome.scoutRuns),
    ...pathListLines("Examined", outcome.examined),
    ...pathListLines("Skipped as already examined", outcome.alreadyExamined),
    ...pathListLines("Left unexamined", outcome.unexamined.map(leftOverText)),
    findingCountLine(outcome.findingCount),
    ...effortLines("decoupling pass", outcome.scoutRuns, wallTimeSeconds),
  ];
}

/** `earlierReasons`: folder -> why the scout an aborted run left open did not count. */
function recordedPass(
  { repositoryDir, factoryCommand, exploration, workDirectory }: ExplorePassOptions,
  store: ResolvedStore,
  facts: CouplingFacts,
  earlierReasons: ReadonlyMap<string, string>,
  countAdded: (addedCount: number) => void,
): RecordedPass {
  let knownRules: Promise<string[]> | undefined;
  return {
    repositoryDir,
    factoryCommand,
    store,
    exploration,
    prepare: async (folders, deliveryDirectory, refusedBefore) => {
      const reasons = new Map([...earlierReasons, ...refusedBefore]);
      knownRules ??= knownFindingsRules(store, workDirectory);
      return prepareRequest(facts, folders, exploration, deliveryDirectory, reasons, await knownRules);
    },
    jobOf: (folders) => ({ kind: "decoupling", folders: [...folders] }),
    accept: async (_job, report, scoutId) => {
      const block = objectAt(lastJsonBlock(report), "the block");
      const proposals = findingsAt(block.findings, "findings");
      const added = await addFindings(exploration, proposals, `scout:${scoutId}`, { root: store.root });
      countAdded(added.length);
      return { missed: new Map(), workflows: [] };
    },
  };
}

async function readExaminedFolders(store: ResolvedStore, exploration: string): Promise<Set<string>> {
  const { settled } = await readScoutLog(store, exploration);
  return new Set(settled.flatMap(({ job, failure }) => (job.kind === "decoupling" && failure === null ? job.folders : [])));
}

// Choosing and grouping folders

const folderOf = (path: string): string => posix.dirname(path);

const filesOfInternalImport = ({ from, to, entry }: InternalImport): string[] => [from, to, entry];

/** The folders that directly hold a file in the scope which some fact names, sorted. */
function coupledFolders({ importCycles, folderImports, internalImports, coChanges }: CouplingFacts, scope: readonly string[]): string[] {
  const namedFiles = [
    ...importCycles.flat(),
    ...folderImports.flatMap(({ imports }) => imports.flatMap(({ from, to }) => [from, to])),
    ...internalImports.flatMap(filesOfInternalImport),
    ...coChanges.flatMap(({ files }) => files),
  ];
  const filesInScope = namedFiles.filter((path) => isInScope(path, scope));
  return [...new Set(filesInScope.map(folderOf))].sort();
}

/** `folders` in groups of neighbours in the tree, near the token target by the size of their own files. */
async function groupFolders(repositoryDir: string, folders: readonly string[]): Promise<string[][]> {
  const { headers } = await readDirectories(repositoryDir);
  const filesByFolder = Map.groupBy(headers.keys(), folderOf);
  const sizeOf = (path: string): number => Bun.file(join(repositoryDir, path)).size;
  // One entry per folder, placed in it like a file: the split keeps neighbours together and cannot divide a folder
  const folderEntries = folders.map((folder): SizedFile => {
    const bytes = (filesByFolder.get(folder) ?? []).reduce((sum, path) => sum + sizeOf(path), 0);
    return { path: posix.join(folder, "*"), tokens: Math.ceil(bytes / BYTES_PER_TOKEN) };
  });
  return splitIntoGroups(folderEntries, TARGET_TOKENS).map((group) => group.files.map((entry) => folderOf(entry.path)));
}

// What a scout is told

/** Words the request; facts too long for the concern are written into `deliveryDirectory`. */
async function prepareRequest(
  facts: CouplingFacts,
  folders: readonly string[],
  exploration: string,
  deliveryDirectory: string,
  refusedBefore: ReadonlyMap<string, string>,
  knownRules: readonly string[],
): Promise<ScoutRequest> {
  const factsText = factLines(factsTouching(facts, new Set(folders))).join("\n");
  const isShort = factsText.length <= MAX_CONCERN_FACTS_CHARACTERS;
  const concern = [
    ...taskLines(folders, exploration),
    ...retryLines(folders, refusedBefore),
    "## The facts",
    "",
    ...FACT_NOTES,
    "",
    ...(isShort ? [factsText] : await deliveredFactLines(factsText, deliveryDirectory)),
    "",
    ...EXAMINING_RULES,
    ...MAP_RULES,
    ...FINDING_RULES,
    ...knownRules,
    ...REPORT_SHAPE_RULES,
    ...FINDINGS_FORM,
  ].join("\n");
  return { task: concern, length: "full" };
}

async function deliveredFactLines(factsText: string, deliveryDirectory: string): Promise<string[]> {
  await mkdir(deliveryDirectory, { recursive: true });
  const partPaths = await writeParts(deliveryDirectory, "facts", factsText);
  return ["They are in these files; read each whole first, in this order (each fits one Read call):", ...partPaths.map((path) => `- ${path}`)];
}

/** The facts with a side directly in one of `folders`, each whole. */
function factsTouching({ importCycles, folderImports, internalImports, coChanges }: CouplingFacts, folders: ReadonlySet<string>): CouplingFacts {
  const isTouching = (files: readonly string[]): boolean => files.some((path) => folders.has(folderOf(path)));
  return {
    importCycles: importCycles.filter(isTouching),
    folderImports: folderImports.filter(({ from, to }) => folders.has(from) || folders.has(to)),
    internalImports: internalImports.filter((internalImport) => isTouching(filesOfInternalImport(internalImport))),
    coChanges: coChanges.filter(({ files }) => isTouching(files)),
  };
}

function factLines({ importCycles, folderImports, internalImports, coChanges }: CouplingFacts): string[] {
  return [
    ...factSection("Import cycles across folders (the files that reach each other)", importCycles.map((files) => `- ${files.join(", ")}`)),
    ...factSection(
      "Imports past a folder's entry file",
      internalImports.map(({ from, to, entry }) => `- ${from} -> ${to}, past ${entry}`),
    ),
    ...factSection("Files of different folders that change together, strongest first", coChanges.map(coChangeLine)),
    ...factSection("Imports between folders, pairs that import both ways first", folderImportLines(folderImports)),
  ];
}

function factSection(title: string, lines: readonly string[]): string[] {
  return lines.length === 0 ? [] : [`### ${title}`, "", ...lines, ""];
}

function coChangeLine({ files, together, changes }: CoChange): string {
  return `- ${files[0]} (${changes[0]} commits) and ${files[1]} (${changes[1]} commits): ${together} in common`;
}

/** Pairs that import both ways first; per pair its counts and its first file imports. */
function folderImportLines(folderImports: readonly FolderImports[]): string[] {
  const importsBack = ({ from, to }: FolderImports): number =>
    folderImports.find((other) => other.from === to && other.to === from)?.imports.length ?? 0;
  const bothWays = folderImports.filter((pair) => importsBack(pair) > 0);
  const oneWay = folderImports.filter((pair) => importsBack(pair) === 0);
  return [...bothWays, ...oneWay].flatMap((pair) => {
    const { from, to, imports } = pair;
    const unlistedCount = imports.length - MAX_LISTED_IMPORTS;
    return [
      `- ${from} -> ${to}: ${imports.length} file imports, ${importsBack(pair)} back`,
      ...imports.slice(0, MAX_LISTED_IMPORTS).map((fileImport) => `  - ${fileImport.from} -> ${fileImport.to}`),
      ...(unlistedCount > 0 ? [`  - and ${unlistedCount} more, not listed`] : []),
    ];
  });
}

function taskLines(folders: readonly string[], exploration: string): string[] {
  return [
    `Examine these ${folders.length} folders of the repository for potential to decouple, for the exploration \`${exploration}\`: concerns that are mixed or spread, and boundaries that are missing or bypassed.`,
    "Yours are the files directly in each folder (`.` is the repository's root); folders below them that are not listed belong to other scouts:",
    ...folders.map((folder) => `- ${folder}`),
    "",
  ];
}

function retryLines(folders: readonly string[], refusedBefore: ReadonlyMap<string, string>): string[] {
  const reasons = new Set(folders.flatMap((folder) => refusedBefore.get(folder) ?? []));
  if (reasons.size === 0) return [];
  return [
    "An earlier scout had these folders, and its result did not count:",
    ...[...reasons].map((reason) => `- ${reason}`),
    "",
  ];
}

const FACT_NOTES = [
  "Computed from the imports and the git history, these are all facts with a side in your folders; the other side can lie anywhere. They are where you start, not findings:",
  "- A shared base folder is imported from everywhere, so a pair that imports both ways says more than a one-way one",
  "- Type-only imports count like any other, also in cycles",
  "- An entry file can offer a single name, or be passed by a stylesheet import: neither is a bypassed interface",
  "- Hub files (a page, a global stylesheet) change together with much. A renamed file starts a new history, so few common changes prove nothing for it",
];

const EXAMINING_RULES = [
  "## How to examine",
  "",
  "1. Get an overview of your folders: what each file is for, which state it keeps, which rules it decides",
  "   - Too much to read whole: first the files the facts name, then the largest and those whose purpose does not fit their folder",
  "2. Take each fact and read the code on both sides of it before you judge: what is used across the line, and why",
  "   - Many alike imports of one pair: read enough of them to know what they use, `grep` the rest",
  "3. Look besides for what no import shows. In all, look for:",
  "   - import cycles, and imports past a folder's public interface into its internals",
  "   - a dependency that points the wrong way: a base part that knows its users",
  "   - a file or folder with several unrelated purposes",
  "   - one concern spread over several folders",
  "   - state or rules with more than one owner",
  "4. For each candidate name one usual change, of the kind the history shows, and the files it touches today and with the boundary drawn",
  "   - `problem` names that change and the files it has to touch today; without such a change it is no finding",
  "",
  "- A cycle, a deep import or a common history alone is no finding",
  "- The other side's folder can have a scout of its own: record what your folders show, with the file in your folders that shows it best first in `evidence`",
  "- Every decoupling finding has a `boundary`. A bug, a security hole or a performance problem you meet on the way is recorded too, without one",
  "",
];
