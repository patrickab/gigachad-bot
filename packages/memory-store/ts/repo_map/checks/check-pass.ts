/**
 * The check pass: scouts that did not write a page compare it with the source, correct it and answer verdicts.
 *
 * - A verdict counts only when it fits the stored map (`refusalOf`); a refused page gets the engine's one retry, unless
 *   its source changed, since no retry could be accepted then
 * - With an `exploration` the scouts also report findings about the code; a report without that list is unusable then
 * - Consumes the scout engine and the measuring, splitting, packing and grouping of ../scouting,
 *   ./records.ts (what was checked, which scouts are open), ./verdicts.ts (the report's block), and for findings
 *   ../explore/findings.ts (their rules and form) and `memory-store/exploration` (where they are stored)
 * - Provides `checkNotes`, `checkOverviews` and `planCheck` to `repo-map populate`
 * - Invariants:
 *   - Every scout is recorded before it is waited for and settled as soon as it ended, so an aborted run loses no result
 *   - Findings go to the exploration their scout was started for, whether or not its pages count, and are stored before
 *     the check is settled: an abort in between loads the report again, which adds nothing twice
 *   - Findings for an exploration deleted meanwhile are dropped, else their scout would stay open and fail every later run
 *   - Open scouts of an earlier run are collected before a page is chosen; a page whose scout may still run gets no other
 *     one, be it a check scout or the page's writer (`heldPaths`)
 *   - Both scouts of a job are judged against the text before the first one, which the retry's scout is shown
 *   - Overviews run one depth at a time, deepest first, each depth planned from the map as it is then
 *   - The concern overrules two rules of the scout's standing prompt: that header comments and current overviews are
 *     reliable, and that the note of every file read is written or confirmed
 */
import { mkdir } from "node:fs/promises";
import { join, resolve, sep } from "node:path";
import { addFindings, type FindingProposal } from "memory-store/exploration";
import { MemoryStoreError } from "../../plugin-kit.ts";
import { FINDING_RULES, FINDINGS_FORM, knownFindingsRules } from "../explore/findings.ts";
import { noteStates } from "../notes/read.ts";
import { noteLines } from "../notes/render.ts";
import { readDirectories } from "../notes/snapshot.ts";
import { isInScope, measureTokens } from "../scouting/measure.ts";
import { depthOf, estimatedTokens, groupDirectories, readDirectoryViewTexts } from "../scouting/directory-views.ts";
import { writeGroupPack, writeParts } from "../scouting/pack.ts";
import { REPORT_SHAPE_RULES } from "../scouting/report-block.ts";
import { awaitScout, mapWithConcurrency, MAX_CONCURRENT_SCOUTS, runScoutJobs, type ScoutPass, type ScoutRequest } from "../scouting/scout-rounds.ts";
import { splitIntoGroups } from "../scouting/split.ts";
import type { ScoutRun } from "../scouting/types.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { isChecked, readCheckLog, readPageStates, recordStartedCheck, settleCheck } from "./records.ts";
import {
  ERROR_KINDS,
  type CheckGroupOutcome,
  type CheckOutcome,
  type CheckPassOptions,
  type CheckPlan,
  type Correction,
  type PageKind,
  type PageState,
  type PageVerdict,
  type SourceLine,
  type StartedCheck,
  type UncheckedPage,
  type Verdicts,
  type WrongDocumentation,
} from "./types.ts";
import { parseVerdicts } from "./verdicts.ts";

const ROOT_DIRECTORY = "";
const ROOT_LABEL = ".";
const HELD_REASON = "its writing scout may still run";
const ABSOLUTE_WORDS = ["only", "never", "every", "always"];
/** One of the words on its own: not in a compound such as read-only, nor in a path or a flag. */
const ABSOLUTE_WORD = new RegExp(`(?<![\\w/-])(${ABSOLUTE_WORDS.join("|")})(?![\\w/-])`, "i");

type PlanOptions = Omit<CheckPassOptions, "factoryCommand">;

interface CheckRun {
  kind: PageKind;
  options: CheckPassOptions;
  store: ResolvedStore;
}

interface StoredPage {
  state: PageState;
  /** As readers of the map see it. */
  text: string;
}

/** Why a page does not count as checked. */
interface Refusal {
  reason: string;
  isRetryUseful: boolean;
}

/** What one scout's report is worth against the stored map. */
interface RunJudgement {
  checked: PageState[];
  /** By path. */
  refusals: Map<string, Refusal>;
  /** Of the checked pages. */
  corrections: Correction[];
  wrongDocumentation: WrongDocumentation[];
  /** Added to the exploration. */
  findingCount: number;
}

export function checkNotes(options: CheckPassOptions): Promise<CheckOutcome> {
  return check("note", options);
}

export function checkOverviews(options: CheckPassOptions): Promise<CheckOutcome> {
  return check("overview", options);
}

/** What a check would do with the map as it is now; scouts an aborted run left open are not waited for. */
export async function planCheck(kind: PageKind, options: PlanOptions): Promise<CheckPlan> {
  const store = await resolveStore(options.repositoryDir);
  const plan: CheckPlan = { kind, groups: [], alreadyChecked: [], uncheckable: [] };
  for (const paths of await requestedRounds(kind, options)) {
    const roundPlan = await planRound(kind, options, store, paths);
    plan.groups.push(...roundPlan.groups);
    plan.alreadyChecked.push(...roundPlan.alreadyChecked);
    plan.uncheckable.push(...roundPlan.uncheckable);
  }
  return plan;
}

async function check(kind: PageKind, options: CheckPassOptions): Promise<CheckOutcome> {
  const run: CheckRun = { kind, options, store: await resolveStore(options.repositoryDir) };
  const rounds = await requestedRounds(kind, options);
  const collected = await collectOpenChecks(run);
  const isLeftToCollected = (path: string): boolean =>
    collected.some(({ checked, unchecked, scoutRuns }) => {
      const isHeld = scoutRuns.some((scoutRun) => scoutRun.mayStillRun) && unchecked.some((page) => page.path === path);
      return isHeld || checked.includes(path);
    });

  const heldPaths = new Set(options.heldPaths);
  const started: CheckGroupOutcome[] = [];
  const alreadyChecked: string[] = [];
  const uncheckable: UncheckedPage[] = [];
  for (const requestedPaths of rounds) {
    const paths = requestedPaths.filter((path) => !heldPaths.has(path) && !isLeftToCollected(path));
    const plan = await planRound(kind, options, run.store, paths);
    alreadyChecked.push(...plan.alreadyChecked);
    uncheckable.push(...plan.uncheckable);
    const firstIndex = collected.length + started.length + 1;
    started.push(...(await runGroups(run, plan.groups, firstIndex)));
  }
  const held = rounds.flat().filter((path) => heldPaths.has(path) && !isLeftToCollected(path));
  if (held.length > 0) started.push(heldGroup(kind, collected.length + started.length + 1, held));
  return { groups: [...withoutPagesOf(started, collected), ...started], alreadyChecked, uncheckable };
}

/** Pages no scout was started for, because the one that writes them may still run. */
function heldGroup(kind: PageKind, index: number, paths: readonly string[]): CheckGroupOutcome {
  const pages = paths.map((path) => ({ path }));
  return groupOutcome(kind, index, [], [refusedJudgement(pages, HELD_REASON)]);
}

/** `collected` without the unchecked pages a group of `started` took over: how those ended is told there. */
function withoutPagesOf(started: readonly CheckGroupOutcome[], collected: readonly CheckGroupOutcome[]): CheckGroupOutcome[] {
  const takenOver = new Set(started.flatMap(({ checked, unchecked }) => [...checked, ...unchecked.map((page) => page.path)]));
  return collected.map((group) => ({ ...group, unchecked: group.unchecked.filter((page) => !takenOver.has(page.path)) }));
}

// Choosing pages

/** The requested paths, in rounds of which one ends before the next is planned: all notes at once, overviews by depth, deepest first. */
async function requestedRounds(kind: PageKind, { repositoryDir, scope, pages }: PlanOptions): Promise<string[][]> {
  const { directories, headers } = await readDirectories(repositoryDir);
  const filePaths = [...headers.keys()];
  const directoryPaths = directories.map((directory) => directory.path);
  const mapPaths = new Set([...filePaths, ...directoryPaths]);
  const unknownPage = pages.find((page) => !mapPaths.has(page));
  if (unknownPage !== undefined) throw new Error(`${unknownPage} is neither a file nor a directory of the map`);

  const isRequested = (path: string): boolean => (pages.length > 0 ? pages.includes(path) : isInScope(path, scope));
  if (kind === "note") return [filePaths.filter(isRequested).sort()];

  const requestedDirectories = directoryPaths.filter(isRequested).sort();
  const depths = [...new Set(requestedDirectories.map(depthOf))].sort((left, right) => right - left);
  return depths.map((depth) => requestedDirectories.filter((path) => depthOf(path) === depth));
}

/** Which of `paths` need a scout now, grouped, and why the others do not. */
async function planRound(kind: PageKind, options: PlanOptions, store: ResolvedStore, paths: readonly string[]): Promise<CheckPlan> {
  const states = await readPageStates(options.repositoryDir, kind);
  const { settled } = await readCheckLog(store);
  const alreadyChecked: string[] = [];
  const candidates: string[] = [];
  const uncheckable: UncheckedPage[] = [];
  for (const path of paths) {
    const state = states.get(path);
    if (state === undefined) uncheckable.push({ kind, path, reason: `no stored ${kind}` });
    else if (isChecked(state, settled)) alreadyChecked.push(path);
    else candidates.push(path);
  }
  if (candidates.length === 0) return { kind, groups: [], alreadyChecked, uncheckable };
  if (kind === "overview") return { kind, groups: await overviewGroups(options, candidates), alreadyChecked, uncheckable };

  const measurement = await measureTokens(options.repositoryDir, candidates, options.workDirectory);
  uncheckable.push(...measurement.skipped.map((path) => ({ kind, path, reason: "Repomix does not pack its file" })));
  uncheckable.push(...measurement.tooLarge.map(({ path, tokens }) => ({ kind, path, reason: `its file is too large for a scout (${tokens} tokens)` })));
  const groups = splitIntoGroups(measurement.files, options.targetTokens).map((group) => group.files.map((file) => file.path));
  return { kind, groups, alreadyChecked, uncheckable };
}

/** `directories` (sorted) in groups near the token target by the size of their views. */
async function overviewGroups({ repositoryDir, targetTokens }: PlanOptions, directories: readonly string[]): Promise<string[][]> {
  const viewTexts = await readDirectoryViewTexts(repositoryDir, directories);
  const sizedDirectories = directories.map((path) => ({ path, tokens: estimatedTokens(entryOf(viewTexts, path)) }));
  return groupDirectories(sizedDirectories, targetTokens).map((group) => group.map((directory) => directory.path));
}

// Running scouts

/** Waits for the scouts an aborted run left open and settles them; one group each. */
async function collectOpenChecks(run: CheckRun): Promise<CheckGroupOutcome[]> {
  const { open } = await readCheckLog(run.store);
  const openOfKind = open.filter(({ pages }) => pages.some((page) => page.kind === run.kind));
  const positions = openOfKind.map((_, position) => position);
  return mapWithConcurrency(positions, MAX_CONCURRENT_SCOUTS, async (position) => {
    const started = openOfKind[position];
    const scoutRun = await awaitScout(run.options.factoryCommand, started.scoutId);
    const judgement = await settleRun(run, started, scoutRun);
    return groupOutcome(run.kind, position + 1, [scoutRun], [judgement]);
  });
}

/** Whether the log holds the scout; the factory can answer a start with a scout it already runs on the same concern. */
async function hasCheckOf(store: ResolvedStore, scoutId: string, states: readonly ("open" | "settled")[]): Promise<boolean> {
  const checkLog = await readCheckLog(store);
  return states.some((state) => checkLog[state].some((recorded) => recorded.scoutId === scoutId));
}

/** One job per group; outcomes in group order, numbered from `firstIndex`. */
async function runGroups(run: CheckRun, groups: readonly string[][], firstIndex: number): Promise<CheckGroupOutcome[]> {
  const { kind, store, options } = run;
  const { repositoryDir, factoryCommand, workDirectory, exploration } = options;
  if (groups.length === 0) return [];

  const pagesBefore = await readStoredPages(repositoryDir, kind, groups.flat());
  const statesBefore = (paths: readonly string[]): PageState[] => paths.map((path) => entryOf(pagesBefore, path).state);
  const judgements = new Map<ScoutRun, RunJudgement>();
  const knownRules = exploration === null ? [] : await knownFindingsRules(store, workDirectory);
  const checkPass: ScoutPass = {
    repositoryDir,
    factoryCommand,
    prepare: (paths, deliveryDirectory) => {
      const refusedBefore = uncheckedPages(kind, [...judgements.values()]).filter((page) => paths.includes(page.path));
      return prepareRequest(run, paths, pagesBefore, refusedBefore, knownRules, deliveryDirectory);
    },
    started: async (scoutId, paths) => {
      const isRecorded = await hasCheckOf(store, scoutId, ["open", "settled"]);
      if (!isRecorded) await recordStartedCheck(store, { scoutId, pages: statesBefore(paths), exploration });
    },
    missedOf: async (paths, scoutRun) => {
      const judgement = await settleRun(run, { pages: statesBefore(paths), exploration }, scoutRun);
      judgements.set(scoutRun, judgement);
      return paths.filter((path) => judgement.refusals.get(path)?.isRetryUseful);
    },
  };
  const jobs = groups.map((paths, position) => ({
    paths,
    deliveryDirectory: join(workDirectory, `check-${kind}s-${firstIndex + position}`),
  }));
  const jobOutcomes = await runScoutJobs(checkPass, jobs);
  return jobOutcomes.map(({ scoutRuns }, position) => {
    const jobJudgements = scoutRuns.map((scoutRun) => entryOf(judgements, scoutRun));
    return groupOutcome(kind, firstIndex + position, scoutRuns, jobJudgements);
  });
}

function groupOutcome(kind: PageKind, index: number, scoutRuns: ScoutRun[], judgements: readonly RunJudgement[]): CheckGroupOutcome {
  return {
    kind,
    index,
    checked: judgements.flatMap(({ checked }) => checked.map((page) => page.path)),
    unchecked: uncheckedPages(kind, judgements),
    corrections: judgements.flatMap(({ corrections }) => corrections),
    wrongDocumentation: withoutRepeats(judgements.flatMap(({ wrongDocumentation }) => wrongDocumentation)),
    findingCount: judgements.reduce((sum, { findingCount }) => sum + findingCount, 0),
    scoutRuns,
  };
}

/** Each wrong claim of a place once, as named first: a job's two scouts can meet the same docstring. */
function withoutRepeats(wrongDocumentation: readonly WrongDocumentation[]): WrongDocumentation[] {
  const keyOf = ({ place, claim }: WrongDocumentation): string => JSON.stringify([place.path, place.line, claim]);
  const firstByKey = new Map<string, WrongDocumentation>();
  for (const entry of wrongDocumentation) {
    if (!firstByKey.has(keyOf(entry))) firstByKey.set(keyOf(entry), entry);
  }
  return [...firstByKey.values()];
}

/** The pages no judgement accepted, each with its last reason. */
function uncheckedPages(kind: PageKind, judgements: readonly RunJudgement[]): UncheckedPage[] {
  const checkedPaths = new Set(judgements.flatMap(({ checked }) => checked.map((page) => page.path)));
  const lastRefusals = new Map(judgements.flatMap(({ refusals }) => [...refusals]));
  return [...lastRefusals].filter(([path]) => !checkedPaths.has(path)).map(([path, { reason }]) => ({ kind, path, reason }));
}

// Judging a report

/** Stores the findings of a scout's report, judges its verdicts and settles its check, unless the scout may still run. */
async function settleRun(
  run: CheckRun,
  { pages: pagesBefore, exploration }: Omit<StartedCheck, "scoutId">,
  scoutRun: ScoutRun,
): Promise<RunJudgement> {
  if (scoutRun.mayStillRun) return refusedJudgement(pagesBefore, scoutRun.failure ?? "its scout may still run");

  const { scoutId } = scoutRun;
  const verdicts = verdictsOf(scoutRun, exploration !== null);
  const findings = typeof verdicts === "string" ? [] : (verdicts.findings ?? []);
  const isStoringFindings = exploration !== null && findings.length > 0;
  const findingCount = isStoringFindings ? await storeFindings(run.store, exploration, findings, `scout:${scoutId}`) : 0;

  const judgement = { ...(await judgeVerdicts(run, pagesBefore, verdicts)), findingCount };
  const { checked, corrections, wrongDocumentation } = judgement;
  const hasOpenCheck = scoutId !== null && (await hasCheckOf(run.store, scoutId, ["open"]));
  if (hasOpenCheck) await settleCheck(run.store, { scoutId, checked, corrections, wrongDocumentation });
  return judgement;
}

/** How many of `findings` were added; none when the exploration was deleted since the scout started. */
async function storeFindings(store: ResolvedStore, exploration: string, findings: readonly FindingProposal[], by: string): Promise<number> {
  try {
    return (await addFindings(exploration, findings, by, { root: store.root })).length;
  } catch (error) {
    const isExplorationDeleted = error instanceof MemoryStoreError && error.code === "not_found";
    if (!isExplorationDeleted) throw error;
    return 0;
  }
}

function refusedJudgement(pages: readonly Pick<PageState, "path">[], reason: string): RunJudgement {
  const refusals = new Map(pages.map((page) => [page.path, { reason, isRetryUseful: true }]));
  return { checked: [], refusals, corrections: [], wrongDocumentation: [], findingCount: 0 };
}

/** `verdicts` as text: why the report has no usable ones. */
async function judgeVerdicts(
  { kind, options }: CheckRun,
  pagesBefore: readonly PageState[],
  verdicts: Verdicts | string,
): Promise<Omit<RunJudgement, "findingCount">> {
  const { repositoryDir } = options;
  const pagesNow = await readStoredPages(repositoryDir, kind, pagesBefore.map((page) => page.path));
  const wrongDocumentation = typeof verdicts === "string" ? [] : verdicts.wrongDocumentation;
  const judgement: Omit<RunJudgement, "findingCount"> = { checked: [], refusals: new Map(), corrections: [], wrongDocumentation };

  for (const pageBefore of pagesBefore) {
    const { path } = pageBefore;
    const pageNow = pagesNow.get(path);
    if (pageNow === undefined || pageNow.state.sourceDigest !== pageBefore.sourceDigest) {
      judgement.refusals.set(path, { reason: "its source changed during the check", isRetryUseful: false });
      continue;
    }
    if (typeof verdicts === "string") {
      judgement.refusals.set(path, { reason: verdicts, isRetryUseful: true });
      continue;
    }
    const [verdict, ...furtherVerdicts] = verdicts.pages.filter((candidate) => candidate.path === path);
    const isNamedTwice = furtherVerdicts.length > 0;
    const reason = isNamedTwice ? "the report names it more than once" : await refusalOf(repositoryDir, verdict, pageBefore, pageNow);
    if (reason !== null) {
      judgement.refusals.set(path, { reason, isRetryUseful: true });
      continue;
    }
    judgement.checked.push(pageNow.state);
    judgement.corrections.push(...(verdict?.errors ?? []).map((error) => ({ kind, path, ...error })));
  }
  return judgement;
}

/** The report's verdicts, or as text why it has no usable ones; an exploring scout owes the list of findings too. */
function verdictsOf({ failure, report }: ScoutRun, isExploring: boolean): Verdicts | string {
  if (failure !== null) return failure;
  if (report === null) return "its scout gave no report";
  try {
    const verdicts = parseVerdicts(report);
    const isFindingsListMissing = isExploring && verdicts.findings === null;
    return isFindingsListMissing ? "the json block has no list `findings`" : verdicts;
  } catch (error) {
    return (error as Error).message;
  }
}

/** Why the verdict does not fit the stored page, or null when it does. */
async function refusalOf(
  repositoryDir: string,
  verdict: PageVerdict | undefined,
  pageBefore: PageState,
  pageNow: StoredPage,
): Promise<string | null> {
  if (verdict === undefined) return "the report has no verdict on it";
  const { isCorrected, errors, absolutes } = verdict;
  const isTextChanged = pageNow.state.textDigest !== pageBefore.textDigest;
  if (isCorrected && errors.length === 0) return "verdict corrected, but no error is named";
  if (isCorrected && !isTextChanged) return "verdict corrected, but the stored text is the same as before";
  if (!isCorrected && errors.length > 0) return "verdict holds, but errors are named";
  if (!isCorrected && isTextChanged) return "verdict holds, but the stored text changed";

  for (const evidence of errors.flatMap((error) => error.evidence)) {
    if (!(await isLineOfRepository(repositoryDir, evidence))) return `evidence ${evidence.path}:${evidence.line} does not exist`;
  }
  const absoluteWord = ABSOLUTE_WORD.exec(pageNow.text)?.[0];
  if (absoluteWord !== undefined && absolutes.length === 0) return `its text says "${absoluteWord}", but no search for a counterexample is named`;
  return null;
}

async function isLineOfRepository(repositoryDir: string, { path, line }: SourceLine): Promise<boolean> {
  const filePath = resolve(repositoryDir, path);
  const isInsideRepository = filePath.startsWith(resolve(repositoryDir) + sep);
  if (!isInsideRepository) return false;
  const file = Bun.file(filePath);
  if (!(await file.exists())) return false;
  const text = await file.text();
  const lineCount = text.replace(/\n$/, "").split("\n").length;
  return text !== "" && line <= lineCount;
}

/** Those of `paths` that have a stored page now. */
async function readStoredPages(repositoryDir: string, kind: PageKind, paths: readonly string[]): Promise<Map<string, StoredPage>> {
  const states = await readPageStates(repositoryDir, kind);
  const texts = kind === "note" ? await noteTexts(repositoryDir, paths) : await overviewTexts(repositoryDir);
  const pages = new Map<string, StoredPage>();
  for (const path of paths) {
    const state = states.get(path);
    const text = texts.get(path);
    if (state !== undefined && text !== undefined) pages.set(path, { state, text });
  }
  return pages;
}

async function noteTexts(repositoryDir: string, paths: readonly string[]): Promise<Map<string, string>> {
  const entries = await noteStates(repositoryDir, paths);
  return new Map(entries.flatMap(({ path, note }) => (note === null ? [] : [[path, noteLines(note).join("\n")]])));
}

async function overviewTexts(repositoryDir: string): Promise<Map<string, string>> {
  const { directories } = await readDirectories(repositoryDir);
  return new Map(directories.flatMap(({ path, overview }) => (overview === null ? [] : [[path, overview.text]])));
}

function entryOf<Key, Value>(entries: ReadonlyMap<Key, Value>, key: Key): Value {
  const value = entries.get(key);
  if (value === undefined) throw new Error(`nothing read for ${JSON.stringify(key)}`);
  return value;
}

// What a scout is told

/** Delivers the pages' text before the job and what they describe, and words the request; `refusedBefore`: why an earlier scout's result did not count. */
async function prepareRequest(
  { kind, options }: CheckRun,
  paths: readonly string[],
  pagesBefore: ReadonlyMap<string, StoredPage>,
  refusedBefore: readonly UncheckedPage[],
  knownRules: readonly string[],
  deliveryDirectory: string,
): Promise<ScoutRequest> {
  const { repositoryDir } = options;
  const isExploring = options.exploration !== null;
  await mkdir(deliveryDirectory, { recursive: true });
  const pageTexts = paths.map((path) => `===== ${pageLabel(path)} =====\n${entryOf(pagesBefore, path).text}\n`);
  const pageParts = await writeParts(deliveryDirectory, "pages", pageTexts.join("\n"));
  const concernOf = (materialParts: readonly string[]): string =>
    [
      ...taskLines(kind, paths, pageParts, materialParts),
      ...retryLines(refusedBefore),
      ...OVERRULED_INSTRUCTIONS,
      ...CHECKING_RULES,
      ...ERROR_PATTERNS,
      ...correctingRules(kind),
      ...(isExploring ? [...EXPLORING_RULES, ...FINDING_RULES, ...knownRules] : []),
      ...reportRules(isExploring),
      ...(isExploring ? FINDINGS_FORM : []),
    ].join("\n");

  if (kind === "note") {
    const pack = await writeGroupPack(repositoryDir, paths, deliveryDirectory);
    return { concern: concernOf(pack.partPaths), length: "full" };
  }
  const viewTexts = await readDirectoryViewTexts(repositoryDir, paths);
  const viewParts = await writeParts(deliveryDirectory, "views", paths.map((path) => entryOf(viewTexts, path)).join("\n"));
  return { concern: concernOf(viewParts), writes: paths.map(pageLabel), length: "full" };
}

/** A page as a scout names it, in its writes and in its verdicts. */
function pageLabel(path: string): string {
  return path === ROOT_DIRECTORY ? ROOT_LABEL : path;
}

function taskLines(kind: PageKind, paths: readonly string[], pageParts: readonly string[], materialParts: readonly string[]): string[] {
  const pageName = kind === "note" ? "file notes" : "directory overviews (`.` is the repository root)";
  const material =
    kind === "note"
      ? "The files' source, packed; the first part starts with each file's content hash, which `map_write` asks for:"
      : "The directories' views: the version to pass as `base`, what each directory holds, and the notes and overviews below it:";
  const overviewSource = [
    "- The views are where you start, not your proof: the notes and overviews they show are claims like the ones you check",
    "- Open the source below each directory, and outside it where a claim reaches further, for every claim of its overview",
  ];
  return [
    `Check these ${paths.length} ${pageName} of the repository's map against the source, claim by claim, and correct what is wrong:`,
    ...paths.map((path) => `- ${pageLabel(path)}`),
    "",
    "You did not write these pages. Agents plan changes by them, so a wrong claim does more harm than a missing one.",
    "",
    "Read these files whole first, in this order (each fits one Read call).",
    "The text of the pages to check:",
    ...pageParts.map((partPath) => `- ${partPath}`),
    material,
    ...materialParts.map((partPath) => `- ${partPath}`),
    ...(kind === "overview" ? overviewSource : []),
    "",
  ];
}

/** What only the second scout of a job is told. */
function retryLines(refusedBefore: readonly UncheckedPage[]): string[] {
  if (refusedBefore.length === 0) return [];
  return [
    "## An earlier scout had these pages",
    "",
    "Its result did not count, and it may have changed the pages already:",
    ...refusedBefore.map(({ path, reason }) => `- ${pageLabel(path)}: ${reason}`),
    "",
    "- The `pages` files show the text from before that scout; `map_read` shows the text stored now. Compare the two first",
    "- Check the stored text as it is now, the earlier scout's changes included",
    "- Name every change of the earlier scout that stays as an error of yours, with its claim, correction, kind and evidence",
    "- Write the earlier wording back where a change was not justified",
    "",
  ];
}

const OVERRULED_INSTRUCTIONS = [
  "## Two of your standing instructions do not hold here",
  "",
  "- They call current overviews and header comments reliable. For this concern they are not:",
  "  - Docstrings, comments, header comments, READMEs, `.docs` and every other page of the map, current or not, are claims to check, never proof",
  "  - Proof is what executes or is enforced: code, configuration, database schema, build and service files",
  "- They tell you to write or confirm the note of every file you read. Here you must not:",
  "  - Write or confirm the pages listed above and no other page, also when another one is missing, stale or wrong",
  "",
];

const CHECKING_RULES = [
  "## How to check",
  "",
  "- Take every sentence and every bullet apart into its claims: who does what, when, to what, with which exception",
  "- For each claim find the lines that make it true, then look for the case in which it is false",
  "  - Follow it into the callers and the called code: a promise about the system is rarely decided in one file",
  `- Absolutes (${ABSOLUTE_WORDS.join(", ")}, and others such as all, no, none, any, exactly, nothing, must):`,
  "  - Search the whole repository, not just the described files, for a counterexample: another caller, another writer, a flag or option that skips the step, a second path to the same result",
  "  - Keep the absolute when the search found none; else word the claim as far as it is true",
  "- Conditions and exceptions: read the branches, early returns, defaults, error paths and empty inputs, and check that the claim names the condition it depends on",
  "- The acting component: check which module, service, process or person really does it, and which one merely calls, forwards or shows it",
  "- A claim about another system or library counts as true only where this repository shows it",
  "",
];

const ERROR_PATTERNS = [
  "## Errors an audit of this kind of page found",
  "",
  "| Kind | The page said | The code showed |",
  "|---|---|---|",
  "| absolute | Storage keys are built only in one module | That module holds the prefixes; six others build keys |",
  "| absolute | A change lands only as one commit that passed the checks on exactly that tree | An option skips the checks, one path keeps all commits, files are added after the checks |",
  "| missing-condition | An invalid document is refused, never overwritten | An empty one is accepted, and the next write replaces it |",
  "| missing-condition | A request sent again is answered with its first revision | True when the whole batch is a repetition; a mixed batch gets a new revision |",
  "| missing-condition | While a message waits, every further one is held | They are held only after a send failed |",
  "| wrong-actor | The factory runs a copy of the app for each task | The app's own backend starts it, on demand |",
  "| wrong-actor | No merge starts while an agent works in the folder | Only the asking agent is looked at; others share the folder |",
  "| outdated | A called-off merge is reported until the agent got it | That mechanism is gone |",
  "| repeats-documentation | A false promise, word for word from the docstring or README | The code never kept it |",
  "",
  "Use the kind `other` where none of these fits.",
  "",
];

function correctingRules(kind: PageKind): string[] {
  const writeRule =
    kind === "note"
      ? "- `map_write` replaces the whole note: pass every part, the correct ones word for word, the `entry` line too when the note has one"
      : "- `map_write` replaces the whole overview: pass summary, description, boundaries and whereToChange, the correct ones word for word, with the version now stored as `base`";
  const confirmRule = kind === "note" ? "`map_write` with `confirm`" : "`map_write` with `directory` and `base` alone";
  return [
    "## How to correct",
    "",
    "- Change a claim that is false, misleading or too broad: word it as the code shows it, or delete it",
    "- Change nothing else: no polishing, no shortening, no additions; a change that no error of your verdict names makes the verdict worthless",
    writeRule,
    "- Follow the writer rules your tool carries for the text you change",
    `- A page that holds is not rewritten. \`map_read\` shows its state: when it is not current, confirm it (${confirmRule}); when it is current, write nothing`,
    "- Wrong docstrings, comments and READMEs you meet: list them under `documentation`; you cannot change them",
    "",
  ];
}

/** What an exploring scout is told before the rules for findings. */
const EXPLORING_RULES = [
  "## Second task: findings about the code",
  "",
  "- The pages come first: check and correct all of them as described above, with the same care as without this task",
  "- Then record what the source you read for them showed about the code itself, by the rules below",
  "- A page that needs several unrelated purposes to describe its file or folder is a hint of mixed concerns: look at the code behind it",
  "- You change no code, and a finding is no error of a page: it does not go into `errors`",
  "",
];

const reportRules = (isExploring: boolean): string[] => [
  ...REPORT_SHAPE_RULES,
  "```json",
  "{",
  '  "pages": [',
  "    {",
  '      "path": "the page as listed above",',
  '      "verdict": "corrected",',
  '      "errors": [',
  '        { "claim": "text as it stood", "correction": "text as it stands now, empty when deleted", "kind": "missing-condition", "evidence": [{ "path": "src/file.ts", "line": 121 }] }',
  "      ],",
  '      "absolutes": [{ "claim": "kept sentence with an absolute", "search": "the command or query that looked for a counterexample" }]',
  "    }",
  "  ],",
  '  "documentation": [',
  '    { "path": "src/file.ts", "line": 22, "claim": "text as it stands", "correction": "what is true", "kind": "absolute", "evidence": [{ "path": "src/other.ts", "line": 1 }] }',
  ...(isExploring ? ["  ],", '  "findings": []'] : ["  ]"]),
  "}",
  "```",
  "",
  isExploring
    ? "- All five lists are always there, as `[]` when empty: `pages`, `documentation` and `findings` once, `errors` and `absolutes` in every page"
    : "- All four lists are always there, as `[]` when empty: `pages` and `documentation` once, `errors` and `absolutes` in every page",
  ...(isExploring ? ["- `findings`: its entries have the form shown at the end; they go into this same block, there is no second one"] : []),
  "- `pages` holds every page listed above exactly once",
  "- `verdict`: `corrected` when the text stored at the end differs from the text in the `pages` files, with one error for each change; `holds`, without errors, when it is the same word for word",
  `- \`kind\`: one of ${ERROR_KINDS.join(", ")}`,
  "- `evidence`: at least one line of the source that shows the correction, repository-relative path and 1-based line of the file itself (look it up with `grep -n`; the packed files carry no line numbers)",
  `- \`absolutes\`: every sentence kept or written with ${ABSOLUTE_WORDS.join(", ")}, with the search you really ran; a page whose text holds one of these words and that names none is refused`,
  "- Before you report, read the pages you wrote once more with `map_read`: the verdicts are compared with the stored text",
  "",
];
