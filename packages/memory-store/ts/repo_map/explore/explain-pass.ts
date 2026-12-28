/**
 * The explain pass: explainers, scouts that found nothing themselves, check each finding whose judgement is due in the
 * current source, close or merge those that do not hold, rate the rest and explain the critical and high ones.
 */
import { join } from "node:path";
import { FINDING_OUTCOMES } from "agent-definitions/contracts";
import {
  applyExplainerReport, explainerBrief, isJudgementDue, readExplainerAnswer, readFindings, type AgentAnswer, type ExplainerReport, type ExplainerRun, type Finding,
} from "memory-store/exploration";
import { headCommit } from "../git.ts";
import { MemoryStoreError } from "../../plugin-kit.ts";
import { isInScope } from "../scouting/measure.ts";
import { effortLines, leftOverText, pathListLines, plannedGroupLines, scoutFailureLines } from "../scouting/report-lines.ts";
import type { ScoutRun } from "../scouting/types.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { acceptIfReadable, collectOpenJobs, pathsOfJob, runRecordedJobs } from "./recorded-jobs.ts";
import type {
  AcceptedReport,
  ExplainOutcome,
  ExplainPlan,
  ExplorationJob,
  ExplorePassOptions,
  ExplorePlanOptions,
  ExploringPass,
  RecordedOutcome,
  RecordedPass,
} from "./types.ts";

const MAX_FINDINGS_PER_EXPLAINER = 10;

/** What the explainers started in this run left. */
interface ExplainerRounds {
  /** Finding id -> reason. */
  missed: Map<string, string>;
  scoutRuns: ScoutRun[];
}

export const explainPass: ExploringPass<ExplainPlan, ExplainOutcome> = {
  name: "explain",
  run: explainFindings,
  plan: planExplanation,
  isComplete: ({ unchecked }) => unchecked.length === 0,
  planLines,
  outcomeLines,
};

/** Has every due finding in the scope explained; the outcome also holds what explainers of an aborted run settled. */
async function explainFindings(options: ExplorePassOptions): Promise<ExplainOutcome> {
  const { repositoryDir, scope, exploration } = options;
  const store = await resolveStore(repositoryDir);
  const commit = await headCommit(repositoryDir);
  const readAll = (): Promise<Finding[]> => readFindings(exploration, { root: store.root });
  const findingsBefore = await readAll();

  const collected = await collectOpenJobs(recordedPass(options, store, commit, new Map()), ["explain"]);
  const explained = await explainUntilNoneIsDue(options, store, commit, collected);

  const findings = await readAll();
  const stillDue = dueFindings(findings);
  const settled = changedFindings(findingsBefore, findings).filter((finding) => !stillDue.includes(finding));
  const openIdsWithStatus = (status: Finding["status"]): string[] =>
    settled.filter((finding) => !finding.resolution && finding.status === status).map(({ id }) => id);
  const missedReasons = new Map([...collected.missed, ...explained.missed]);
  const uncheckedFindings = stillDue.filter((finding) => missedReasons.has(finding.id) && concernsScope(finding, scope));
  return {
    confirmed: openIdsWithStatus("confirmed"),
    rejected: openIdsWithStatus("rejected"),
    duplicates: openIdsWithStatus("duplicate"),
    closed: settled.filter(({ resolution }) => resolution).map(({ id }) => id),
    unchecked: uncheckedFindings.map(({ id }) => ({ name: id, reason: missedReasons.get(id)! })),
    scoutRuns: [...collected.scoutRuns, ...explained.scoutRuns],
  };
}

/** Those of `findings` held `before` whose verdict or resolution differs from then. */
function changedFindings(before: readonly Finding[], findings: readonly Finding[]): Finding[] {
  const verdictOf = ({ status, duplicate_of, resolution }: Finding): string => JSON.stringify([status, duplicate_of, resolution]);
  const verdictsBefore = new Map(before.map((finding) => [finding.id, verdictOf(finding)]));
  return findings.filter((finding) => verdictsBefore.has(finding.id) && verdictsBefore.get(finding.id) !== verdictOf(finding));
}

/** Starts explainers in rounds for what is due in the scope, except for findings a collected one may still settle. */
async function explainUntilNoneIsDue(
  options: ExplorePassOptions,
  store: ResolvedStore,
  commit: string,
  collected: RecordedOutcome,
): Promise<ExplainerRounds> {
  const { workDirectory, scope, exploration } = options;
  const pass = recordedPass(options, store, commit, collected.missed);
  const heldIds = new Set(collected.stillRunning);
  const rounds: ExplainerRounds = { missed: new Map(), scoutRuns: [] };
  let explainerCount = 0;

  const nextGroups = async (): Promise<string[][]> => {
    const findings = dueFindings(await readFindings(exploration, { root: store.root }));
    return explainerGroups(findings.filter(({ id }) => !heldIds.has(id) && !rounds.missed.has(id)), scope);
  };
  // Rounds, as one explainer can reject the original of a duplicate another settled; a missed finding gets no further one
  for (let groups = await nextGroups(); groups.length > 0; groups = await nextGroups()) {
    const jobs = groups.map((findingIds) => ({ paths: findingIds, deliveryDirectory: join(workDirectory, `explain-${++explainerCount}`) }));
    const { missed, scoutRuns } = await runRecordedJobs(pass, jobs);
    for (const [id, reason] of missed) rounds.missed.set(id, reason);
    rounds.scoutRuns.push(...scoutRuns);
  }
  return rounds;
}

/** The groups explainers would get now; explainers an aborted run left open are not waited for. */
async function planExplanation(options: ExplorePlanOptions): Promise<ExplainPlan> {
  const store = await resolveStore(options.repositoryDir);
  const findings = await findingsIfStarted(options.exploration, store);
  return { groups: explainerGroups(dueFindings(findings), options.scope) };
}

async function findingsIfStarted(exploration: string, store: ResolvedStore): Promise<Finding[]> {
  try {
    return await readFindings(exploration, { root: store.root });
  } catch (error) {
    const isNotStarted = error instanceof MemoryStoreError && error.code === "not_found";
    if (!isNotStarted) throw error;
    return [];
  }
}

function planLines(plan: ExplainPlan): string[] {
  return ["Explain pass (planned from the findings recorded so far):", ...plannedGroupLines(plan.groups)];
}

/** Lists finding ids by outcome; those an aborted run's explainer settled can lie outside the scope. */
function outcomeLines(outcome: ExplainOutcome, wallTimeSeconds: number): string[] {
  return [
    "Explain pass:",
    ...scoutFailureLines(outcome.scoutRuns),
    ...pathListLines("Confirmed", outcome.confirmed),
    ...pathListLines("Rejected", outcome.rejected),
    ...pathListLines("Closed", outcome.closed),
    ...pathListLines("Duplicates", outcome.duplicates),
    ...pathListLines("Left unchecked in the scope", outcome.unchecked.map(leftOverText)),
    ...effortLines("explain pass", outcome.scoutRuns, wallTimeSeconds),
  ];
}

function dueFindings(findings: readonly Finding[]): Finding[] {
  return findings.filter((finding) => isJudgementDue(finding, findings));
}

/** The due finding ids in the scope, one group per explainer, kept together by area and boundary where they fit. */
function explainerGroups(due: readonly Finding[], scope: readonly string[]): string[][] {
  const candidates = due.filter((finding) => concernsScope(finding, scope));
  const areas = [...new Set(candidates.map(({ area }) => area))].sort();
  const areaChunks = areas.flatMap((area) => {
    const findingsOfArea = candidates.filter((finding) => finding.area === area);
    const boundaries = [...new Set(findingsOfArea.map(boundaryLabel))].sort();
    const orderedFindings = boundaries.flatMap((boundary) => findingsOfArea.filter((finding) => boundaryLabel(finding) === boundary));
    return chunksOf(orderedFindings.map(({ id }) => id), MAX_FINDINGS_PER_EXPLAINER);
  });
  return joinNeighbours(areaChunks, MAX_FINDINGS_PER_EXPLAINER);
}

/** Whether a file that shows the finding lies in the scope; for one shown by commands alone its area counts. */
function concernsScope({ evidence, area }: Finding, scope: readonly string[]): boolean {
  const files = evidence.flatMap((entry) => ("file" in entry ? [entry.file] : []));
  const paths = files.length > 0 ? files : [area];
  return paths.some((path) => isInScope(path, scope));
}

/** Joins neighbouring chunks, each kept whole, as long as they hold at most `size` items together. */
function joinNeighbours<Item>(chunks: readonly Item[][], size: number): Item[][] {
  const groups: Item[][] = [];
  for (const chunk of chunks) {
    const lastGroup = groups.at(-1);
    const fitsLastGroup = lastGroup !== undefined && lastGroup.length + chunk.length <= size;
    if (fitsLastGroup) lastGroup.push(...chunk);
    else groups.push([...chunk]);
  }
  return groups;
}

function boundaryLabel({ boundary }: Finding): string {
  return [...new Set(boundary)].sort().join(" | ");
}

function chunksOf<Item>(items: readonly Item[], size: number): Item[][] {
  const chunkCount = Math.ceil(items.length / size);
  return Array.from({ length: chunkCount }, (_, chunkIndex) => items.slice(chunkIndex * size, (chunkIndex + 1) * size));
}

/**
 * commit: HEAD of the checkout for the explainers started now.
 * missedBefore: finding id -> why an explainer collected from an aborted run did not settle it.
 */
function recordedPass(
  options: ExplorePassOptions,
  store: ResolvedStore,
  commit: string,
  missedBefore: ReadonlyMap<string, string>,
): RecordedPass {
  const { repositoryDir, factoryCommand, exploration } = options;
  return {
    repositoryDir,
    factoryCommand,
    store,
    exploration,
    prepare: async (findingIds, _deliveryDirectory, refusedBefore) => {
      const run: ExplainerRun = { exploration, kind: "explain", ids: [...findingIds], commit };
      const brief = await explainerBrief(run, { root: store.root });
      const reasons = new Map([...missedBefore, ...refusedBefore]);
      return { task: [brief, ...retryLines(findingIds, reasons)].join("\n"), answer: FINDING_OUTCOMES, role: "explainer" };
    },
    jobOf: (findingIds) => ({ kind: "explain", findingIds: [...findingIds], commit }),
    accept: (job, given, scoutId) =>
      acceptIfReadable(() => readExplainerAnswer(given), (report) => applyOutcomes(exploration, store, job, report, scoutId)),
  };
}

/** What only an explainer is told whose findings an earlier one did not settle. */
function retryLines(findingIds: readonly string[], missedBefore: ReadonlyMap<string, string>): string[] {
  const missedIds = findingIds.filter((id) => missedBefore.has(id));
  if (missedIds.length === 0) return [];
  return [
    "## An earlier explainer had some of these findings",
    "",
    "Its outcome on them did not count. Check them anew, and avoid the fault:",
    ...missedIds.map((id) => `- ${id}: ${missedBefore.get(id)}`),
    "",
  ];
}

/** `missed`: the job's findings left without a usable outcome. */
async function applyOutcomes(
  exploration: string,
  store: ResolvedStore,
  job: ExplorationJob,
  report: ExplainerReport,
  scoutId: string,
): Promise<AcceptedReport> {
  const run: ExplainerRun = { exploration, kind: "explain", ids: pathsOfJob(job), commit: job.kind === "explain" ? job.commit : "" };
  // Applied under the scout's id, so that applying a report twice changes nothing
  const { missed } = await applyExplainerReport(run, report, scoutId, { root: store.root });
  return { kind: "accepted", missed: new Map(missed.map(({ id, reason }) => [id, reason])), workflows: [] };
}
