/**
 * The judge pass: scouts that found nothing themselves try to refute each finding whose judgement is due in the current
 * source and settle it as confirmed, rejected or duplicate, with a reason and its final impact. Due are proposed findings
 * and duplicates whose original is rejected.
 *
 * - Consumes ./recorded-jobs.ts (recorded scouts, one retry), the rule texts of ./findings.ts, the block's readers of
 *   ../scouting/report-block.ts and the findings of memory-store/exploration
 * - Provides `judgePass` to ./index.ts; its texts for the dry run and the report use ../scouting/report-lines.ts
 * - Invariants:
 *   - What is left to judge follows from the stored findings, never from the scout log: a report that missed single
 *     findings is settled there like any other
 *   - Judges run in rounds until nothing is due, as a judge can reject the original of a duplicate another one settled.
 *     A finding its judges missed gets no further round, so the run ends
 *   - Judges an aborted run left open are collected before the groups are made; a finding whose judge may still run gets
 *     no other one in this run
 *   - A judge settles only findings of its own group; what it says about any other one is ignored
 *   - A duplicate of a rejected finding is refused, so that it gets a judgement of its own instead of dropping out
 *   - The requests of all first judges are prepared before one starts, so two of them can meet the same pair of
 *     duplicates at once: the concern has a rule that makes both choose the same original
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import {
  COMPLEXITY_SCALE, evidencePlace, GAIN_SCALE, IMPACTS, isJudgementDue, LEVELS, readFindings, settleFindings, type Finding, type FindingVerdict,
} from "memory-store/exploration";
import { MemoryStoreError } from "../../plugin-kit.ts";
import { isInScope } from "../scouting/measure.ts";
import { writeParts } from "../scouting/pack.ts";
import { choiceAt, lastJsonBlock, listAt, objectAt, REPORT_SHAPE_RULES, textAt } from "../scouting/report-block.ts";
import { effortLines, leftOverText, pathListLines, plannedGroupLines, scoutFailureLines } from "../scouting/report-lines.ts";
import type { ScoutRequest } from "../scouting/scout-rounds.ts";
import type { ScoutRun } from "../scouting/types.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { EXPLORATION_GOAL, EXPLORATION_YARDSTICK, IMPACT_RULES, MAP_RULES } from "./findings.ts";
import { collectOpenJobs, pathsOfJob, runRecordedJobs } from "./recorded-jobs.ts";
import type {
  AcceptedReport,
  ExplorationJob,
  ExplorePassOptions,
  ExplorePlanOptions,
  ExploringPass,
  JudgeOutcome,
  JudgePlan,
  RecordedOutcome,
  RecordedPass,
} from "./types.ts";

const MAX_FINDINGS_PER_JUDGE = 10;
const VERDICT_STATUSES = ["confirmed", "rejected", "duplicate"] as const satisfies readonly FindingVerdict["status"][];

/** What the judges started in this run left. */
interface JudgeRounds {
  judgedIds: Set<string>;
  /** Finding id -> reason. */
  missed: Map<string, string>;
  scoutRuns: ScoutRun[];
}

export const judgePass: ExploringPass<JudgePlan, JudgeOutcome> = {
  name: "judge",
  run: judgeFindings,
  plan: planJudgement,
  isComplete: ({ unjudged }) => unjudged.length === 0,
  planLines,
  outcomeLines,
};

/** Has every due finding in the scope judged; the outcome also holds what judges of an aborted run settled. */
async function judgeFindings(options: ExplorePassOptions): Promise<JudgeOutcome> {
  const { repositoryDir, scope, exploration } = options;
  const store = await resolveStore(repositoryDir);
  const readAll = (): Promise<Finding[]> => readFindings(exploration, { root: store.root });
  const dueBefore = dueFindings(await readAll()).map(({ id }) => id);

  const collected = await collectOpenJobs(recordedPass(options, store, new Map()), ["judge"]);
  const judged = await judgeUntilNoneIsDue(options, store, collected);

  const findings = await readAll();
  const stillDue = dueFindings(findings);
  const involvedIds = new Set([...dueBefore, ...judged.judgedIds]);
  const settledFindings = findings.filter((finding) => involvedIds.has(finding.id) && !stillDue.includes(finding));
  const idsWithStatus = (status: Finding["status"]): string[] => settledFindings.filter((finding) => finding.status === status).map(({ id }) => id);
  const missedReasons = new Map([...collected.missed, ...judged.missed]);
  const unjudgedFindings = stillDue.filter((finding) => missedReasons.has(finding.id) && concernsScope(finding, scope));
  return {
    confirmed: idsWithStatus("confirmed"),
    rejected: idsWithStatus("rejected"),
    duplicates: idsWithStatus("duplicate"),
    unjudged: unjudgedFindings.map(({ id }) => ({ name: id, reason: missedReasons.get(id)! })),
    scoutRuns: [...collected.scoutRuns, ...judged.scoutRuns],
  };
}

/** Starts judges in rounds for what is due in the scope, except for findings a collected judge may still settle. */
async function judgeUntilNoneIsDue(options: ExplorePassOptions, store: ResolvedStore, collected: RecordedOutcome): Promise<JudgeRounds> {
  const { workDirectory, scope, exploration } = options;
  const pass = recordedPass(options, store, collected.missed);
  const heldIds = new Set(collected.stillRunning);
  const rounds: JudgeRounds = { judgedIds: new Set(), missed: new Map(), scoutRuns: [] };
  let judgeCount = 0;

  const nextGroups = async (): Promise<string[][]> => {
    const findings = dueFindings(await readFindings(exploration, { root: store.root }));
    return judgeGroups(findings.filter(({ id }) => !heldIds.has(id) && !rounds.missed.has(id)), scope);
  };
  for (let groups = await nextGroups(); groups.length > 0; groups = await nextGroups()) {
    const jobs = groups.map((findingIds) => ({
      paths: pathsOfJob({ kind: "judge", findingIds }),
      deliveryDirectory: join(workDirectory, `judge-${++judgeCount}`),
    }));
    const { missed, scoutRuns } = await runRecordedJobs(pass, jobs);
    for (const id of groups.flat()) rounds.judgedIds.add(id);
    for (const [id, reason] of missed) rounds.missed.set(id, reason);
    rounds.scoutRuns.push(...scoutRuns);
  }
  return rounds;
}

/** The groups judges would get now; judges an aborted run left open are not waited for. */
async function planJudgement(options: ExplorePlanOptions): Promise<JudgePlan> {
  const store = await resolveStore(options.repositoryDir);
  const findings = await findingsIfStarted(options.exploration, store);
  return { groups: judgeGroups(dueFindings(findings), options.scope) };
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

// Wording the plan and the outcome

function planLines(plan: JudgePlan): string[] {
  return ["Judge pass (planned from the findings recorded so far):", ...plannedGroupLines(plan.groups)];
}

/** The ids of the findings by their verdict; those an aborted run's judge settled can lie outside the scope, the unjudged cannot. */
function outcomeLines(outcome: JudgeOutcome, wallTimeSeconds: number): string[] {
  return [
    "Judge pass:",
    ...scoutFailureLines(outcome.scoutRuns),
    ...pathListLines("Confirmed", outcome.confirmed),
    ...pathListLines("Rejected", outcome.rejected),
    ...pathListLines("Duplicates", outcome.duplicates),
    ...pathListLines("Left unjudged in the scope", outcome.unjudged.map(leftOverText)),
    ...effortLines("judge pass", outcome.scoutRuns, wallTimeSeconds),
  ];
}

// Choosing findings

/** Those of all `findings` whose judgement is due. */
function dueFindings(findings: readonly Finding[]): Finding[] {
  return findings.filter((finding) => isJudgementDue(finding, findings));
}

/**
 * The ids of those of the due findings that lie in the scope, one group per judge.
 *
 * - Areas next to each other in path order share a group while they fit; only an area too large for one judge is divided
 * - Within an area, findings about one boundary stay next to each other
 */
function judgeGroups(due: readonly Finding[], scope: readonly string[]): string[][] {
  const candidates = due.filter((finding) => concernsScope(finding, scope));
  const areas = [...new Set(candidates.map(({ area }) => area))].sort();
  const areaChunks = areas.flatMap((area) => {
    const findingsOfArea = candidates.filter((finding) => finding.area === area);
    const boundaries = [...new Set(findingsOfArea.map(boundaryLabel))].sort();
    const orderedFindings = boundaries.flatMap((boundary) => findingsOfArea.filter((finding) => boundaryLabel(finding) === boundary));
    return chunksOf(orderedFindings.map(({ id }) => id), MAX_FINDINGS_PER_JUDGE);
  });
  return joinNeighbours(areaChunks, MAX_FINDINGS_PER_JUDGE);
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

/** Equal for two findings about the same boundary, whatever order they name its folders in; empty without one. */
function boundaryLabel({ boundary }: Finding): string {
  return [...new Set(boundary)].sort().join(" | ");
}

function chunksOf<Item>(items: readonly Item[], size: number): Item[][] {
  const chunkCount = Math.ceil(items.length / size);
  return Array.from({ length: chunkCount }, (_, chunkIndex) => items.slice(chunkIndex * size, (chunkIndex + 1) * size));
}

// Running judges

/** missedBefore: finding id -> why a judge collected from an aborted run did not settle it. */
function recordedPass(options: ExplorePassOptions, store: ResolvedStore, missedBefore: ReadonlyMap<string, string>): RecordedPass {
  const { repositoryDir, factoryCommand, exploration } = options;
  return {
    repositoryDir,
    factoryCommand,
    store,
    exploration,
    prepare: async (findingIds, deliveryDirectory, refusedBefore) => {
      const findings = await readFindings(exploration, { root: store.root });
      const reasons = new Map([...missedBefore, ...lostOriginalReasons(findings), ...refusedBefore]);
      return prepareRequest(findings, findingIds, reasons, deliveryDirectory);
    },
    jobOf: (findingIds) => ({ kind: "judge", findingIds: [...findingIds] }),
    accept: (job, report, scoutId) => acceptVerdicts(exploration, store, job, report, scoutId),
  };
}

/** Duplicate -> why its verdict no longer counts, for each one whose original is rejected. */
function lostOriginalReasons(findings: readonly Finding[]): Map<string, string> {
  const orphanedDuplicates = dueFindings(findings).filter(({ status }) => status === "duplicate");
  return new Map(orphanedDuplicates.map(({ id, duplicate_of: originalId }) => [id, rejectedOriginalReason(originalId)]));
}

function rejectedOriginalReason(originalId: string): string {
  return `duplicate_of names ${originalId}, which is rejected: judge this finding on its own`;
}

/** Settles the job's findings by the report's verdicts; missed are those whose judgement stays due. */
async function acceptVerdicts(
  exploration: string,
  store: ResolvedStore,
  job: ExplorationJob,
  report: string,
  scoutId: string,
): Promise<AcceptedReport> {
  const verdicts = parseJudgements(report);
  const soundVerdicts: FindingVerdict[] = [];
  const refusals = new Map<string, string>();
  for (const findingId of pathsOfJob(job)) {
    const verdictsOnFinding = verdicts.filter(({ id }) => id === findingId);
    const refusal = refusalOf(verdictsOnFinding);
    if (refusal === null) soundVerdicts.push(...verdictsOnFinding);
    else refusals.set(findingId, refusal);
  }

  const findingsBefore = await readFindings(exploration, { root: store.root });
  const rejectedIds = rejectedIdsAfter(findingsBefore, soundVerdicts);
  for (const { id, duplicate_of: originalId } of soundVerdicts) {
    const isOriginalRejected = originalId !== undefined && rejectedIds.has(originalId);
    if (isOriginalRejected) refusals.set(id, rejectedOriginalReason(originalId));
  }
  // Originals first: one that is itself a due duplicate can be named only after its new verdict is stored.
  const usableVerdicts = soundVerdicts
    .filter(({ id }) => !refusals.has(id))
    .sort((left, right) => Number(left.status === "duplicate") - Number(right.status === "duplicate"));

  const refusedVerdicts = await settleFindings(exploration, usableVerdicts, `scout:${scoutId}`, { root: store.root });
  for (const { id, refusal } of refusedVerdicts) refusals.set(id, refusal);

  // A report accepted a second time can be refused on findings that were settled meanwhile.
  const findings = await readFindings(exploration, { root: store.root });
  const dueIds = new Set(dueFindings(findings).map(({ id }) => id));
  const missed = new Map([...refusals].filter(([id]) => dueIds.has(id)));
  return { missed, workflows: [] };
}

/** Why what a report says about one finding cannot be used, or null for one sound verdict. */
function refusalOf([verdict, ...furtherVerdicts]: readonly FindingVerdict[]): string | null {
  if (verdict === undefined) return "the report has no judgement on it";
  if (furtherVerdicts.length > 0) return "the report names it more than once";
  const hasStrayOriginal = verdict.status !== "duplicate" && verdict.duplicate_of !== undefined;
  if (hasStrayOriginal) return `duplicate_of names ${verdict.duplicate_of}, but the status is ${verdict.status}`;
  return null;
}

/** The findings that are rejected once `verdicts` are applied; a verdict changes only a due finding. */
function rejectedIdsAfter(findings: readonly Finding[], verdicts: readonly FindingVerdict[]): Set<string> {
  const newlyRejectedIds = new Set(verdicts.filter(({ status }) => status === "rejected").map(({ id }) => id));
  const isRejectedAfter = (finding: Finding): boolean =>
    finding.status === "rejected" || (isJudgementDue(finding, findings) && newlyRejectedIds.has(finding.id));
  return new Set(findings.filter(isRejectedAfter).map(({ id }) => id));
}

/** Throws an Error saying what is wrong with the block. */
function parseJudgements(report: string): FindingVerdict[] {
  const block = objectAt(lastJsonBlock(report), "the block");
  return listAt(block.judgements, "judgements", judgementAt);
}

function judgementAt(value: unknown, place: string): FindingVerdict {
  const judgement = objectAt(value, place);
  const verdict: FindingVerdict = {
    id: textAt(judgement.id, `${place}.id`),
    status: choiceAt(judgement.status, `${place}.status`, VERDICT_STATUSES),
    status_reason: textAt(judgement.reason, `${place}.reason`),
    impact: choiceAt(judgement.impact, `${place}.impact`, IMPACTS),
    ...(judgement.gain == null ? {} : { gain: choiceAt(judgement.gain, `${place}.gain`, LEVELS) }),
    ...(judgement.complexity == null ? {} : { complexity: choiceAt(judgement.complexity, `${place}.complexity`, LEVELS) }),
  };
  const namesOriginal = judgement.duplicate_of !== undefined && judgement.duplicate_of !== null;
  return namesOriginal ? { ...verdict, duplicate_of: textAt(judgement.duplicate_of, `${place}.duplicate_of`) } : verdict;
}

// What a judge is told

/** Delivers the group's findings in full and the index of all, and words the request. */
async function prepareRequest(
  findings: readonly Finding[],
  findingIds: readonly string[],
  missedBefore: ReadonlyMap<string, string>,
  deliveryDirectory: string,
): Promise<ScoutRequest> {
  await mkdir(deliveryDirectory, { recursive: true });
  const findingById = new Map(findings.map((finding) => [finding.id, finding]));
  const findingTexts = findingIds.map((id) => findingText(findingById.get(id)!));
  const findingParts = await writeParts(deliveryDirectory, "findings", findingTexts.join("\n"));
  const indexParts = await writeParts(deliveryDirectory, "index", [INDEX_HEADER, ...indexLines(findings), ""].join("\n"));

  const concern = [
    ...taskLines(findingIds, findingParts, indexParts),
    ...retryLines(findingIds, missedBefore),
    ...MAP_RULES,
    ...REFUTING_RULES,
    ...VERDICT_RULES,
    ...IMPACT_RULES,
    "",
    ...REPORT_RULES,
  ].join("\n");
  return { concern, length: "full" };
}

function findingText(finding: Finding): string {
  return [
    `===== ${finding.id} =====`,
    `title: ${finding.title}`,
    `category: ${finding.category}`,
    `area: ${finding.area}`,
    `impact given by the finder: ${finding.impact}`,
    ...(finding.boundary.length > 0 ? [`boundary: ${boundaryLabel(finding)}`] : []),
    "",
    `problem:\n${finding.problem}`,
    "",
    `evidence:\n${finding.evidence.map((entry) => `- ${JSON.stringify(entry)}`).join("\n")}`,
    "",
    ...(finding.proposed_change === "" ? [] : [`proposed change:\n${finding.proposed_change}`, ""]),
  ].join("\n");
}

const INDEX_HEADER = ["id", "status", "category", "area", "boundary", "title", "places"].join("\t");

function indexLines(findings: readonly Finding[]): string[] {
  return findings.map((finding) => {
    const places = finding.evidence.map(evidencePlace).join(", ").replace(/\s+/g, " ");
    const status = shownStatus(finding, findings);
    return [finding.id, status, finding.category, finding.area, boundaryLabel(finding) || "-", finding.title, places].join("\t");
  });
}

/** A duplicate that is judged anew shows as proposed, so that the rules for proposed findings hold for it. */
function shownStatus(finding: Finding, findings: readonly Finding[]): string {
  if (isJudgementDue(finding, findings)) return "proposed";
  return finding.status === "duplicate" ? `duplicate of ${finding.duplicate_of}` : finding.status;
}

function taskLines(findingIds: readonly string[], findingParts: readonly string[], indexParts: readonly string[]): string[] {
  return [
    `Judge these ${findingIds.length} findings about this repository against its current source. Try to refute each one first; confirm only what withstands:`,
    ...findingIds.map((id) => `- ${id}`),
    "",
    "Other agents proposed them. What you confirm is planned and built, so a wrong or petty finding costs more than a missing one.",
    "",
    `Goal of the search: ${EXPLORATION_GOAL}`,
    "",
    `Yardstick: ${EXPLORATION_YARDSTICK}`,
    "",
    "Read these files whole first, in this order (each fits one Read call).",
    "Your findings in full:",
    ...findingParts.map((partPath) => `- ${partPath}`),
    "One line for every finding of the search, yours included, to find duplicates:",
    ...indexParts.map((partPath) => `- ${partPath}`),
    "",
  ];
}

/** What only a judge is told whose findings an earlier one did not settle. */
function retryLines(findingIds: readonly string[], missedBefore: ReadonlyMap<string, string>): string[] {
  const missedIds = findingIds.filter((id) => missedBefore.has(id));
  if (missedIds.length === 0) return [];
  return [
    "## An earlier judge had some of these findings",
    "",
    "Its judgement on them did not count. Judge them anew, and avoid the fault:",
    ...missedIds.map((id) => `- ${id}: ${missedBefore.get(id)}`),
    "",
  ];
}

const REFUTING_RULES = [
  "## How to refute",
  "",
  "- Open the named lines as they are now, then the code that calls them and the code they call. The quotes in the problem can be outdated or cut short",
  "- Evidence can name a command with its input or output. Run it again only when it changes nothing, else check the code behind it",
  "- Look for what the finder missed: a guard in a caller, a cache, a lock, a limit on the size, a comment that gives the reason and that the code bears out",
  "- Check how often the path really runs and how large its input really gets: follow it back to its trigger (a request, a user's action, a job, a start)",
  "- Finders do not say what to change; an older finding can still hold a proposal, which is a claim like the others. Think of the simplest change that removes the problem: does the repository have a solution already, what else would have to change",
  "- Weigh the gain you could verify against the complexity that change adds in code, concepts and upkeep",
  "- A `map error`: read the page as it is stored now with `map_read`, and compare it with the source. When the page no longer says it, reject the finding",
  "- A finding with a boundary:",
  "  - Read the code on both sides, and who uses each side from outside",
  "  - Look with `git log` at the files of both sides: do the parts really change apart from each other, or mostly in the same commits",
  "  - Name in your reason what the history showed",
  "",
];

const VERDICT_RULES = [
  "## The verdicts",
  "",
  "- `confirmed`: you saw the evidence in the current source yourself, and the gain outweighs the added complexity",
  "- `rejected`: anything else that is no duplicate, among it:",
  "  - The problem does not exist, no longer exists, or no path in this repository leads to it",
  "  - Much added complexity for a small gain, or a gain below the lowest impact. A small gain from a small change can stay",
  "  - A split that only makes files smaller, adds a layer that merely passes calls on, or separates things that always change together",
  "- `duplicate`: another finding names the same problem, also in other words or at another place, so that one change settles both",
  "  - Compare each of yours with your others and with the whole index; open the place of a candidate from the index before you decide",
  "  - The same file, area or boundary alone makes no duplicate",
  "  - The original is the finding with the strongest evidence; judge it on its own, and name it in `duplicate_of` of the others",
  "  - A `confirmed` finding of the index is always the original",
  "  - Another judge has the `proposed` ones that are not yours, and may compare the same pair now. When their places do not clearly show which evidence is stronger, the one with the smaller number is the original for both of you",
  "  - A `rejected` finding or a duplicate is never the original: for a duplicate take the finding it points to, for a rejected one judge yours on its own",
  "- The reason says what you checked and what decided it, with file and line, so that a reader needs no second look",
  "",
  "Give each finding its final impact by these rules, whatever the finder said, also when you reject it or call it a duplicate:",
  "",
];

const REPORT_RULES = [
  ...REPORT_SHAPE_RULES,
  "```json",
  "{",
  '  "judgements": [',
  '    { "id": "finding-3", "status": "confirmed", "reason": "src/threads/list.ts:42 reads each transcript whole; its only caller, src/routes/threads.ts:18, has no cache and runs on every focus.", "impact": "high", "gain": "high", "complexity": "small" },',
  '    { "id": "finding-7", "status": "duplicate", "reason": "The same read as in finding-3, seen from the route.", "impact": "high", "duplicate_of": "finding-3" }',
  "  ]",
  "}",
  "```",
  "",
  "- `judgements` holds each of your findings exactly once and no other finding",
  `- \`status\`: one of ${VERDICT_STATUSES.join(", ")}; \`impact\`: always, one of ${IMPACTS.join(", ")}`,
  `- \`gain\` and \`complexity\`: your own weighing of the simplest change that solves it, each one of ${LEVELS.join(", ")}; required with \`confirmed\`, which is refused for a small gain at high complexity`,
  `  - \`gain\`: ${GAIN_SCALE}`,
  `  - \`complexity\`: ${COMPLEXITY_SCALE}`,
  "- `reason` is never blank",
  "- `duplicate_of`: the id of the original, only with the status `duplicate`; leave the field out otherwise",
  "",
];
