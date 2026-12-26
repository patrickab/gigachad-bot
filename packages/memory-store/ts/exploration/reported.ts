/**
 * The rules for findings that agents report while working on something else, kept in one log per repository:
 * what a report does to the findings held already, what its agent is answered, and what is read from the log afterwards.
 * - `decideReport` and `newImports` only decide. `index.ts` runs them under the log's lock, so parallel reports are
 *   decided one after the other
 * - A finding of status `duplicate` stands for its original, here and in the numbers
 * - The first sighting is written with the report: the log's `at` moves with every edit
 * - `outdatedFindings` compares file contents of two trees, never ancestry: the factory squashes commits on landing
 * - Works with the records in `records.ts` and the report's shape in `report-tool.ts`; starts git, read only
 */
import { posix } from "node:path";
import { MemoryStoreError, type Change } from "../plugin-kit.ts";
import { evidencePlace, FINDING_RECORD, repetitionKey, type Finding, type Sighting } from "./records.ts";
import { IMPACTS, type Evidence, type FindingReport } from "./report-tool.ts";

/** The name of the exploration that holds a repository's reported findings. */
export const REPORTED_EXPLORATION = "reported";

/** Where a report comes from; set by the tool, never by the agent. */
export interface ReportSource {
  session: string;
  chat?: string;
  task?: string;
  wave?: string;
  plan?: string;
  commit?: string;
  /** The reporting agent's role. */
  by: string;
}

export type ReportOutcome =
  /** `samePlace`: the open findings on the same file or command. */
  | { kind: "stored"; finding: Finding; samePlace: Finding[] }
  /** It repeats an open finding. */
  | { kind: "counted"; finding: Finding }
  /** It repeats a dismissed or not-real finding, which stays closed. */
  | { kind: "dismissed"; finding: Finding; reason: string };

export interface ImportedFinding extends FindingReport {
  /** The id of the source record. */
  imported_from: string;
  date: string;
  session: string;
  chat: string;
  task: string;
  wave: string;
  plan: string;
  by: string;
}

export interface CategoryNumbers {
  reported: number;
  sightings: number;
  open: number;
  fixed: number;
  dismissed: number;
  notReal: number;
}

export type FindingChange = Change<typeof FINDING_RECORD.fields>;
type FindingState = "open" | "fixed" | "dismissed" | "notReal";

/** An outcome before it is written: the change to append instead of the finding it leaves. */
export type ReportDecision =
  | { kind: "stored"; change: FindingChange; samePlace: Finding[] }
  | { kind: "counted"; change: FindingChange }
  | { kind: "dismissed"; change: FindingChange; reason: string };

/** What `report`, seen at `date`, does to the `findings` held. */
export function decideReport(report: FindingReport, source: ReportSource, findings: readonly Finding[], date: string): ReportDecision {
  const key = repetitionKey(report);
  const matches = findings.filter((finding) => repetitionKey(finding) === key || isRepeatOfMergeTarget(report, finding, findings));
  const repeated = originalsOf(matches, findings);
  const sighting = sightingOf(source, date);

  const open = repeated.find(isOpen);
  if (open) {
    const isImpactHigher = IMPACTS.indexOf(report.impact) < IMPACTS.indexOf(open.impact);
    const raisedImpact = isImpactHigher ? { impact: report.impact } : {};
    return { kind: "counted", change: { op: "edit", id: open.id, data: { sightings: [...open.sightings, sighting], ...raisedImpact } } };
  }

  // A fixed one is no match: whoever reports it again has seen the problem come back.
  const dismissed = repeated.find((finding) => stateOf(finding) !== "fixed");
  if (dismissed) {
    const reason = dismissed.resolution_reason || dismissed.status_reason;
    return { kind: "dismissed", reason, change: { op: "edit", id: dismissed.id, data: { sightings: [...dismissed.sightings, sighting] } } };
  }

  const reportSubjects = new Set(report.evidence.map(evidenceSubject));
  const onSameSubject = findings.filter((finding) => finding.evidence.some((entry) => reportSubjects.has(evidenceSubject(entry))));
  const samePlace = originalsOf(onSameSubject, findings).filter(isOpen);
  return { kind: "stored", samePlace, change: { op: "add", data: firstReport(report, source, date) } };
}

/** The text the reporting agent gets: names the same-place findings (id and title), or the reason of a dismissal. */
export function reportAnswer(outcome: ReportOutcome): string {
  const { id, title } = outcome.finding;
  if (outcome.kind === "counted") return `Already known as ${id}: ${title}\nYour report was counted as one more sighting.`;
  if (outcome.kind === "dismissed") return `Already reported as ${id} and closed: ${title}\nReason: ${outcome.reason}\nYour report was counted, it stays closed.`;

  const stored = `Stored as ${id}.`;
  if (outcome.samePlace.length === 0) return stored;
  const samePlaceLines = outcome.samePlace.map((finding) => `- ${finding.id}: ${finding.title}`);
  return [stored, "Open findings on the same file or command:", ...samePlaceLines].join("\n");
}

/** Those of `imports` whose source record neither `findings` nor an earlier one of `imports` stands for. */
export function newImports(imports: readonly ImportedFinding[], findings: readonly Finding[]): ImportedFinding[] {
  const withoutSource = imports.find(({ imported_from }) => imported_from.trim() === "");
  if (withoutSource) throw new MemoryStoreError("invalid", `the import "${withoutSource.title}" needs imported_from, the id of its source record`);
  const heldSourceIds = new Set(findings.map((finding) => finding.imported_from));
  return imports.filter(({ imported_from }) => {
    const isNew = !heldSourceIds.has(imported_from);
    heldSourceIds.add(imported_from);
    return isNew;
  });
}

/** The add of an import, first seen at its original date. */
export function importChange(imported: ImportedFinding): FindingChange {
  return { op: "add", data: { ...firstReport(imported, imported, imported.date), imported_from: imported.imported_from } };
}

/** The numbers of each category; findings of status `duplicate` count nowhere. */
export function categoryNumbers(findings: readonly Finding[]): Record<string, CategoryNumbers> {
  const numbersByCategory = new Map<string, CategoryNumbers>();
  for (const finding of findings) {
    if (finding.status === "duplicate") continue;
    const numbers = numbersByCategory.get(finding.category) ?? { reported: 0, sightings: 0, open: 0, fixed: 0, dismissed: 0, notReal: 0 };
    numbers.reported += 1;
    numbers.sightings += finding.sightings.length;
    numbers[stateOf(finding)] += 1;
    numbersByCategory.set(finding.category, numbers);
  }
  return Object.fromEntries(numbersByCategory);
}

/**
 * Ids of the findings one of whose evidence files differs between the finding's `commit` and HEAD of `repositoryDir`, or is gone.
 *
 * - A finding without files or without a commit is never outdated, one whose commit git no longer has is
 * - A file in neither tree, such as an ignored one, does not make its finding outdated
 */
export async function outdatedFindings(findings: readonly Finding[], repositoryDir: string): Promise<Set<string>> {
  const comparable = findings
    .map(({ id, commit, evidence }) => ({ id, tree: `${commit}^{tree}`, commit, files: evidenceFiles(evidence) }))
    .filter(({ commit, files }) => commit !== "" && files.length > 0);
  const objectNames = comparable.flatMap(({ tree, commit, files }) => [tree, ...files.flatMap((file) => [`${commit}:${file}`, `HEAD:${file}`])]);
  const objectIds = await gitObjectIds(repositoryDir, [...new Set(objectNames)]);

  const outdated = comparable.filter(({ tree, commit, files }) => {
    const isCommitGone = !objectIds.has(tree);
    return isCommitGone || files.some((file) => objectIds.get(`${commit}:${file}`) !== objectIds.get(`HEAD:${file}`));
  });
  return new Set(outdated.map(({ id }) => id));
}

/** The id of each object git finds under `names`; a name it finds nothing under has no entry. */
async function gitObjectIds(repositoryDir: string, names: readonly string[]): Promise<Map<string, string>> {
  if (names.length === 0) return new Map();
  // -Z ends names and answers with NUL, so a newline in a path cannot shift the answers.
  const gitProcess = Bun.spawn(["git", "cat-file", "-Z", "--batch-check=%(objectname)"], {
    cwd: repositoryDir,
    stdin: new Blob([names.map((name) => `${name}\0`).join("")]),
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(gitProcess.stdout).text(),
    new Response(gitProcess.stderr).text(),
    gitProcess.exited,
  ]);
  if (exitCode !== 0) throw new Error(`git cat-file failed in ${repositoryDir} (exit ${exitCode}): ${stderr.trim()}`);

  const answers = stdout.split("\0");
  const isObjectId = (answer: string): boolean => /^[0-9a-f]+$/.test(answer);
  return new Map(names.map((name, index): [string, string] => [name, answers[index]!]).filter(([, answer]) => isObjectId(answer)));
}

function sightingOf({ session, chat = "", task = "" }: ReportSource, date: string): Sighting {
  return { session, chat, task, date };
}

/** The fields of a new finding. */
function firstReport(report: FindingReport, source: ReportSource, date: string) {
  const { category, impact, title, problem, evidence } = report;
  const { session, chat = "", task = "", wave = "", plan = "", commit = "" } = source;
  return { category, impact, title, problem, evidence, session, chat, task, wave, plan, commit, sightings: [sightingOf(source, date)] };
}

/** Whether `report` has the category and title of `finding`, which others were merged into, and no place it does not hold. */
function isRepeatOfMergeTarget(report: FindingReport, finding: Finding, findings: readonly Finding[]): boolean {
  const isMergeTarget = findings.some(({ status, duplicate_of }) => status === "duplicate" && duplicate_of === finding.id);
  const isSameSubject = finding.category === report.category && finding.title.trim() === report.title.trim();
  if (!isMergeTarget || !isSameSubject) return false;

  const heldPlaces = new Set(finding.evidence.map(evidencePlace));
  return report.evidence.every((entry) => heldPlaces.has(evidencePlace(entry)));
}

/** `matches` with each duplicate replaced by its original among `findings`, each finding once. */
function originalsOf(matches: readonly Finding[], findings: readonly Finding[]): Finding[] {
  return [...new Set(matches.map((finding) => originalOf(finding, findings)))];
}

function originalOf(finding: Finding, findings: readonly Finding[]): Finding {
  if (finding.status !== "duplicate") return finding;
  const original = findings.find(({ id }) => id === finding.duplicate_of);
  return original ? originalOf(original, findings) : finding;
}

/** What became of a finding that is no duplicate; a resolution says more than its verdict. */
export function stateOf({ resolution, status }: Finding): FindingState {
  if (resolution === "dropped") return "dismissed";
  if (resolution) return "fixed";
  return status === "rejected" ? "notReal" : "open";
}

/** Whether a finding that is no duplicate is neither resolved nor rejected. */
export function isOpen(finding: Finding): boolean {
  return stateOf(finding) === "open";
}

/** What an entry is about, whatever the line: its file or its command. */
function evidenceSubject(entry: Evidence): string {
  return "file" in entry ? `file ${posix.normalize(entry.file)}` : `command ${entry.command}`;
}

function evidenceFiles(evidence: readonly Evidence[]): string[] {
  return evidence.flatMap((entry) => ("file" in entry ? [posix.normalize(entry.file)] : []));
}
